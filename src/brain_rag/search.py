from __future__ import annotations
import json
import os
import re

from . import config

# Intent classification: pure regex, no model call, no added latency. (The spec's
# embedding-cosine fallback for ambiguous cases is a deferred refinement; off-by-default
# behind BRAIN_INTENT_CLASSIFY means regex-only is the honest first cut.)
_CONCEPTUAL = re.compile(r"\b(how does|why|explain|what is|what are|what's|difference between)\b", re.I)
_PROCEDURAL = re.compile(r"\b(how to|how do i|steps|set ?up|configure|install|enable|disable|restart|deploy)\b", re.I)
_PROC_IMPERATIVE = re.compile(r"^(configure|install|add|create|run|build|deploy|enable|disable|restart|set|update|remove)\b", re.I)
_FACTUAL = re.compile(r"\b(port|version|path|ip|url|address|what|which|where|when|who)\b|\d", re.I)


def classify_intent(query: str) -> str:
    """One of factual | procedural | conceptual | exploratory, by query shape.
    Order matters: conceptual ('how does') before procedural ('how to'); a factual
    signal (port/version/wh-word/number) before the exploratory fallback."""
    q = query.strip()
    if _CONCEPTUAL.search(q):
        return "conceptual"
    if _PROCEDURAL.search(q) or _PROC_IMPERATIVE.search(q):
        return "procedural"
    if _FACTUAL.search(q):
        return "factual"
    return "exploratory"


def _norm(d: dict, ref_n: int | None = None) -> dict:
    """Min-max normalize. With ref_n, the scale anchors to the top ref_n values
    only: those normalize exactly as a ref_n-sized pool would (eval-proven
    ranking preserved), while the tail rides the same scale (possibly below 0)
    so a boost can lift a tail doc without re-anchoring everyone else."""
    if not d:
        return {}
    vals = sorted(d.values(), reverse=True)[:ref_n] if ref_n else list(d.values())
    lo, hi = min(vals), max(vals)
    if hi == lo:
        return {k: 1.0 for k in d}
    return {k: (v - lo) / (hi - lo) for k, v in d.items()}


def _tags_of(fm: dict) -> list:
    """Unified tag facet across the two corpora: docs files carry a
    `tags:` list; memory files carry their kind under `metadata.type`. Both feed
    the same --tag filter so `--tag project` matches either."""
    tags = list(fm.get("tags") or [])
    md = fm.get("metadata")
    if isinstance(md, dict) and md.get("type"):
        tags.append(md["type"])
    return tags


def _fts_query(q: str) -> str:
    """Turn an arbitrary natural-language query into a forgiving FTS5 query:
    alphanumeric tokens OR'd together. Avoids FTS5 syntax errors on punctuation
    and the implicit-AND failure (where requiring every token, incl. stopwords,
    returns nothing)."""
    toks = re.findall(r"[A-Za-z0-9]+", q)
    return " OR ".join(toks)


def rrf_merge(ranked_lists, c: int = 60) -> list:
    """Reciprocal Rank Fusion: merge N ranked lists of keys into one order by summed
    1/(c+rank). A key strong across lists rises; ties keep first-list order (dict
    insertion is stable). The one fusion primitive — used for rerank-vs-blend fusion
    and for multi-query merge alike."""
    scores: dict = {}
    for lst in ranked_lists:
        for rank, key in enumerate(lst):
            scores[key] = scores.get(key, 0.0) + 1.0 / (c + rank)
    return sorted(scores, key=lambda key: -scores[key])


def _apply_rerank(cands, query, reranker, mode):
    """Reorder (blend_score, row) candidates by the cross-encoder. `replace` takes
    the rerank order outright; `rrf` fuses the blend rank with the rerank rank
    (Reciprocal Rank Fusion, C=60) so a doc strong in BOTH stays on top and the
    bi-encoder's good #1 is not buried. Blend scores are preserved unchanged — only
    the order moves — so the returned `score` stays on the 0-1 similarity scale that
    ground()'s dupe_threshold and the gap floor depend on."""
    rscores = reranker.rerank(query, [row["text"] for _, row in cands])
    rerank_order = sorted(range(len(cands)), key=lambda i: -rscores[i])
    if mode == "replace":
        order = rerank_order
    else:
        # blend order is the natural 0..n-1 (cands arrive blend-sorted); fuse it with
        # the rerank order via the shared RRF primitive.
        order = rrf_merge([list(range(len(cands))), rerank_order])
    # carry the cross-encoder logit alongside (blend_score, row) -> it is an ABSOLUTE
    # relevance signal (unlike the per-query-normalized blend), used to gate push.
    return [(cands[i][0], cands[i][1], rscores[i]) for i in order]


# The distill corpus is TIERED: agent-distilled facts are second-class next to the
# pax-curated corpora, so default (unscoped) search omits them. They surface only
# when the repo filter names distill explicitly, or via distill_agent for a
# specific agent's proposals (per-consumer scope).
DISTILL_REPO = "distill"


def distill_status(source_path):
    """LIVING status of a distill note: clean | supersession-proposed |
    sweep-flagged. Read fresh from status.json beside the note on every hit — the
    sidecar rides the corpus repo (synced on push, no reindex needed), so a flag
    protects readers during the flag→retirement window, not just after pax acts.
    Absent sidecar or entry = clean."""
    sp = os.path.join(os.path.dirname(source_path), "status.json")
    try:
        with open(sp) as fh:
            entry = json.load(fh).get(os.path.basename(source_path))
        return (entry or {}).get("state", "clean")
    except (OSError, ValueError, AttributeError):
        return "clean"


def search(store, embedder, query, k=8, vec_w=0.7, kw_w=0.3, tag=None, status=None,
           reranker=None, rerank_topn=30, rerank_mode="rrf", graph=False, graph_neighbors=3,
           intent=None, graph_knn=False, repo=None, distill_agent=None):
    # intent=None preserves the exact 70/30/k=8 default (no behavior change for
    # existing callers). A named intent applies its per-class weights from config.
    if intent:
        w = config.INTENT_WEIGHTS.get(intent)
        if w:
            # apply the per-class vector/keyword shift, but only WIDEN k, never narrow
            # below the caller's request — a per-class k cap below the caller's k tanked
            # MRR in the eval (the first relevant doc got pushed past the cap).
            vec_w, kw_w = w["vec_w"], w["kw_w"]
            k = max(k, w["k"])
    # repo filter: comma-separated string or list of corpus names, exact match
    # against the indexed repo label. Filtered like tag/status — at candidate
    # selection over a widened pool, so a small corpus still reaches the head.
    if isinstance(repo, str):
        repo = [r.strip() for r in repo.split(",") if r.strip()]
    repo_set = set(repo or [])

    def _distill_ok(h):
        """Whether scope grants this distill row. Only ever REMOVES distill rows —
        non-distill behavior (incl. cross-corpus graph expansion) is untouched.
        distill_agent, when set, is a FILTER on distill rows however distill entered
        scope (so repo="memory,docs,distill" + distill_agent=X sees only X's slice,
        which is how the distiller dedups against its own promoted facts), and also
        a GRANT under default scope (an agent's own slice rides its default)."""
        if h.get("repo") != DISTILL_REPO:
            return True
        if distill_agent and h.get("agent") != distill_agent:
            return False
        if repo_set:
            return DISTILL_REPO in repo_set
        return bool(distill_agent)
    qv = embedder.embed([query])[0]
    # wide candidate window so the filename-stem boost can reach docs both signals
    # scored but ranked past a narrow cutoff — a saturating keyword ("nginx")
    # floods the head with mention-heavy chunks and the doc NAMED for the query
    # never enters the pool. Normalization stays ANCHORED to the top ref_n values
    # (a plain widened min-max re-anchors every score and regressed the eval).
    ref = max(k * 4, 20)
    n = max(k * 20, 200) if (tag or status or repo_set) else max(k * 4, 200)
    vec = {rid: 1.0 / (1.0 + dist) for rid, dist in store.vector_topn(qv, n)}
    fq = _fts_query(query)
    fts = {}
    if fq:
        try:
            fts = {rid: -bm for rid, bm in store.fts_topn(fq, n)}  # bm25 lower=better
        except Exception:
            fts = {}
    vn, fn = _norm(vec, ref), _norm(fts, ref)
    scores = {}
    for rid in set(vn) | set(fn):
        scores[rid] = vec_w * vn.get(rid, 0.0) + kw_w * fn.get(rid, 0.0)

    # filename/title boost: a query token matching the doc's filename stem is the
    # strongest relevance signal a keyword query can give ("nginx" -> nginx.md).
    # The blend alone buries such docs when the keyword saturates the corpus
    # ("nginx" can rank a mention-heavy README above the doc named nginx.md).
    # Deliberately UNCAPPED past 1.0: min-max norm pins a keyword-stuffed rival at
    # exactly 1.0, so a capped boost could never beat the case it targets. A score
    # >1 reads as "blend + name match" downstream; for ground()'s dupe check that
    # is a legitimately stronger dupe signal, and the gap floor only gets safer.
    qtoks = {t.lower() for t in re.findall(r"[A-Za-z0-9]+", query) if len(t) > 2}
    if qtoks and config.TITLE_BOOST > 0:
        for rid in scores:
            stem = store.get(rid)["source_path"].rsplit("/", 1)[-1].rsplit(".", 1)[0]
            stem_toks = set(re.findall(r"[a-z0-9]+", stem.lower()))
            if stem_toks & qtoks:
                scores[rid] += config.TITLE_BOOST

    # first stage (recall): blend-rank, apply tag/status filter, keep enough rows
    # for the reranker to reorder (just k when no reranker).
    limit = max(rerank_topn, k) if reranker else k
    cands = []
    for rid, sc in sorted(scores.items(), key=lambda x: -x[1]):
        row = store.get(rid)
        fm = row["frontmatter"]
        if tag and tag not in _tags_of(fm):
            continue
        if status and fm.get("status") != status:
            continue
        if repo_set and row["repo"] not in repo_set:
            continue
        if not _distill_ok(row):
            continue
        cands.append((sc, row))
        if len(cands) >= limit:
            break

    # second stage (precision): cross-encoder reorders the candidates (replace or
    # rrf); blend scores ride along unchanged so `score` stays similarity, not logit.
    if reranker and cands:
        cands = _apply_rerank(cands, query, reranker, rerank_mode)

    out = []
    for item in cands[:k]:
        sc, row = item[0], item[1]
        text = row["text"]
        hit = {
            "score": round(sc, 4),
            "source_path": row["source_path"],
            "repo": row["repo"],
            "heading": row["heading"],
            "frontmatter": row["frontmatter"],
            "agent": row.get("agent"),
            "snippet": text[:300] + ("…" if len(text) > 300 else ""),
        }
        if len(item) == 3:  # reranked: surface the absolute relevance logit
            hit["rerank_score"] = round(item[2], 3)
        out.append(hit)

    # graph expansion: pull the top hit's wikilinked neighbors (pax-curated links).
    # Read the whole file's text (links can sit in any chunk after splitting).
    if graph and out:
        from .graph import expand
        top_full = {**out[0], "text": store.text_for_source(out[0]["source_path"])}
        neighbors = expand([top_full] + out[1:], store.resolve_link,
                           max_neighbors=graph_neighbors)[len(out):]
        # expansion honors the distill tier too: a wikilink neighbor from the
        # distill corpus must not leak into a scope that wouldn't search it.
        out = out + [nb for nb in neighbors if _distill_ok(nb)]
    # kNN expansion: semantic neighbors of the top hit that may carry no explicit
    # wikilink. Off by default; opt in with graph_knn (needs edges from a full reindex).
    if graph_knn and out:
        have = {h["source_path"] for h in out}
        for nb in store.knn_neighbors_for_source(out[0]["source_path"], graph_neighbors):
            if nb["source_path"] not in have and _distill_ok(nb):
                have.add(nb["source_path"])
                out.append({**nb, "graph": True, "knn": True})
    # living tag: every distill hit carries its CURRENT trust state (post-expansion,
    # so graph/knn-appended distill hits are covered too)
    for h in out:
        if h.get("repo") == DISTILL_REPO:
            h["distill_status"] = distill_status(h["source_path"])
    return out


def multi_search(store, embedder, queries, k=8, merge="rrf", **kw):
    """Run several sub-queries and merge their result sets by RRF over source_path
    (same fusion as the reranker). For a question with distinct sub-parts that one
    blended query handles poorly. merge is rrf today; the param keeps the door open."""
    per_query_paths, best = [], {}
    for q in queries:
        hits = search(store, embedder, q, k=k, **kw)
        per_query_paths.append([h["source_path"] for h in hits])
        for h in hits:
            best.setdefault(h["source_path"], h)
    return [best[sp] for sp in rrf_merge(per_query_paths)[:k]]
