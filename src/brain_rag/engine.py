from __future__ import annotations
import argparse
import json
import os
import sys
import time

from . import config
from . import qlog
from . import evalset
from . import daemon
from .store import Store
from .indexer import index_full, index_paths, verify
from .search import search, classify_intent
# NOTE: .embed (fastembed/onnxruntime, ~0.75s to import) is imported lazily inside
# the branches that build models, so a warm `request` that hits the socket never
# pays it.


def main(argv=None):
    ap = argparse.ArgumentParser(prog="brain-engine")
    sub = ap.add_subparsers(dest="cmd", required=True)
    pi = sub.add_parser("index")
    pi.add_argument("--full", action="store_true")
    pi.add_argument("--paths", nargs="*")
    ps = sub.add_parser("search")
    ps.add_argument("query")
    ps.add_argument("--k", type=int, default=8)
    ps.add_argument("--tag")
    ps.add_argument("--status")
    ps.add_argument("--repo")
    ps.add_argument("--distill-agent", dest="distill_agent")
    ps.add_argument("--intent", choices=["factual", "procedural", "conceptual", "exploratory"])
    pr = sub.add_parser("request")  # restricted-key entry: one JSON (or plain-text) payload
    pr.add_argument("payload")
    pe = sub.add_parser("eval")
    pe.add_argument("--k", type=int, default=8)
    pe.add_argument("--rerank", dest="rerank", action="store_true", default=config.RERANK)
    pe.add_argument("--no-rerank", dest="rerank", action="store_false")
    pe.add_argument("--rerank-mode", dest="rerank_mode", default=config.RERANK_MODE)
    pe.add_argument("--json", dest="as_json", action="store_true")
    pe.add_argument("--gate", action="store_true")  # exit 2 on regression vs last same-mode run
    pe.add_argument("--git-sha", dest="git_sha", default="manual")
    pe.add_argument("--intent", action="store_true")  # auto-classify per query (A/B vs off)
    pe.add_argument("--graph-knn", dest="graph_knn", action="store_true")  # needs edges (full reindex)
    pverify = sub.add_parser("verify")  # ingest integrity: every body-ful file has chunks
    pverify.add_argument("--repair", action="store_true")
    sub.add_parser("serve")  # warm daemon: load models once, serve over the socket
    a = ap.parse_args(argv)

    # request: try the warm daemon first (no model load), fall back to cold. Built
    # before any model construction so the warm path stays fast.
    if a.cmd == "request":
        slug = _parse_read_note(a.payload)
        if slug:
            resp = daemon.socket_request(config.ENGINE_SOCKET, {"read_note": slug})
            if resp is None:  # daemon down -> cold DB resolve, no models
                resp = _resolve_note(Store(config.DB_PATH, config.DIM), slug)
            print(json.dumps(resp))
            return
        q, k, tag, status, intent, repo, distill_agent = _parse_request(a.payload)
        if not q:
            print("[]")
            return
        resp = daemon.socket_request(
            config.ENGINE_SOCKET,
            {"query": q, "k": k, "tag": tag, "status": status, "intent": intent, "repo": repo,
             "distill_agent": distill_agent})
        if resp is None:  # daemon down -> cold in-process search
            from .embed import Embedder, Reranker
            store = Store(config.DB_PATH, config.DIM)
            emb = Embedder(threads=config.THREADS)
            rr = Reranker(config.RERANK_MODEL, threads=config.THREADS) if config.RERANK else None
            resp = _do_search(store, emb, rr, q, k, tag, status,
                              intent=_resolve_intent(intent, q), graph_knn=config.GRAPH_KNN,
                              repo=repo, distill_agent=distill_agent)
        print(json.dumps(resp))
        return

    if a.cmd == "serve":
        _serve()
        return

    from .embed import Embedder, Reranker
    store = Store(config.DB_PATH, config.DIM)
    emb = Embedder(threads=config.THREADS)

    def _reranker(on):
        return Reranker(config.RERANK_MODEL, threads=config.THREADS) if on else None
    if a.cmd == "index":
        if a.paths:
            index_paths(store, emb, a.paths, config.ROOTS, config.EXCLUDE)
            print(f"reindexed {len(a.paths)} path(s)", file=sys.stderr)
        else:
            knn_k = config.GRAPH_KNN_K if config.GRAPH_KNN else 0
            n = index_full(store, emb, config.ROOTS, config.EXCLUDE, knn_k=knn_k)
            print(f"indexed {n} chunks" + (f" + knn edges (k={knn_k})" if knn_k else ""),
                  file=sys.stderr)
            rep = verify(store, config.ROOTS, config.EXCLUDE)  # self-check the ingest
            _write_ingest_alert(rep["missing"])
            if rep["missing"]:
                print(f"INTEGRITY: {len(rep['missing'])} body-ful file(s) produced no chunks",
                      file=sys.stderr)
    elif a.cmd == "verify":
        rep = verify(store, config.ROOTS, config.EXCLUDE)
        print(f"verify: {rep['n_indexed']}/{rep['n_files']} files indexed, "
              f"{len(rep['missing'])} missing", file=sys.stderr)
        for m in rep["missing"]:
            print(f"MISSING {m}", file=sys.stderr)
        _write_ingest_alert(rep["missing"])
        if rep["missing"]:
            if a.repair:
                index_paths(store, emb, rep["missing"], config.ROOTS, config.EXCLUDE)
                print(f"repaired {len(rep['missing'])} file(s)", file=sys.stderr)
                _write_ingest_alert([])
            else:
                raise SystemExit(2)
    elif a.cmd == "eval":
        queries = evalset.load_queries(config.EVAL_PATH)
        rr = _reranker(a.rerank)
        def _paths(query):
            return [h["source_path"] for h in
                    search(store, emb, query, k=a.k, reranker=rr, rerank_topn=config.RERANK_TOPN,
                           rerank_mode=a.rerank_mode,
                           intent=classify_intent(query) if a.intent else None,
                           graph=a.graph_knn, graph_knn=a.graph_knn)]
        # kNN appends neighbors past the base k; widen the recall window so the eval
        # can credit them (else recall@k truncates before the neighbor ever counts).
        win = (a.k + config.GRAPH_NEIGHBORS) if a.graph_knn else None
        res = evalset.run_eval(_paths, queries, k=a.k, window=win)
        mode = ("rerank" if a.rerank else "no-rerank") \
            + ("+intent" if a.intent else "") + ("+knn" if a.graph_knn else "")
        chunk_count = store.db.execute("SELECT count(*) FROM chunks").fetchone()[0]
        history = evalset.read_eval_log(config.EVAL_LOG)  # baseline = before this run
        record = evalset.build_eval_record(res, a.git_sha, mode, a.k, chunk_count, ts=time.time())
        for row in res["rows"]:
            mark = "HIT " if row["recall"] > 0 else "MISS"
            print(f"{mark} r={row['recall']:.2f} mrr={row['mrr']:.2f}  {row['query']}", file=sys.stderr)
        print(f"\nrecall@{a.k}={res['recall_at_k']:.3f}  mrr={res['mrr']:.3f}  n={res['n']}  mode={mode}",
              file=sys.stderr)
        evalset.append_eval_log(config.EVAL_LOG, record)
        if a.as_json:
            print(json.dumps(record))
        if a.gate:
            g = evalset.eval_gate(history, record, config.EVAL_DELTA_RECALL, config.EVAL_DELTA_MRR)
            print(("REGRESSION " if g["regressed"] else "ok ") + g["detail"], file=sys.stderr)
            if g["regressed"]:
                raise SystemExit(2)
    else:
        print(json.dumps(search(store, emb, a.query, k=a.k, tag=a.tag, status=a.status,
                                intent=_resolve_intent(a.intent, a.query), repo=a.repo,
                                distill_agent=a.distill_agent)))



def _do_multi(store, emb, rr, queries, k, merge="rrf", intent=None, repo=None,
              distill_agent=None):
    """Run capped sub-queries and RRF-merge them. The cap (BRAIN_PARALLEL_MAX) bounds
    work; embedding is serialized by the daemon's model lock, so the sub-queries run
    sequentially rather than truly parallel."""
    from .search import multi_search
    qs = [str(q).strip() for q in queries if str(q).strip()][:config.PARALLEL_MAX]
    if not qs:
        return []
    hits = multi_search(store, emb, qs, k=k, merge=merge, reranker=rr,
                        rerank_topn=config.RERANK_TOPN, rerank_mode=config.RERANK_MODE,
                        intent=intent, repo=repo, distill_agent=distill_agent)
    qlog.append_log(config.QUERY_LOG,
                    qlog.build_record(" | ".join(qs), k, None, hits, ts=time.time()))
    return hits


def _write_ingest_alert(missing):
    """Durable marker brain-status / the Phase C exporter surface; cleared when clean."""
    try:
        if missing:
            with open(config.INGEST_ALERT, "w", encoding="utf-8") as fh:
                fh.write("\n".join(missing) + "\n")
        elif os.path.exists(config.INGEST_ALERT):
            os.remove(config.INGEST_ALERT)
    except OSError:
        pass


def _resolve_intent(explicit, query):
    """Explicit intent wins; otherwise auto-classify only when BRAIN_INTENT_CLASSIFY
    is on. Returns None when off, which preserves the default 70/30/k=8 search."""
    if explicit:
        return explicit
    return classify_intent(query) if config.INTENT_CLASSIFY else None


def _do_search(store, emb, rr, q, k, tag, status, rerank_topn=None, graph=False, intent=None,
               graph_knn=False, repo=None, distill_agent=None):
    """Run one search and log it. Shared by the warm daemon handler and the cold
    fallback, so every query is logged exactly once regardless of path."""
    hits = search(store, emb, q, k=k, tag=tag, status=status, reranker=rr,
                  rerank_topn=rerank_topn or config.RERANK_TOPN, rerank_mode=config.RERANK_MODE,
                  graph=graph, graph_neighbors=config.GRAPH_NEIGHBORS, intent=intent,
                  graph_knn=graph_knn, repo=repo, distill_agent=distill_agent)
    qlog.append_log(config.QUERY_LOG, qlog.build_record(q, k, tag, hits, ts=time.time()))
    return hits


def _serve():
    """Warm daemon: load the models once, then serve searches over the Unix socket.
    A fresh Store per request keeps the index current without reload; a lock
    serializes model inference (fastembed is not guaranteed thread-safe)."""
    import threading
    from .embed import Embedder, Reranker
    emb = Embedder(threads=config.THREADS)
    # the reranker is loaded WARM regardless of the default-off serving mode, so a
    # per-request `rerank` (push's relevance gate, brain-query's quality) is just
    # inference (~0.5s at topn=6), not the ~3s cold load.
    rr = Reranker(config.RERANK_MODEL, threads=config.THREADS)
    lock = threading.Lock()

    def handle(req):
        slug = str(req.get("read_note") or "").strip()
        if slug:
            with lock:
                return _resolve_note(Store(config.DB_PATH, config.DIM), slug)
        q = str(req.get("query") or "").strip()
        if not q and not (isinstance(req.get("queries"), list) and req.get("queries")):
            return []
        try:
            k = int(req.get("k") or 8)
        except (ValueError, TypeError):
            k = 8
        k = max(1, min(k, 50))
        tag = (str(req.get("tag")).strip() or None) if req.get("tag") else None
        status = (str(req.get("status")).strip() or None) if req.get("status") else None
        repo = (str(req.get("repo")).strip() or None) if req.get("repo") else None
        distill_agent = (str(req.get("distill_agent")).strip() or None) \
            if req.get("distill_agent") else None
        use_rr = rr if (req.get("rerank") or config.RERANK) else None
        try:
            rtopn = min(int(req.get("rerank_topn") or config.RERANK_TOPN), 50)
        except (ValueError, TypeError):
            rtopn = config.RERANK_TOPN
        graph = bool(req.get("graph"))
        # default-on when BRAIN_GRAPH_KNN is set (edges are built); a client may override.
        graph_knn = bool(req.get("graph_knn", config.GRAPH_KNN))
        queries = req.get("queries")
        with lock:
            store = Store(config.DB_PATH, config.DIM)
            try:
                if isinstance(queries, list) and queries:
                    intent = _resolve_intent(req.get("intent"), " ".join(map(str, queries)))
                    return _do_multi(store, emb, use_rr, queries, k,
                                     str(req.get("merge") or "rrf"), intent, repo=repo,
                                     distill_agent=distill_agent)
                intent = _resolve_intent(req.get("intent"), q)
                return _do_search(store, emb, use_rr, q, k, tag, status,
                                  rerank_topn=rtopn, graph=graph, intent=intent,
                                  graph_knn=graph_knn, repo=repo,
                                  distill_agent=distill_agent)
            finally:
                store.db.close()

    tcp = (config.ENGINE_TCP_HOST, config.ENGINE_TCP_PORT) if (
        config.ENGINE_TCP_HOST and config.ENGINE_TOKEN) else None
    where = config.ENGINE_SOCKET + (f" + tcp {tcp[0]}:{tcp[1]}" if tcp else "")
    print(f"brain-engine warm on {where} (reranker warm; default {'on' if config.RERANK else 'off'}, "
          f"per-request opt-in)", file=sys.stderr)
    daemon.serve(config.ENGINE_SOCKET, handle, tcp=tcp, token=config.ENGINE_TOKEN or None)


def _resolve_note(store, slug):
    """Slug -> full note content, resolving the path-mapping the caller can't:
    name_index matches by basename and type-prefix-stripped slug across corpora."""
    from .graph import name_index
    sp = name_index(store.all_docs()).get(slug)
    if not sp:
        return {"error": "no note matching slug '%s'" % slug}
    return {"slug": slug, "source_path": sp, "content": store.text_for_source(sp)}


def _parse_read_note(payload):
    """The slug if payload is a read-note request ({"read_note":"x"} or
    {"op":"read_note","slug":"x"}); None otherwise (so search still parses it)."""
    try:
        d = json.loads(payload)
    except (ValueError, TypeError):
        return None
    if not isinstance(d, dict):
        return None
    s = d.get("read_note") or (d.get("slug") if d.get("op") == "read_note" else None)
    return (str(s).strip() or None) if s else None


def _parse_request(payload):
    """Decode the restricted-key payload. Accepts a JSON object
    {query,k,tag,status} or, for back-compat with the plain CLI, raw query text.
    All values are validated here in python — the caller never builds argv, so a
    query starting with '-' or containing shell metacharacters is inert."""
    q, k, tag, status, intent, repo, distill_agent = payload, 8, None, None, None, None, None
    try:
        obj = json.loads(payload)
    except (ValueError, TypeError):
        obj = None
    if isinstance(obj, dict):
        q = str(obj.get("query") or "").strip()
        kv = obj.get("k")
        try:
            k = 8 if kv is None else int(kv)
        except (ValueError, TypeError):
            k = 8
        tag = (str(obj.get("tag")).strip() or None) if obj.get("tag") else None
        status = (str(obj.get("status")).strip() or None) if obj.get("status") else None
        intent = (str(obj.get("intent")).strip() or None) if obj.get("intent") else None
        repo = (str(obj.get("repo")).strip() or None) if obj.get("repo") else None
        distill_agent = (str(obj.get("distill_agent")).strip() or None) \
            if obj.get("distill_agent") else None
    k = max(1, min(k, 50))
    return q, k, tag, status, intent, repo, distill_agent


if __name__ == "__main__":
    main()
