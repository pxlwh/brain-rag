"""Eval harness metrics. Pure functions over ranked source_path lists so they are
deterministic and unit-tested; the live search call is injected. recall@k is the
fraction of a query's expected docs that appear in the top k; MRR uses the rank of
the first relevant doc. The corpus chunks by file, so a query 'hits' when an
expected source_path is in the ranked results."""
from __future__ import annotations
import json
import os


def recall_at_k(ranked: list[str], expect: list[str], k: int) -> float:
    if not expect:
        return 0.0
    topk = set(ranked[:k])
    found = sum(1 for e in expect if e in topk)
    return found / len(expect)


def mrr(ranked: list[str], expect: list[str]) -> float:
    exp = set(expect)
    for i, p in enumerate(ranked):
        if p in exp:
            return 1.0 / (i + 1)
    return 0.0


def load_queries(path: str) -> list[dict]:
    out = []
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                out.append(json.loads(line))
    return out


def build_eval_record(res: dict, git_sha: str, mode: str, k: int, chunk_count: int, ts: float) -> dict:
    """One eval run as a log line: the metrics plus the context to read a regression
    timeseries (which mode, which commit, how big the index was)."""
    return {"ts": ts, "git_sha": git_sha, "mode": mode, "k": k,
            "recall_at_k": res["recall_at_k"], "mrr": res["mrr"],
            "n": res["n"], "chunk_count": chunk_count}


def append_eval_log(path: str, record: dict) -> None:
    """Best-effort append to the eval timeseries; a write failure never breaks eval."""
    try:
        d = os.path.dirname(path)
        if d:
            os.makedirs(d, exist_ok=True)
        with open(path, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(record) + "\n")
    except OSError:
        pass


def read_eval_log(path: str) -> list[dict]:
    out = []
    try:
        with open(path, encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if line:
                    try:
                        out.append(json.loads(line))
                    except ValueError:
                        continue
    except OSError:
        return []
    return out


def eval_gate(history: list[dict], latest: dict, delta_recall: float, delta_mrr: float) -> dict:
    """Compare the latest eval to the most recent prior run of the SAME mode. Regress
    if recall@k or MRR dropped by at least its delta. No same-mode baseline (first run)
    cannot regress. The gate flags, the caller decides to block or alert."""
    mode = latest.get("mode")
    prior = [r for r in history if r.get("mode") == mode]
    if not prior:
        return {"regressed": False, "detail": f"no {mode} baseline (first run)"}
    base = prior[-1]
    dr = base["recall_at_k"] - latest["recall_at_k"]
    dm = base["mrr"] - latest["mrr"]
    problems = []
    if dr >= delta_recall:
        problems.append(f"recall@k {base['recall_at_k']:.3f} -> {latest['recall_at_k']:.3f} (-{dr:.3f})")
    if dm >= delta_mrr:
        problems.append(f"mrr {base['mrr']:.3f} -> {latest['mrr']:.3f} (-{dm:.3f})")
    if problems:
        return {"regressed": True, "detail": f"{mode}: " + "; ".join(problems)}
    return {"regressed": False, "detail": f"{mode}: ok vs baseline"}


def run_eval(search_paths, queries: list[dict], k: int, window: int | None = None) -> dict:
    # window defaults to k; a larger window credits results past the base k, e.g. kNN
    # neighbors appended after the top k by graph expansion (which k would truncate).
    win = window or k
    rows, rsum, msum = [], 0.0, 0.0
    for q in queries:
        ranked = search_paths(q["query"])
        r = recall_at_k(ranked, q["expect"], win)
        m = mrr(ranked, q["expect"])
        rows.append({"query": q["query"], "recall": r, "mrr": m,
                     "expect": q["expect"], "got": ranked[:k]})
        rsum += r
        msum += m
    n = len(queries) or 1
    return {"recall_at_k": rsum / n, "mrr": msum / n, "n": len(queries), "rows": rows}
