"""Engine-side query log: every brain-engine search appends one line here, so the
log captures queries from every path (MCP, CLI, capture). It is the measurement
substrate — call frequency, knowledge gaps, and (later) injected-chunk usefulness
all read from it. Writes are best-effort: a log failure never breaks a search."""
from __future__ import annotations
import json
import os


def build_record(query: str, k: int, tag, hits: list[dict], ts: float) -> dict:
    return {
        "ts": ts,
        "query": query,
        "k": k,
        "tag": tag,
        "n_results": len(hits),
        "top_score": hits[0]["score"] if hits else None,
        "source_paths": [h.get("source_path") for h in hits],
    }


def append_log(path: str, record: dict) -> None:
    try:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(record) + "\n")
    except OSError:
        pass  # best-effort: never let logging break a search


def is_gap(record: dict, floor: float) -> bool:
    if record.get("n_results", 0) == 0:
        return True
    top = record.get("top_score")
    return top is not None and top < floor


def read_log(path: str) -> list[dict]:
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


def query_heat(path: str) -> dict[str, float]:
    """Count how often each source_path was returned by the engine.
    Returns {source_path: normalized_frequency} in [0, 1] (max=1.0)."""
    counts: dict[str, int] = {}
    for rec in read_log(path):
        for sp in rec.get("source_paths") or []:
            if sp:
                counts[sp] = counts.get(sp, 0) + 1
    if not counts:
        return {}
    max_count = max(counts.values())
    if max_count == 0:
        return {}
    return {sp: c / max_count for sp, c in counts.items()}
