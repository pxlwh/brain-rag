"""Search client. Tries the token-gated TCP transport first (for a remote engine
host), then falls back to the local Unix socket. Either way it returns the engine's
hit list, so callers (capture, brain-query, the CLI) all get the fast path
transparently with a local fallback."""
from __future__ import annotations
import json

from . import config
from . import daemon


def _tcp(req: dict):
    """Token-gated TCP to a remote engine host, or None if not configured / unreachable."""
    if not (config.ENGINE_TCP_HOST and config.ENGINE_TOKEN):
        return None
    return daemon.request((config.ENGINE_TCP_HOST, config.ENGINE_TCP_PORT), req,
                          token=config.ENGINE_TOKEN, timeout=10)


def _local(req: dict) -> list:
    """Local Unix-socket transport to a running engine daemon (the default path)."""
    resp = daemon.request(config.ENGINE_SOCKET, req, timeout=30)
    return resp if resp is not None else []


def query(text: str, k: int = 8, tag=None, status=None, rerank=False, rerank_topn=None,
          graph=False, intent=None, graph_knn=False, repo=None, distill_agent=None,
          tcp_fn=None, local_fn=None) -> list:
    req = {"query": text, "k": k}
    if tag:
        req["tag"] = tag
    if repo:
        req["repo"] = repo if isinstance(repo, str) else ",".join(repo)
    if distill_agent:
        req["distill_agent"] = distill_agent
    if status:
        req["status"] = status
    if intent:
        req["intent"] = intent  # explicit override; engine auto-classifies when off
    if rerank:
        req["rerank"] = True
        if rerank_topn:
            req["rerank_topn"] = rerank_topn
    if graph:
        req["graph"] = True
    if graph_knn:
        req["graph_knn"] = True
    tcp_fn = tcp_fn or _tcp
    local_fn = local_fn or _local
    hits = tcp_fn(req)
    if hits is not None and not (isinstance(hits, dict) and hits.get("error")):
        return hits
    return local_fn(req)


def read_note(slug: str, tcp_fn=None, local_fn=None):
    """Resolve a slug to its full note content via the engine (which owns the
    path-mapping), so callers never reconstruct corpus paths by hand."""
    req = {"read_note": slug}
    resp = (tcp_fn or _tcp)(req)
    if resp is not None and not (isinstance(resp, dict) and resp.get("error") == "unavailable"):
        return resp
    return (local_fn or _local)(req)


def multi_query(queries: list, k: int = 8, merge: str = "rrf", rerank: bool = False,
                intent=None, repo=None, distill_agent=None, tcp_fn=None, local_fn=None) -> list:
    """Multi-query search: the engine runs each sub-query and RRF-merges the results."""
    req = {"queries": list(queries), "k": k, "merge": merge}
    if repo:
        req["repo"] = repo if isinstance(repo, str) else ",".join(repo)
    if distill_agent:
        req["distill_agent"] = distill_agent
    if rerank:
        req["rerank"] = True
    if intent:
        req["intent"] = intent
    tcp_fn = tcp_fn or _tcp
    local_fn = local_fn or _local
    hits = tcp_fn(req)
    if hits is not None and not (isinstance(hits, dict) and hits.get("error")):
        return hits
    return local_fn(req)


def main():
    import argparse
    ap = argparse.ArgumentParser(prog="brain-client")
    ap.add_argument("--queries")  # JSON array -> multi-query (RRF-merged)
    ap.add_argument("--k", type=int, default=8)
    ap.add_argument("--tag")
    ap.add_argument("--status")
    ap.add_argument("--repo")
    ap.add_argument("--intent", choices=["factual", "procedural", "conceptual", "exploratory"])
    ap.add_argument("query", nargs="*")
    a = ap.parse_args()
    if a.queries:
        qs = json.loads(a.queries)
        print(json.dumps(multi_query(qs, k=a.k, intent=a.intent, repo=a.repo)))
        return
    print(json.dumps(query(" ".join(a.query), k=a.k, tag=a.tag, status=a.status, intent=a.intent,
                           repo=a.repo)))


if __name__ == "__main__":
    main()
