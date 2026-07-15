import json
import os


def env_bool(key: str, default: bool = False) -> bool:
    """Parse a boolean env var; unset -> default. Falsy: 0/""/false/no."""
    v = os.environ.get(key)
    if v is None:
        return default
    return v.strip().lower() not in ("0", "", "false", "no")


def env_json(key: str, default):
    """Parse a JSON env var; unset or unparseable -> default (no raise)."""
    v = os.environ.get(key)
    if not v:
        return default
    try:
        return json.loads(v)
    except (ValueError, TypeError):
        return default


DIM = 384
THREADS = int(os.environ.get("BRAIN_THREADS") or (os.cpu_count() or 2))
DB_PATH = os.environ.get("BRAIN_DB", "/var/lib/brain-rag/brain.db")
DOCS = os.environ.get("BRAIN_DOCS", "/srv/corpus/docs")
MEMORY = os.environ.get("BRAIN_MEMORY", "/srv/corpus/memory")
EXCLUDE = [e for e in os.environ.get("BRAIN_EXCLUDE", os.path.join(DOCS, "book")).split(":") if e]
def _extra_roots():
    """Declarative extra corpus sources: BRAIN_EXTRA_ROOTS='name:path,name2:path2'.
    A new source is one env entry, not a code change."""
    out = []
    for item in os.environ.get("BRAIN_EXTRA_ROOTS", "").split(","):
        item = item.strip()
        if ":" in item:
            name, path = item.split(":", 1)
            if name.strip() and path.strip():
                out.append((name.strip(), path.strip()))
    return out


ROOTS = [("docs", DOCS), ("memory", MEMORY)] + _extra_roots()
INGEST_ALERT = os.environ.get("BRAIN_INGEST_ALERT", "/var/lib/brain-rag/ingest-alert")
SYNC_ALERT = os.environ.get("BRAIN_SYNC_ALERT", "/var/lib/brain-rag/sync-alert")
EVAL_ALERT = os.environ.get("BRAIN_EVAL_ALERT", "/var/lib/brain-rag/eval-alert")
METRICS_FILE = os.environ.get("BRAIN_METRICS_FILE", "/var/lib/node_exporter/brain-rag.prom")
HEALTHCHECK_URL = os.environ.get("BRAIN_HEALTHCHECK_URL", "")
FEEDBACK_MIN_FREQ = int(os.environ.get("BRAIN_FEEDBACK_MIN_FREQ") or 3)
FEEDBACK_GAP_MIN = int(os.environ.get("BRAIN_FEEDBACK_GAP_MIN") or 3)
DOCAUDIT_FILE = os.environ.get("BRAIN_DOCAUDIT_FILE", "/var/lib/brain-rag/docaudit.json")
DOCAUDIT_FLOOR_DAYS = int(os.environ.get("BRAIN_DOCAUDIT_FLOOR_DAYS") or 120)

QUERY_MODEL = os.environ.get("BRAIN_QUERY_MODEL", "claude-sonnet-4-6")
# additive blend bonus when a query token matches the doc's filename stem; 0 disables.
# large enough to outrank a rival pinned at 1.0 by min-max norm (see search.py)
TITLE_BOOST = float(os.environ.get("BRAIN_TITLE_BOOST") or 0.35)
QUERY_LOG = os.environ.get("BRAIN_QUERY_LOG", "/var/lib/brain-rag/query-log.jsonl")
GAP_FLOOR = float(os.environ.get("BRAIN_GAP_FLOOR") or 0.30)
EVAL_PATH = os.environ.get(
    "BRAIN_EVAL_PATH",
    os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(__file__))), "eval", "queries.jsonl"),
)
EVAL_LOG = os.environ.get("BRAIN_EVAL_LOG", "/var/lib/brain-rag/eval-log.jsonl")
# regression deltas, sized above 1-query noise on the ~22-query set (1/22 ~ 0.045)
EVAL_DELTA_RECALL = float(os.environ.get("BRAIN_EVAL_DELTA_RECALL") or 0.10)
EVAL_DELTA_MRR = float(os.environ.get("BRAIN_EVAL_DELTA_MRR") or 0.08)
# Default OFF: the cross-encoder reranks well on recall@8 (+0.10 on the eval set)
# but its score is a logit, not the 0-1 blend that ground()'s dupe_threshold and
# the gap floor are tuned against. Opt in with BRAIN_RERANK=1 once those are
# re-tuned (and memory is chunked by section so the 512-token window fits).
RERANK = (os.environ.get("BRAIN_RERANK", "0") not in ("0", "", "false", "no"))
RERANK_MODEL = os.environ.get("BRAIN_RERANK_MODEL", "Xenova/ms-marco-MiniLM-L-6-v2")
RERANK_TOPN = int(os.environ.get("BRAIN_RERANK_TOPN") or 30)
RERANK_MODE = os.environ.get("BRAIN_RERANK_MODE", "rrf")  # rrf (fuse) | replace
ENGINE_SOCKET = os.environ.get("BRAIN_ENGINE_SOCKET", "/run/brain-rag/engine.sock")
# Optional TCP transport for a remote engine host. Gated on a token: the daemon only
# binds TCP when a token is set, and the client only tries TCP when it has one, so a
# host without the token (or without the secret file) silently uses the local socket.
# Host defaults to localhost; override via env.
ENGINE_TCP_HOST = os.environ.get("BRAIN_ENGINE_TCP_HOST", "127.0.0.1")
ENGINE_TCP_PORT = int(os.environ.get("BRAIN_ENGINE_TCP_PORT") or 8801)


def _engine_token() -> str:
    t = os.environ.get("BRAIN_ENGINE_TOKEN")
    if t:
        return t.strip()
    try:
        with open(os.path.expanduser("~/.config/brain-rag/engine.token")) as fh:
            return fh.read().strip()
    except OSError:
        return ""


ENGINE_TOKEN = _engine_token()

# Proactive push (UserPromptSubmit auto-recall). Threshold is on the cross-encoder
# RERANK logit (an absolute relevance signal: relevant chunks score +4..+7,
# irrelevant -9..-11), so a small positive cleanly gates out off-topic prompts. The
# per-query-normalized blend score can't gate this (its top is always ~1.0).
PUSH_THRESHOLD = float(os.environ.get("BRAIN_PUSH_THRESHOLD") or 1.0)
PUSH_MAX_CHARS = int(os.environ.get("BRAIN_PUSH_MAX_CHARS") or 1500)
GRAPH_NEIGHBORS = int(os.environ.get("BRAIN_GRAPH_NEIGHBORS") or 3)
DOCS_REPO = os.environ.get("BRAIN_DOCS_REPO", os.path.expanduser("~/corpus/docs"))
MEMORY_REPO = os.environ.get("BRAIN_MEMORY_REPO", os.path.expanduser("~/corpus/memory"))
MEMORY_SUBDIR = os.environ.get("BRAIN_MEMORY_SUBDIR", "memory")
# apply targets for the distill pipeline (override via env; default to the source repos).
APPLY_DOCS_REPO = os.environ.get("BRAIN_APPLY_DOCS", DOCS_REPO)
APPLY_MEMORY_REPO = os.environ.get("BRAIN_APPLY_MEMORY", MEMORY_REPO)
APPLY_DISTILL_REPO = os.environ.get("BRAIN_APPLY_DISTILL", os.path.expanduser("~/repos/distill"))


def _review_token() -> str:
    """Write gate for the distill review endpoints. The review host is network-gated
    but not per-user authed, so promotion (the human gate itself) needs a shared
    secret. FAIL CLOSED: no token configured means every review write is refused."""
    t = os.environ.get("BRAIN_REVIEW_TOKEN")
    if t:
        return t.strip()
    try:
        with open(os.path.expanduser("~/.config/brain-rag/review.token")) as fh:
            return fh.read().strip()
    except OSError:
        return ""


REVIEW_TOKEN = _review_token()

# --- v3 ---
# Transcript ingestion (manual brain-ingest CLI; session hashes live in the main DB)
INGEST_MAX_CHARS = int(os.environ.get("BRAIN_INGEST_MAX_CHARS") or 24_000)
# Intent-tuned retrieval. OFF until the eval gate validates the per-class weights.
INTENT_CLASSIFY = env_bool("BRAIN_INTENT_CLASSIFY", False)
INTENT_WEIGHTS = env_json("BRAIN_INTENT_WEIGHTS", {
    "factual":     {"vec_w": 0.45, "kw_w": 0.55, "k": 5},
    "procedural":  {"vec_w": 0.30, "kw_w": 0.70, "k": 10},
    "conceptual":  {"vec_w": 0.80, "kw_w": 0.20, "k": 12},
    "exploratory": {"vec_w": 0.65, "kw_w": 0.35, "k": 15},
})
# kNN semantic graph edges. ON: eval gate cleared (+0.091 recall, +0.010 MRR, 2026-06-26).
GRAPH_KNN = env_bool("BRAIN_GRAPH_KNN", True)
GRAPH_KNN_K = int(os.environ.get("BRAIN_GRAPH_KNN_K") or 3)
# Multi-query: max concurrent sub-queries fused with RRF.
PARALLEL_MAX = int(os.environ.get("BRAIN_PARALLEL_MAX") or 4)
# --- capture v2 ---
# Implicit capture: a used search whose top hit scored below this = a coverage gap hint.
LOW_COVERAGE_FLOOR = float(os.environ.get("BRAIN_LOW_COVERAGE_FLOOR") or 0.45)
CANDIDATES_PATH = os.environ.get(
    "BRAIN_CANDIDATES_PATH",
    os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(__file__))), "eval", "candidates.jsonl"),
)
