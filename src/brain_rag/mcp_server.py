"""stdio MCP server exposing the corpus to an MCP client (e.g. Claude Code).

Uses brain_rag.client, so it rides the fast TCP transport when an engine host is
configured, with the local Unix socket as fallback, the same path the CLI and ingest
use. Tools: brain_search, brain_multi_search, brain_query (read), brain_status
(diagnostic), brain_diff (changelog). Writes go through manual ingest / inline edits, not a tool.

The `do_*` functions hold the logic and are unit-tested; the @mcp.tool wrappers just
carry the description the client reads at call-planning time. Every tool degrades to a
structured error instead of raising, so a transport failure yields an actionable result
(distinguishing "engine down" from "not documented", which both used to look like []).
"""
from __future__ import annotations
import json
import os

from mcp.server.fastmcp import FastMCP

from . import client
from . import config
from . import query as query_mod
from . import status as status_mod

mcp = FastMCP("brain-rag")


def _err(e: Exception, query: str = "") -> str:
    return json.dumps({"error": str(e), "hits": [],
                       "fallback": f"grep -rn {json.dumps(query)} {config.DOCS_REPO}"})


def do_search(query, k=8, tag="", status="", rerank=False, intent="", repo="") -> str:
    try:
        return json.dumps(client.query(query, k=k, tag=tag or None, status=status or None,
                                       rerank=rerank, intent=intent or None, repo=repo or None))
    except Exception as e:  # noqa: BLE001 -- degrade, never raise into the MCP framework
        return _err(e, query)


def do_multi(queries, k=8, rerank=False, repo="") -> str:
    try:
        return json.dumps(client.multi_query(queries, k=k, rerank=rerank, repo=repo or None))
    except Exception as e:  # noqa: BLE001
        return _err(e, " ".join(map(str, queries or [])))


def do_status() -> str:
    try:
        ok, detail = status_mod.probe_engine(lambda q: client.query(q, k=3))
        return json.dumps({"reachable": ok, "detail": detail})
    except Exception as e:  # noqa: BLE001
        return json.dumps({"reachable": False, "error": str(e)})


def do_diff(since: str = "1 week ago") -> str:
    try:
        from . import diff as diff_mod
        sections = [
            ("docs", diff_mod.changes_since(config.DOCS_REPO, since)),
            ("memory", diff_mod.changes_since(config.MEMORY_REPO, since,
                                              subdir=config.MEMORY_SUBDIR)),
        ]
        return diff_mod.render_diff(sections, since)
    except Exception as e:  # noqa: BLE001
        return f"(brain-diff unavailable: {e})"




@mcp.tool()
def brain_search(query: str, k: int = 8, tag: str = "", status: str = "", rerank: bool = False,
                 intent: str = "", repo: str = "") -> str:
    """Search the corpus: a docs collection and a memory store, over hybrid semantic +
    keyword retrieval. CALL THIS FIRST before using Bash/grep/Read on any of:
      - the docs corpus (infrastructure, configs, decisions, projects)
      - the memory notes
      - any question about the documented setup, past decisions, or projects
    ALSO call for: "how does X work", "where is X configured", "what's the port for X",
    "what did we decide about X", "is X documented". A missed search means a missed fact
    that someone already wrote down.

    Args:
        query: natural-language question or keywords.
        k: max results (1-50, default 8). k=3 for a quick fact-check, k=15 for broad sweep.
        tag: frontmatter tag filter ("project", "reference", "stub", ...).
        status: frontmatter status filter ("open", "done", "wip", ...).
        rerank: cross-encoder rerank for sharper precision (~+0.5s); use when the first
            result matters (fact-checking, grounding a claim). Adds a `rerank_score` logit.
        intent: optional retrieval profile (factual|procedural|conceptual|exploratory);
            empty lets the engine auto-tune when enabled.
        repo: corpus filter, comma-separated ("docs", "memory", or any extra corpus
            configured via BRAIN_EXTRA_ROOTS). Empty searches all corpora.

    Returns:
        JSON array of {score, source_path, repo, heading, frontmatter, snippet[, rerank_score]}.
        A hit with "knn": true is a SEMANTIC NEIGHBOR the engine surfaced, not an explicit
        link, so if it helps, worth noting the connection is implicit and offering to
        add a [[wikilink]] between the two docs.
        Empty array = not documented yet (write it inline or via manual ingest). On engine
        failure: {error, hits:[], fallback} — take the fallback grep and note why.
    """
    return do_search(query, k=k, tag=tag, status=status, rerank=rerank, intent=intent, repo=repo)


@mcp.tool()
def brain_multi_search(queries: list, k: int = 8, rerank: bool = False, repo: str = "") -> str:
    """Multi-query recall: run several distinct sub-questions and RRF-merge the results.
    Use when a question has separable parts one blended query handles poorly (e.g. "how is
    the server exposed" + "what port does it use").

    Args:
        queries: list of natural-language sub-queries (capped engine-side).
        k: max merged results (default 8).
        rerank: cross-encoder rerank per sub-query before merging.
        repo: corpus filter, comma-separated ("docs", "memory", or any extra corpus
            configured via BRAIN_EXTRA_ROOTS). Empty searches all corpora.

    Returns:
        JSON array of merged hits, or {error, hits:[], fallback} on engine failure.
    """
    return do_multi(queries, k=k, rerank=rerank, repo=repo)


@mcp.tool()
def brain_query(question: str) -> str:
    """Ask the corpus a question and get a synthesized, CITED answer (an LLM, configurable
    via BRAIN_QUERY_MODEL, over the most relevant docs/memory chunks, reranked for recall).
    Use when you want a direct answer rather than raw chunks — "how does X work", "why did
    we choose X". Cites source files by path. If the corpus doesn't cover it, say so.

    Args:
        question: the natural-language question.

    Returns:
        A short, cited answer, or a note that the corpus does not cover it.
    """
    try:
        return query_mod.answer(
            question,
            search_fn=lambda q: client.query(q, k=8, rerank=True),
            claude_fn=query_mod._claude,
        )
    except Exception as e:  # noqa: BLE001
        return f"(brain unavailable: {e}) — fall back to grep {config.DOCS_REPO}"


@mcp.tool()
def brain_status() -> str:
    """Check whether the brain engine is reachable. Call this if brain_search returns an
    error, to confirm whether the engine is up before falling back to grep. Cheap (no model
    load). Returns {reachable, detail, queue} JSON.
    """
    return do_status()


@mcp.tool()
def brain_diff(since: str = "1 week ago") -> str:
    """What the corpus learned recently — files added / updated / dropped across the docs
    and memory since `since` (a git date: "1 week ago", "3 days ago", "yesterday"). Call at
    the start of a session to brief yourself on what changed while you were away, so your
    recall reflects the latest state. Cheap (git log, no model). Returns markdown.
    """
    return do_diff(since)




def main():
    mcp.run()


if __name__ == "__main__":
    main()
