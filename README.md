# brain-rag

Hybrid retrieval-augmented search over a corpus of markdown files. Vector and
keyword search fused into one ranking, optionally reranked by a cross-encoder,
served locally over a warm-model daemon, and exposed to LLM tools over MCP.

Point it at a directory of `.md` notes (a docs wiki, a memory store, project notes)
and it becomes a fast, cited answer engine over them.

## What it does

- **Hybrid retrieval.** Dense vector search (fastembed / `BAAI/bge-small-en-v1.5`)
  and BM25 keyword search (SQLite FTS5) run over the same store and are fused with
  min-max-normalized blending, so a query is served by meaning *and* exact terms.
- **Cross-encoder reranking** (`ms-marco-MiniLM`), optional, for when the top result
  has to be right (fact-checking, grounding a claim).
- **Semantic graph.** kNN edges between chunks surface related notes the author never
  explicitly linked, and explicit `[[wikilinks]]` are followed too.
- **Intent-tuned weights.** Queries are classified (factual / procedural / conceptual
  / exploratory) and the vector-vs-keyword blend is tuned per class.
- **Multi-query.** Several sub-questions run in parallel and are merged with
  Reciprocal Rank Fusion, for questions with separable parts.
- **LLM synthesis.** `brain-query` retrieves the best chunks and hands them to an LLM
  (configurable) for a short, *cited* answer grounded only in the corpus.
- **Warm-model daemon.** A persistent process loads the embedder once and serves
  searches over a local Unix socket (and an optional token-gated TCP port for a remote
  host), so a query skips the cold model load every time.
- **MCP server.** Exposes `brain_search`, `brain_multi_search`, `brain_query`,
  `brain_status`, and `brain_diff` as tools, so an LLM agent can search the corpus
  before falling back to grep.

## Architecture

```
corpus.py    load + chunk markdown (frontmatter-aware)
embed.py     fastembed embeddings + cross-encoder reranker
store.py     SQLite store: sqlite-vec vectors + FTS5 keyword + graph edges
indexer.py   full / incremental indexing with drift repair
search.py    hybrid blend, normalization, intent weights, title boost
engine.py    orchestration + the request handler + eval harness
daemon.py    warm-daemon transport (Unix socket + token-gated TCP)
client.py    client transport (TCP first, local socket fallback)
query.py     LLM synthesis over retrieved chunks (cited answers)
mcp_server.py  stdio MCP server exposing the tools
diff.py      "what changed recently" via git log over the corpus
```

## Install

```sh
pip install .          # or: uv pip install .
```

That installs the `brain-engine`, `brain-search`, `brain-query`, `brain-diff`,
`brain-status`, and `brain-mcp` commands.

## Usage

```sh
# point it at your markdown, then index
export BRAIN_DOCS=~/notes/docs
export BRAIN_MEMORY=~/notes/memory
export BRAIN_DB=~/.local/share/brain-rag/brain.db
brain-engine --index-full

# run the warm daemon (serves searches over a local socket)
brain-engine --serve &

# search
brain-search "how does the backup pipeline work"
brain-search --rerank --k 5 "what port does the service use"

# synthesized, cited answer
brain-query "why did we choose ZFS over btrfs"

# what changed in the corpus lately
brain-diff "1 week ago"
```

### MCP

Register `brain-mcp` as an MCP server in your LLM client to give it the
`brain_search` / `brain_query` / `brain_diff` tools. The tool descriptions instruct
the model to search the corpus before reaching for grep, so answers stay grounded in
what you actually wrote down.

## Configuration

Everything is env-driven; the useful knobs:

| Env | Default | Purpose |
|---|---|---|
| `BRAIN_DOCS` / `BRAIN_MEMORY` | `/srv/corpus/*` | corpus roots (markdown) |
| `BRAIN_EXTRA_ROOTS` | (none) | extra named corpora: `name:path,name2:path2` |
| `BRAIN_DB` | `/var/lib/brain-rag/brain.db` | the SQLite store |
| `BRAIN_RERANK` | `0` | enable cross-encoder reranking |
| `BRAIN_GRAPH_KNN` | `1` | semantic-neighbor graph edges |
| `BRAIN_QUERY_MODEL` | `claude-sonnet-4-6` | LLM for `brain-query` synthesis |
| `BRAIN_ENGINE_TCP_HOST` / `_PORT` | `127.0.0.1` / `8801` | optional remote engine |
| `BRAIN_ENGINE_TOKEN` | (none) | shared secret gating the TCP transport |

`brain-query` synthesis uses the Anthropic SDK when `ANTHROPIC_API_KEY` is set.

## Notes

This is a genericized extraction of a personal knowledge engine. The retrieval core,
daemon, and MCP server are intact and reusable; the corpus-specific ingestion,
self-evolution, and web-UI layers of the original are not included here.

## License

MIT, see [LICENSE](LICENSE).
