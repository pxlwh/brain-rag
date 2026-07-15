from __future__ import annotations

import logging
import os

from fastembed import TextEmbedding

# bge-small's window is 512 tokens; past it the encoder silently truncates and the
# chunk's tail never reaches the vector. ~4 chars/token, with headroom, is the cheap
# proxy guard (no tokenizer load). pack_memory keeps memory under this; transcript
# ingestion is a new chunk source, so the guard is its safety net.
EMBED_MAX_CHARS = int(os.environ.get("BRAIN_EMBED_MAX_CHARS") or 2000)


def oversized(texts: list[str], max_chars: int = EMBED_MAX_CHARS) -> list[int]:
    """Indices of texts that exceed the encoder window (would truncate silently)."""
    return [i for i, t in enumerate(texts) if len(t) > max_chars]


class Embedder:
    """Thin wrapper over FastEmbed (ONNX, CPU). bge-small-en-v1.5 → 384-dim.

    Passing an explicit thread count stops onnxruntime from trying (and failing)
    to set CPU affinity inside a cpuset-restricted LXC — quiets the
    pthread_setaffinity_np warnings."""

    def __init__(self, model: str = "BAAI/bge-small-en-v1.5", threads: int | None = None):
        kwargs: dict = {"model_name": model}
        if threads and threads > 0:
            kwargs["threads"] = threads
        self._m = TextEmbedding(**kwargs)
        self.dim = 384

    def embed(self, texts: list[str]) -> list[list[float]]:
        over = oversized(texts)
        if over:
            logging.warning(
                "brain-rag embed: %d/%d chunk(s) exceed %d chars; encoder truncates the tail",
                len(over), len(texts), EMBED_MAX_CHARS)
        return [v.tolist() for v in self._m.embed(texts)]


class Reranker:
    """Cross-encoder reranker (ONNX, CPU) over the top hybrid candidates. Same
    affinity-quieting thread handling as Embedder. Built lazily by the engine so a
    rerank-off query never pays the model load."""

    def __init__(self, model: str = "Xenova/ms-marco-MiniLM-L-6-v2", threads: int | None = None):
        from fastembed.rerank.cross_encoder import TextCrossEncoder
        kwargs: dict = {"model_name": model}
        if threads and threads > 0:
            kwargs["threads"] = threads
        self._m = TextCrossEncoder(**kwargs)

    def rerank(self, query: str, docs: list[str]) -> list[float]:
        return list(self._m.rerank(query, docs))
