from __future__ import annotations
import os

from .corpus import load_chunks, list_corpus_files


def reconcile(files: list[dict], indexed: set) -> dict:
    """files: [{path, has_body}]; indexed: source_paths present in the store. A file
    with a body but absent from the store is a silent ingest failure; a body-less file
    legitimately has no chunks."""
    missing = [f["path"] for f in files if f["has_body"] and f["path"] not in indexed]
    n_indexed = sum(1 for f in files if f["path"] in indexed)
    return {"missing": missing, "n_files": len(files), "n_indexed": n_indexed}


def verify(store, roots, exclude) -> dict:
    """Reconcile what is on disk against what landed in the store."""
    return reconcile(list_corpus_files(roots, exclude), set(store.all_source_hashes().keys()))


def _group(chunks):
    g: dict = {}
    for c in chunks:
        g.setdefault(c.source_path, []).append(c)
    return g


def index_full(store, embedder, roots, exclude, knn_k: int = 0) -> int:
    """Embed and store the entire corpus. Returns the chunk count. When knn_k > 0,
    capture the chunk vectors (sqlite-vec can't read them back) and rebuild the kNN
    semantic edge set — done only on a full reindex, as the edges depend on all
    vectors at once."""
    chunks = load_chunks(roots, exclude)
    rowid_vectors: dict = {}
    seen = set()
    for sp, cs in _group(chunks).items():
        seen.add(os.path.abspath(sp))
        embs = embedder.embed([c.text for c in cs])
        rids = store.replace_source(sp, list(zip(cs, embs)))
        if knn_k:
            for rid, emb in zip(rids, embs):
                rowid_vectors[rid] = emb
    # Purge sources whose files vanished since the last index (rename/forget
    # drift). A full reindex only re-embeds files that still exist, so without
    # this a deleted file's chunks + graph node would linger forever — which is
    # exactly how a renamed note's chunks survived. --full is the drift repair.
    for sp in list(store.all_source_hashes().keys()):
        if os.path.abspath(sp) not in seen:
            store.delete_source(sp)
    if knn_k:
        from .graph import build_knn_edges
        store.write_edges(build_knn_edges(rowid_vectors, knn_k))
    return len(chunks)


def index_paths(store, embedder, paths, roots, exclude) -> None:
    """Re-index only the given source files. Files that no longer exist on disk
    are removed from the index."""
    wanted = set(os.path.abspath(p) for p in paths)
    chunks = [c for c in load_chunks(roots, exclude)
              if os.path.abspath(c.source_path) in wanted]
    for p in paths:
        if not os.path.exists(p):
            ap = os.path.abspath(p)
            for sp in list(store.all_source_hashes().keys()):
                if os.path.abspath(sp) == ap:
                    store.delete_source(sp)
    for sp, cs in _group(chunks).items():
        embs = embedder.embed([c.text for c in cs])
        store.replace_source(sp, list(zip(cs, embs)))
