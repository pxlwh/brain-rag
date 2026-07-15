from __future__ import annotations
import json
import sqlite3
import struct

import sqlite_vec

from .corpus import Chunk


def _serialize(vec: list[float]) -> bytes:
    return struct.pack("%sf" % len(vec), *vec)


class Store:
    """SQLite-backed hybrid index: a chunks table, a sqlite-vec vec0 table for
    embeddings, and a standard FTS5 table for keyword search. The three share a
    single rowid (chunks.id) so a row can be deleted from all three together."""

    def __init__(self, db_path: str, dim: int):
        self.dim = dim
        self.db = sqlite3.connect(db_path)
        self.db.enable_load_extension(True)
        sqlite_vec.load(self.db)
        self.db.enable_load_extension(False)
        self.db.execute(
            """CREATE TABLE IF NOT EXISTS chunks(
                id INTEGER PRIMARY KEY, source_path TEXT, repo TEXT, heading TEXT,
                text TEXT, frontmatter TEXT, content_hash TEXT, agent TEXT)"""
        )
        # migrate pre-agent DBs in place (CREATE IF NOT EXISTS never adds a column);
        # existing rows stay NULL until the next reindex re-reads their frontmatter.
        cols = {r[1] for r in self.db.execute("PRAGMA table_info(chunks)")}
        if "agent" not in cols:
            self.db.execute("ALTER TABLE chunks ADD COLUMN agent TEXT")
        self.db.execute(
            f"CREATE VIRTUAL TABLE IF NOT EXISTS vec_chunks USING vec0(embedding float[{dim}])"
        )
        self.db.execute(
            "CREATE VIRTUAL TABLE IF NOT EXISTS fts_chunks USING fts5(text)"
        )
        self.db.execute(
            "CREATE TABLE IF NOT EXISTS session_hashes(hash TEXT PRIMARY KEY)"
        )
        self.db.execute(
            """CREATE TABLE IF NOT EXISTS edges(
                src_id INTEGER, dst_id INTEGER, kind TEXT, weight REAL,
                PRIMARY KEY (src_id, dst_id, kind))"""
        )
        self.db.execute(
            """CREATE TABLE IF NOT EXISTS node_layout(
                source_path TEXT PRIMARY KEY, x REAL, y REAL, updated_at TEXT)"""
        )
        self.db.commit()

    def session_seen(self, h: str) -> bool:
        """True if this transcript hash was already ingested (brain-ingest dedup)."""
        return self.db.execute(
            "SELECT 1 FROM session_hashes WHERE hash=?", (h,)).fetchone() is not None

    def mark_session(self, h: str) -> None:
        self.db.execute("INSERT OR IGNORE INTO session_hashes(hash) VALUES(?)", (h,))
        self.db.commit()

    def _delete_source(self, source_path: str) -> None:
        """Delete a source's rows from all three tables WITHOUT committing — the
        caller owns the transaction boundary."""
        rows = [r[0] for r in self.db.execute(
            "SELECT id FROM chunks WHERE source_path=?", (source_path,))]
        for rid in rows:
            self.db.execute("DELETE FROM fts_chunks WHERE rowid=?", (rid,))
            self.db.execute("DELETE FROM vec_chunks WHERE rowid=?", (rid,))
            self.db.execute("DELETE FROM chunks WHERE id=?", (rid,))

    def delete_source(self, source_path: str) -> None:
        self._delete_source(source_path)
        # node_layout is keyed by source_path, not rowid, so _delete_source (shared
        # with replace_source, which must KEEP positions across a re-embed) leaves
        # it. Purge it here — the true-deletion path — or a renamed/forgotten file
        # lingers as a ghost node in the graph. See test_delete_source_purges_*.
        self.db.execute("DELETE FROM node_layout WHERE source_path=?", (source_path,))
        self.db.commit()

    def replace_source(self, source_path: str, items: list[tuple[Chunk, list[float]]]) -> None:
        # delete + re-insert is ONE transaction: a mid-loop failure (e.g. a bad
        # embedding) rolls back to the prior contents instead of leaving the source
        # deleted-but-not-rewritten (silent data loss).
        rids: list[int] = []
        try:
            self._delete_source(source_path)
            for ch, emb in items:
                # agent attribution (distill corpus: which agent's session the fact
                # came from) is a first-class column so scope filters read it without
                # parsing frontmatter JSON per row.
                agent = (ch.frontmatter or {}).get("agent")
                cur = self.db.execute(
                    "INSERT INTO chunks(source_path,repo,heading,text,frontmatter,content_hash,agent) "
                    "VALUES(?,?,?,?,?,?,?)",
                    (ch.source_path, ch.repo, ch.heading, ch.text,
                     json.dumps(ch.frontmatter), ch.content_hash,
                     str(agent) if agent else None))
                rid = cur.lastrowid
                rids.append(rid)
                self.db.execute("INSERT INTO vec_chunks(rowid, embedding) VALUES(?,?)",
                                (rid, _serialize(emb)))
                self.db.execute("INSERT INTO fts_chunks(rowid, text) VALUES(?,?)", (rid, ch.text))
            self.db.commit()
        except Exception:
            self.db.rollback()
            raise
        return rids

    def write_edges(self, edges: list[tuple]) -> None:
        """Replace the kNN edge set (recomputed each full reindex). Structural
        wikilink edges, if ever persisted, use other `kind`s and are untouched."""
        self.db.execute("DELETE FROM edges WHERE kind='knn'")
        self.db.executemany(
            "INSERT OR REPLACE INTO edges(src_id,dst_id,kind,weight) VALUES(?,?,?,?)",
            [e for e in edges if e[2] == "knn"] + [e for e in edges if e[2] != "knn"])
        self.db.commit()

    def knn_neighbors_for_source(self, source_path: str, k: int) -> list[dict]:
        """Resolve a file's kNN edges into neighbor hits (one per distinct other
        source, strongest first), shaped like resolve_link. The graph traverses files,
        so a file's chunk-level kNN edges are unioned and folded to source granularity."""
        ids = [r[0] for r in self.db.execute(
            "SELECT id FROM chunks WHERE source_path=?", (source_path,))]
        if not ids:
            return []
        q = ("SELECT dst_id, weight FROM edges WHERE kind='knn' AND src_id IN (%s) "
             "ORDER BY weight DESC" % ",".join("?" * len(ids)))
        out, seen = [], {source_path}
        for dst, weight in self.db.execute(q, ids):
            r = self.db.execute(
                "SELECT source_path,repo,heading,text,frontmatter,agent FROM chunks WHERE id=?",
                (dst,)).fetchone()
            if not r or r[0] in seen:
                continue
            seen.add(r[0])
            text = r[3]
            out.append({"score": float(weight), "source_path": r[0], "repo": r[1], "heading": r[2],
                        "frontmatter": json.loads(r[4]), "agent": r[5],
                        "snippet": text[:300] + ("…" if len(text) > 300 else "")})
            if len(out) >= k:
                break
        return out

    def knn_edges(self) -> list[tuple]:
        """All kNN edges folded to file granularity: distinct undirected
        (src_source_path, dst_source_path) pairs, for the graph to draw the semantic
        connections the engine found but no wikilink records."""
        rows = self.db.execute(
            "SELECT s.source_path, d.source_path FROM edges e "
            "JOIN chunks s ON s.id = e.src_id JOIN chunks d ON d.id = e.dst_id "
            "WHERE e.kind='knn'").fetchall()
        seen, out = set(), []
        for s, d in rows:
            if s == d:
                continue
            key = tuple(sorted((s, d)))
            if key in seen:
                continue
            seen.add(key)
            out.append((s, d))
        return out

    def vector_topn(self, qvec: list[float], n: int) -> list[tuple[int, float]]:
        # sqlite-vec KNN requires the `k = ?` constraint (portable across
        # versions); results come back ordered nearest-first.
        return list(self.db.execute(
            "SELECT rowid, distance FROM vec_chunks "
            "WHERE embedding MATCH ? AND k = ?",
            (_serialize(qvec), n)))

    def fts_topn(self, query: str, n: int) -> list[tuple[int, float]]:
        return list(self.db.execute(
            "SELECT rowid, bm25(fts_chunks) FROM fts_chunks "
            "WHERE fts_chunks MATCH ? ORDER BY bm25(fts_chunks) LIMIT ?",
            (query, n)))

    def get(self, rowid: int) -> dict:
        r = self.db.execute(
            "SELECT source_path,repo,heading,text,frontmatter,agent FROM chunks WHERE id=?",
            (rowid,)).fetchone()
        return {"source_path": r[0], "repo": r[1], "heading": r[2], "text": r[3],
                "frontmatter": json.loads(r[4]), "agent": r[5]}

    def all_source_hashes(self) -> dict:
        return {r[0]: r[1] for r in self.db.execute(
            "SELECT source_path, content_hash FROM chunks")}

    def all_docs(self) -> list[dict]:
        """One row per corpus file: id, repo, frontmatter, joined text, chunk count.
        Feeds the graph view (links live in the text; tags in the frontmatter)."""
        out = []
        for sp, repo, fm, agent, text, n in self.db.execute(
                "SELECT source_path, repo, frontmatter, max(agent), group_concat(text, '\n'), count(*) "
                "FROM chunks GROUP BY source_path ORDER BY source_path"):
            try:
                fmd = json.loads(fm) if fm else {}
            except (ValueError, TypeError):
                fmd = {}
            out.append({"id": sp, "repo": repo, "frontmatter": fmd if isinstance(fmd, dict) else {},
                        "agent": agent, "text": text or "", "chunk_count": n})
        return out

    def get_layout(self) -> dict:
        """All stored force positions: {source_path: {x, y}}."""
        return {r[0]: {"x": r[1], "y": r[2]} for r in self.db.execute(
            "SELECT source_path, x, y FROM node_layout")}

    def upsert_layout(self, positions: dict) -> None:
        """Persist {source_path: {x, y}} from the client after layout settles."""
        import datetime
        now = datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds")
        self.db.executemany(
            "INSERT INTO node_layout(source_path, x, y, updated_at) VALUES(?,?,?,?)"
            " ON CONFLICT(source_path) DO UPDATE SET x=excluded.x, y=excluded.y,"
            " updated_at=excluded.updated_at",
            [(sp, pos["x"], pos["y"], now) for sp, pos in positions.items()])
        self.db.commit()

    def text_for_source(self, source_path: str) -> str:
        """All chunk text for a file, joined — so wikilinks anywhere in the file are
        visible even after the file was split into multiple chunks."""
        return "\n".join(r[0] for r in self.db.execute(
            "SELECT text FROM chunks WHERE source_path=? ORDER BY id", (source_path,)))

    def resolve_link(self, name: str) -> dict | None:
        """Resolve a memory wikilink [[name]] to its file's lead chunk, hit-shaped
        (score 0.0 — it is a graph neighbor, not similarity-ranked)."""
        r = self.db.execute(
            "SELECT source_path, repo, heading, text, frontmatter, agent FROM chunks "
            "WHERE source_path LIKE ? ORDER BY id LIMIT 1", (f"%/{name}.md",)).fetchone()
        if not r:
            return None
        text = r[3]
        return {"score": 0.0, "source_path": r[0], "repo": r[1], "heading": r[2],
                "frontmatter": json.loads(r[4]), "agent": r[5],
                "snippet": text[:300] + ("…" if len(text) > 300 else "")}
