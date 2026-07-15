from __future__ import annotations
import hashlib
import os
import re
from dataclasses import dataclass, field
from pathlib import Path

import yaml

_FM = re.compile(r"^---\n(.*?)\n---\n", re.DOTALL)
_HEADING = re.compile(r"^#{1,6}\s+(.*)$")
_BOLD = re.compile(r"^\*\*(.+?)\*\*")
# Memory files have no markdown headings; they are blank-line paragraphs led by
# **bold** pseudo-headers. Pack those paragraphs into chunks that fit the 512-token
# encoder window (~4 chars/token) with headroom for the query, so both the embedder
# and the reranker see focused units instead of a truncated whole file.
DEFAULT_MEM_BUDGET = int(os.environ.get("BRAIN_MEMORY_CHUNK_CHARS") or 1500)

# The distill corpus carries UNAPPROVED proposals in a proposals/ subdir (the
# review-UI inbox rides the repo so the client and engine host share it). They must never
# be searchable before approval, this skip is structural, not env-driven, so
# a missing BRAIN_EXCLUDE entry can't leak one, and index_paths inherits it (it
# filters through load_chunks). Scoped to repo=distill: other corpora may own a
# real proposals/ dir someday.
_DISTILL_INERT = ("proposals",)


def _distill_inert(repo: str, root: str, sp: str) -> bool:
    rel = os.path.relpath(sp, root)
    return repo == "distill" and rel.split(os.sep, 1)[0] in _DISTILL_INERT


@dataclass
class Chunk:
    source_path: str
    repo: str
    heading: str
    text: str
    frontmatter: dict = field(default_factory=dict)
    content_hash: str = ""


def _parse(md: str) -> tuple[dict, str]:
    m = _FM.match(md)
    if not m:
        return {}, md
    try:
        fm = yaml.safe_load(m.group(1)) or {}
    except yaml.YAMLError:
        fm = {}
    return (fm if isinstance(fm, dict) else {}), md[m.end():]


def _hash(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _split_headings(body: str) -> list[tuple[str, str]]:
    parts: list[tuple[str, str]] = []
    cur_head, cur = "", []
    for line in body.splitlines():
        h = _HEADING.match(line)
        if h:
            if cur and "\n".join(cur).strip():
                parts.append((cur_head, "\n".join(cur).strip()))
            cur_head, cur = h.group(1).strip(), []
        else:
            cur.append(line)
    if cur and "\n".join(cur).strip():
        parts.append((cur_head, "\n".join(cur).strip()))
    return parts or [("", body.strip())]


def _lead_heading(text: str) -> str:
    m = _BOLD.match(text.strip())
    return m.group(1).strip() if m else ""


def pack_memory(body: str, budget: int) -> list[tuple[str, str]]:
    """Greedy-pack blank-line paragraph blocks into chunks no larger than `budget`
    chars (a single oversized block becomes its own chunk). Each chunk carries the
    bold pseudo-header it leads with, or '' . Format-agnostic: works whether a file
    uses bold headers, lists, or plain paragraphs."""
    blocks = [b.strip() for b in re.split(r"\n\s*\n", body.strip()) if b.strip()]
    if not blocks:
        return [("", body.strip())]
    chunks: list[str] = []
    cur: list[str] = []
    cur_len = 0
    for b in blocks:
        if cur and cur_len + len(b) > budget:
            chunks.append("\n\n".join(cur))
            cur, cur_len = [], 0
        cur.append(b)
        cur_len += len(b) + 2
    if cur:
        chunks.append("\n\n".join(cur))
    return [(_lead_heading(c), c) for c in chunks]


def list_corpus_files(roots: list[tuple[str, str]], exclude: list[str]) -> list[dict]:
    """Every corpus .md file with whether it has a body (content after frontmatter).
    Used by ingest verification: a file with a body but no chunks in the store is a
    silent failure; a frontmatter-only file legitimately has none."""
    excl = [str(Path(e)) for e in exclude]
    excl_names = [Path(e).name for e in excl]
    out = []
    for repo, root in roots:
        if repo == "code":
            for p in _walk_code(root):
                out.append({"path": str(p), "repo": repo, "has_body": True})
            continue
        for p in sorted(Path(root).rglob("*.md")):
            sp = str(p)
            if any(sp == e or sp.startswith(e + "/") for e in excl):
                continue
            if any(("/" + name + "/") in sp for name in excl_names):
                continue
            if _distill_inert(repo, root, sp):
                continue
            _, body = _parse(p.read_text(encoding="utf-8", errors="replace"))
            out.append({"path": sp, "repo": repo, "has_body": bool(body.strip())})
    return out


# ── code corpus: source files, not markdown ──────────────────────────────
# A fourth corpus modality. No frontmatter, no headings, no graph. Source is
# walked by extension, noise is hard-excluded, and files window into line
# blocks so exact-term (FTS) and semantic recall both work on real code.
CODE_EXTS = {
    ".py", ".c", ".h", ".cpp", ".hpp", ".cc", ".sh", ".fish", ".nix", ".lua",
    ".js", ".mjs", ".ts", ".jsx", ".tsx", ".php", ".rs", ".go", ".rb", ".java",
    ".css", ".scss", ".html", ".sql", ".toml", ".cfg", ".conf", ".vue", ".svelte",
}
CODE_NAMES = {"Makefile", "Dockerfile", "Justfile"}
CODE_EXCLUDE_DIRS = {
    ".git", ".venv", "venv", "env", "node_modules", "__pycache__", ".mypy_cache",
    ".pytest_cache", ".ruff_cache", ".tox", "site-packages", "dist", "build",
    "target", ".cache", "vendor", ".next", ".svelte-kit", "htmlcov", ".egg-info",
}
CODE_EXCLUDE_FILES = {"package-lock.json", "uv.lock", "poetry.lock", "Cargo.lock",
                      "yarn.lock", "pnpm-lock.yaml"}
CODE_EXCLUDE_SUFFIX = (".min.js", ".min.css", ".map", ".lock")
CODE_MAX_BYTES = 200_000
CODE_WINDOW = 60


def _is_code_file(p: Path) -> bool:
    if p.name in CODE_EXCLUDE_FILES or p.name.endswith(CODE_EXCLUDE_SUFFIX):
        return False
    return p.suffix in CODE_EXTS or p.name in CODE_NAMES


def _walk_code(root: str):
    for p in sorted(Path(root).rglob("*")):
        if not p.is_file():
            continue
        if any(part in CODE_EXCLUDE_DIRS for part in p.parts):
            continue
        if not _is_code_file(p):
            continue
        try:
            if p.stat().st_size > CODE_MAX_BYTES:
                continue
        except OSError:
            continue
        yield p


def _code_chunks(sp: str, repo: str, text: str):
    lines = text.splitlines()
    for i in range(0, len(lines), CODE_WINDOW):
        window = lines[i:i + CODE_WINDOW]
        txt = "\n".join(window)
        if txt.strip():
            head = "%s:%d-%d" % (Path(sp).name, i + 1, i + len(window))
            yield Chunk(sp, repo, head, txt, {}, _hash(txt))


def load_chunks(roots: list[tuple[str, str]], exclude: list[str],
                mem_budget: int = DEFAULT_MEM_BUDGET) -> list[Chunk]:
    excl = [str(Path(e)) for e in exclude]
    excl_names = [Path(e).name for e in excl]
    out: list[Chunk] = []
    for repo, root in roots:
        if repo == "code":
            for p in _walk_code(root):
                sp = str(p)
                if any(sp == e or sp.startswith(e + "/") for e in excl):
                    continue
                out.extend(_code_chunks(
                    sp, repo, p.read_text(encoding="utf-8", errors="replace")))
            continue
        for p in sorted(Path(root).rglob("*.md")):
            sp = str(p)
            if any(sp == e or sp.startswith(e + "/") for e in excl):
                continue
            if any(("/" + name + "/") in sp for name in excl_names):
                continue
            if _distill_inert(repo, root, sp):
                continue
            fm, body = _parse(p.read_text(encoding="utf-8", errors="replace"))
            if repo == "memory":
                for head, txt in pack_memory(body, mem_budget):
                    if txt.strip():
                        out.append(Chunk(sp, repo, head, txt, fm, _hash(txt)))
            else:
                for head, txt in _split_headings(body):
                    if txt.strip():
                        out.append(Chunk(sp, repo, head, txt, fm, _hash(txt)))
    return out
