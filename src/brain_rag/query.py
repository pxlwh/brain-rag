"""brain-query: ask the brain a question and get a synthesized, cited answer.

Retrieves the most relevant docs + memory chunks (the same hybrid search the
MCP/CLI use) and hands them to an LLM, which answers grounded ONLY in that
context and cites the source files. The natural "ask the brain" front end: it rides
on retrieval quality, so chunking and reranker work flow straight through. Pure
logic (build_context, answer) is dependency-injected for tests; the real search and
claude calls are thin shells, matching capture.py."""
from __future__ import annotations
import contextlib
import itertools
import json
import os
import subprocess
import sys
import threading
import time

from . import config


@contextlib.contextmanager
def spinner(label: str):
    """Animate a stderr spinner while a slow phase runs, then wipe the line. Only
    animates on a TTY — piped/redirected output stays clean. Answer goes to stdout,
    so the spinner (stderr) never pollutes a captured answer."""
    if not sys.stderr.isatty():
        yield
        return
    stop = threading.Event()

    def run():
        for ch in itertools.cycle("⠋⠙⠹⠸⠼⠴⠦⠧⠇⠏"):
            if stop.is_set():
                break
            sys.stderr.write(f"\r\033[2m{ch} {label}…\033[0m")
            sys.stderr.flush()
            time.sleep(0.08)

    t = threading.Thread(target=run, daemon=True)
    t.start()
    try:
        yield
    finally:
        stop.set()
        t.join()
        sys.stderr.write("\r\033[K")  # carriage return + clear to end of line
        sys.stderr.flush()


def build_context(hits: list[dict], max_chars: int = 6000) -> str:
    """Numbered, cited context block. Each hit becomes `[n] source_path (heading)`
    plus its snippet, packed up to max_chars so a long hit list cannot blow the
    prompt."""
    parts: list[str] = []
    used = 0
    for i, h in enumerate(hits, 1):
        src = h.get("source_path", "?")
        head = h.get("heading") or ""
        body = h.get("snippet") or h.get("text") or ""
        # a kNN hit is a semantic neighbour the engine surfaced, NOT a link pax drew —
        # mark it so the synthesizer can point out the implicit connection.
        knn = "  [semantic neighbor — no explicit link]" if h.get("knn") else ""
        block = f"[{i}] {src}" + (f" ({head})" if head else "") + knn + f"\n{body}\n"
        if parts and used + len(block) > max_chars:
            break
        parts.append(block)
        used += len(block)
    return "\n".join(parts)


def answer(question: str, search_fn, claude_fn, on_phase=None) -> str:
    """Retrieve, then synthesize. search_fn(question) -> hits; claude_fn(question,
    context) -> answer text. Returns a plain 'not in the brain' line when retrieval
    is empty, so the model is never asked to answer from nothing. on_phase(name) is
    an optional context manager per stage (used for the CLI spinner); the synthesis
    phase is skipped on an empty retrieval."""
    phase = on_phase or (lambda _name: contextlib.nullcontext())
    with phase("searching the brain"):
        hits = search_fn(question) or []
    if not hits:
        return "Not in the corpus (no relevant docs/memory chunks)."
    ctx = build_context(hits)
    with phase("synthesizing with sonnet"):
        return claude_fn(question, ctx)


def _brain_search(q: str, k: int = 8) -> list[dict]:
    # rerank=True: brain-query already waits on Sonnet, so spend ~2.3s for recall-1.0
    # context (the right chunks) rather than the faster blend.
    from . import client
    return client.query(q, k=k, rerank=True)


def _claude(question: str, context: str, model: str | None = None) -> str:
    prompt_path = os.path.join(
        os.path.dirname(os.path.dirname(os.path.dirname(__file__))), "prompts", "query.md")
    with open(prompt_path, encoding="utf-8") as fh:
        sys_prompt = fh.read()
    user = f"Question: {question}\n\nBrain context:\n{context}"
    # --strict-mcp-config with no --mcp-config loads ZERO MCP servers (no tool boot
    # stall); pure text-in/text-out, same pattern as capture's extraction call.
    try:
        proc = subprocess.run(
            ["claude", "--print", "--model", model or config.QUERY_MODEL,
             "--no-session-persistence", "--setting-sources", "project",
             "--strict-mcp-config", "--system-prompt", sys_prompt],
            input=user, capture_output=True, text=True, timeout=180)
    except subprocess.TimeoutExpired:
        return "(brain-query timed out)"
    return (proc.stdout or "").strip() or "(no answer)"


def _emit(text: str) -> None:
    """Render the markdown answer through glow when on a TTY (formatted: bold,
    headings, code, lists); raw markdown when piped, so scripts get clean text."""
    import shutil
    import subprocess
    if sys.stdout.isatty() and shutil.which("glow"):
        style = os.path.join(os.path.dirname(__file__), "glow-green.json")
        cmd = ["glow", "-w", "100"]
        if os.path.exists(style):
            cmd += ["-s", style]   # green-on-black theme to match the terminal
        try:
            subprocess.run(cmd + ["-"], input=text, text=True)
            return
        except OSError:
            pass
    print(text)


def main():
    q = " ".join(sys.argv[1:]).strip()
    if not q:
        print("usage: brain-query <question>", file=sys.stderr)
        raise SystemExit(2)
    _emit(answer(q, _brain_search, _claude, on_phase=spinner))


if __name__ == "__main__":
    main()
