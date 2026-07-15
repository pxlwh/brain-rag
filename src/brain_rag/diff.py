"""brain-diff: what the brain learned recently. Plain git log over the docs + memory
repos, grouped by action, formatted for glow. The cheap half of temporal awareness — a
session-start briefing on how the brain changed while you were away."""
from __future__ import annotations
import os
import subprocess
import sys

_LABEL = {"A": "added", "M": "updated", "D": "dropped"}


def changes_since(repo: str, since: str, subdir: str = "", run=subprocess.run) -> dict:
    """`.md` files in `repo` touched since `since` (a git date like "1 week ago"), grouped
    by their MOST RECENT action: {added, updated, dropped}. git log is newest-first, so the
    first status seen for a path is its latest action."""
    args = ["git", "-C", repo, "log", f"--since={since}", "--name-status",
            "--pretty=format:", "--no-renames"]
    if subdir:
        args += ["--", subdir]
    try:
        out = run(args, capture_output=True, text=True)
    except OSError:
        return {"added": [], "updated": [], "dropped": []}
    seen: dict = {}
    for line in (getattr(out, "stdout", "") or "").splitlines():
        if "\t" not in line:
            continue
        st, path = line.rstrip().split("\t", 1)
        if path.endswith(".md") and path not in seen:
            seen[path] = st[0]
    groups: dict = {"added": [], "updated": [], "dropped": []}
    for path, st in seen.items():
        g = _LABEL.get(st)
        if g:
            groups[g].append(os.path.basename(path))
    for k in groups:
        groups[k] = sorted(set(groups[k]))   # collapse basename collisions (many README.md)
    return groups


def render_diff(sections: list, since: str, compact: bool = False) -> str:
    """sections: [(title, groups), ...] -> markdown briefing. compact = a few lines for a
    SessionStart inject (counts + added/dropped names; the long updated list is just a #)."""
    if compact:
        if not any(any(g.values()) for _, g in sections):
            return f"brain · since {since}: nothing new\n"
        counts = "  ·  ".join(
            f"{t} +{len(g['added'])} ~{len(g['updated'])} -{len(g['dropped'])}"
            for t, g in sections if any(g.values()))
        lines = [f"brain · since {since} — {counts}"]
        added = [f for _, g in sections for f in g["added"]]
        dropped = [f for _, g in sections for f in g["dropped"]]
        if added:
            lines.append("added: " + ", ".join(added))
        if dropped:
            lines.append("dropped: " + ", ".join(dropped))
        return "\n".join(lines) + "\n"
    body = []
    for title, g in sections:
        if not any(g.values()):
            continue
        body.append(f"## {title}")
        for key in ("added", "updated", "dropped"):
            if g[key]:
                body.append(f"**{key}** ({len(g[key])}): " + ", ".join(g[key]))
        body.append("")
    head = f"# brain · since {since}\n"
    return head + ("\n" + "\n".join(body) if body else "\nNothing new.\n")


def main(argv=None):
    from . import config
    argv = sys.argv[1:] if argv is None else argv
    compact = "--brief" in argv
    argv = [a for a in argv if a != "--brief"]
    since = " ".join(argv) if argv else "1 week ago"
    sections = [
        ("docs", changes_since(config.DOCS_REPO, since)),
        ("memory", changes_since(config.MEMORY_REPO, since, subdir=config.MEMORY_SUBDIR)),
    ]
    sys.stdout.write(render_diff(sections, since, compact=compact))


if __name__ == "__main__":
    main()
