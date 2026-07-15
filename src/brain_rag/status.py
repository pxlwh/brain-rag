"""brain-status: surface silent failures in the brain pipeline. The system fails
quiet — the engine unreachable, capture under-proposing, or approved proposals
piling unreviewed all happen with no signal (the capture-recall bug proposed 0 for
days unnoticed). This is the one command that says whether the brain is healthy.
Exit code is 0 when healthy, 1 on a problem, so it can back a cron alert."""
from __future__ import annotations
import json
import os
import subprocess

from . import config
from . import qlog


def probe_engine(search):
    """Reachable if a probe query returns hits. The brain always matches a common
    term, so 0 hits (or an exception) means the engine is unreachable or the index
    is empty — the SSH wrapper swallows connection errors into an empty result, so
    an empty result is the only down-signal available."""
    try:
        hits = search("readme")
    except Exception as e:  # noqa: BLE001 -- any failure means not reachable
        return False, f"error: {e}"
    n = len(hits or [])
    return n > 0, f"{n} hits for probe query"


def gap_count(records: list[dict], floor: float, now: float, window_sec: int) -> int:
    """Knowledge gaps in the recent window: queries that returned nothing or whose
    top hit scored below the floor. A rising count means undocumented territory."""
    return sum(1 for r in records
               if (now - r.get("ts", 0)) <= window_sec and qlog.is_gap(r, floor))


def read_sync_alert(path: str) -> list[str]:
    """Unresolved two-writer sync conflicts the clone hooks recorded (non-empty lines)."""
    try:
        return [ln for ln in open(path).read().splitlines() if ln.strip()]
    except OSError:
        return []


def status_lines(engine_ok: bool, engine_detail: str, gaps: int = 0,
                 sync_alerts: int = 0) -> list[str]:
    return [
        f"brain: {'OK' if engine_ok and not sync_alerts else 'PROBLEM'}",
        f"engine: {'OK' if engine_ok else 'DOWN'} ({engine_detail})",
        f"gaps: {gaps} low-confidence queries in window",
        f"sync: {'OK' if not sync_alerts else f'{sync_alerts} unresolved conflict(s)'}",
    ]


def _brain_search(q: str) -> list:
    proc = subprocess.run(
        [os.path.expanduser("~/bin/brain-search"), "--json", q],
        capture_output=True, text=True,
    )
    try:
        return json.loads(proc.stdout or "[]")
    except ValueError:
        return []


def main():
    import time
    ok, detail = probe_engine(_brain_search)
    recs = qlog.read_log(config.QUERY_LOG)
    gaps = gap_count(recs, config.GAP_FLOOR, now=time.time(), window_sec=7 * 24 * 3600)
    sync = read_sync_alert(config.SYNC_ALERT)
    for line in status_lines(ok, detail, gaps=gaps, sync_alerts=len(sync)):
        print(line)
    raise SystemExit(0 if (ok and not sync) else 1)


if __name__ == "__main__":
    main()
