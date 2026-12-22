"""Timestamped Callwatch wrapper — extends `lixinqi/callwatch` with per-hit monotonic timestamps.

Usage (drop-in replacement for `python -m callwatch`):
    python -m metaops.timed_callwatch --max-user-code-stack-length -1 -f json -q \
        --allowed-dirs /root/miles/miles -o rank_0.json worker.py [args...]

Every `Hit` in the emitted `callwatch/1` JSON preserves 100% schema compatibility
with `lixinqi/callwatch` (`get_stacks_diff_by_func_name` works verbatim) while adding
`first_seen_us` (monotonic microseconds from recorder start) so whitebox sequence
edit-distance and temporal alignment evaluators can score both call order and timing.
"""

from __future__ import annotations

import sys
import time
from typing import Any


def install_timestamp_hook() -> None:
    """Monkey-patch `callwatch.recorder.Hit` and `Recorder._on_new_stack` with monotonic timestamps."""
    import callwatch.recorder as cw_rec  # type: ignore[import-not-found]

    if getattr(cw_rec, "_metaops_ts_installed", False):
        return

    t0_ns = time.perf_counter_ns()
    orig_as_dict = cw_rec.Hit.as_dict
    orig_on_new_stack = cw_rec.Recorder._on_new_stack

    def _timed_as_dict(self: Any) -> dict[str, Any]:
        d = orig_as_dict(self)
        ts = getattr(self, "first_seen_us", None)
        if ts is not None:
            d["first_seen_us"] = round(float(ts), 1)
        return d

    def _timed_on_new_stack(self: Any, frame: Any, key: int, raw: Any = None) -> None:
        ts_us = (time.perf_counter_ns() - t0_ns) / 1000.0
        before = len(self.hits)
        orig_on_new_stack(self, frame, key, raw)
        if len(self.hits) > before:
            self.hits[-1].first_seen_us = ts_us

    cw_rec.Hit.as_dict = _timed_as_dict
    cw_rec.Recorder._on_new_stack = _timed_on_new_stack
    cw_rec._metaops_ts_installed = True


def main(argv: list[str] | None = None) -> int:
    install_timestamp_hook()
    from callwatch.cli import main as cw_main  # type: ignore[import-not-found]

    return int(cw_main(argv))


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
