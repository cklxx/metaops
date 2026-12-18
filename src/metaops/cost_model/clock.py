"""Virtual discrete-event and real-time paced GPU simulation clock with Chrome trace export."""

from __future__ import annotations

import json
import threading
import time
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ..config import ClockMode
from .roofline import OpCost, RooflineEstimator


@dataclass
class OpEvent:
    """Single simulated GPU operator execution record."""

    op_name: str
    category: str
    start_us: float
    dur_us: float
    flops: float
    hbm_bytes: float
    comm_bytes: float
    source: str


class SimulationClock:
    """Tracks simulated GPU compute time, operator breakdown, and optional real-time pacing."""

    def __init__(
        self,
        estimator: RooflineEstimator,
        *,
        mode: ClockMode = ClockMode.VIRTUAL,
        paced_batch_threshold_us: float = 2000.0,
        record_events: bool = False,
        max_events: int = 200_000,
    ) -> None:
        self.estimator = estimator
        self.mode = mode
        self.paced_batch_threshold_us = float(paced_batch_threshold_us)
        self.record_events = bool(record_events)
        self.max_events = int(max_events)

        self._lock = threading.Lock()
        self.total_sim_us: float = 0.0
        self.total_ops: int = 0
        self.total_flops: float = 0.0
        self.total_hbm_bytes: float = 0.0
        self.total_comm_bytes: float = 0.0
        self.total_pcie_bytes: float = 0.0
        self.by_category_us: dict[str, float] = defaultdict(float)
        self.by_category_count: dict[str, int] = defaultdict(int)
        self.by_op_us: dict[str, float] = defaultdict(float)
        self.by_op_count: dict[str, int] = defaultdict(int)
        self.by_source_count: dict[str, int] = defaultdict(int)
        self.events: list[OpEvent] = []

        self._wall_start_s: float = time.perf_counter()
        self._paced_slept_us: float = 0.0
        self._pending_pace_us: float = 0.0

    def reset(self) -> None:
        with self._lock:
            self.total_sim_us = 0.0
            self.total_ops = 0
            self.total_flops = 0.0
            self.total_hbm_bytes = 0.0
            self.total_comm_bytes = 0.0
            self.total_pcie_bytes = 0.0
            self.by_category_us.clear()
            self.by_category_count.clear()
            self.by_op_us.clear()
            self.by_op_count.clear()
            self.by_source_count.clear()
            self.events.clear()
            self._wall_start_s = time.perf_counter()
            self._paced_slept_us = 0.0
            self._pending_pace_us = 0.0

    def record(self, cost: OpCost) -> float:
        """Estimate and advance the simulation clock for ``cost``. Returns simulated microseconds."""
        if self.mode == ClockMode.OFF:
            return 0.0
        dur_us, source = self.estimator.estimate_us(cost)
        sleep_s = 0.0
        with self._lock:
            start_us = self.total_sim_us
            self.total_sim_us += dur_us
            self.total_ops += 1
            self.total_flops += cost.flops
            self.total_hbm_bytes += cost.hbm_bytes
            self.total_comm_bytes += cost.comm_bytes
            self.total_pcie_bytes += cost.pcie_bytes
            self.by_category_us[cost.category] += dur_us
            self.by_category_count[cost.category] += 1
            self.by_op_us[cost.op_name] += dur_us
            self.by_op_count[cost.op_name] += 1
            self.by_source_count[source] += 1
            if self.record_events and len(self.events) < self.max_events:
                self.events.append(
                    OpEvent(
                        op_name=cost.op_name,
                        category=cost.category,
                        start_us=start_us,
                        dur_us=dur_us,
                        flops=cost.flops,
                        hbm_bytes=cost.hbm_bytes,
                        comm_bytes=cost.comm_bytes,
                        source=source,
                    )
                )
            if self.mode == ClockMode.PACED:
                self._pending_pace_us += dur_us
                if self._pending_pace_us >= self.paced_batch_threshold_us:
                    wall_elapsed_us = (time.perf_counter() - self._wall_start_s) * 1e6
                    ahead_us = self.total_sim_us - wall_elapsed_us
                    if ahead_us > 500.0:
                        sleep_s = ahead_us / 1e6
                        self._paced_slept_us += ahead_us
                    self._pending_pace_us = 0.0

        if sleep_s > 0.0:
            time.sleep(sleep_s)
        return dur_us

    def flush_pacing(self) -> None:
        """Synchronize real wall clock to ``total_sim_us`` when in ``ClockMode.PACED``."""
        if self.mode != ClockMode.PACED:
            return
        with self._lock:
            wall_elapsed_us = (time.perf_counter() - self._wall_start_s) * 1e6
            ahead_us = self.total_sim_us - wall_elapsed_us
            self._pending_pace_us = 0.0
            if ahead_us > 200.0:
                self._paced_slept_us += ahead_us
                sleep_s = ahead_us / 1e6
            else:
                sleep_s = 0.0
        if sleep_s > 0.0:
            time.sleep(sleep_s)

    @property
    def total_sim_ms(self) -> float:
        return self.total_sim_us / 1e3

    @property
    def total_sim_s(self) -> float:
        return self.total_sim_us / 1e6

    def summary(self) -> dict[str, Any]:
        with self._lock:
            wall_s = time.perf_counter() - self._wall_start_s
            return {
                "hardware": self.estimator.hardware.name,
                "device_name": self.estimator.hardware.device_name,
                "clock_mode": self.mode.value,
                "total_ops": self.total_ops,
                "total_sim_ms": round(self.total_sim_us / 1e3, 4),
                "host_wall_ms": round(wall_s * 1e3, 4),
                "total_tflops": round(self.total_flops / 1e12, 6),
                "total_hbm_gb": round(self.total_hbm_bytes / 1e9, 6),
                "total_comm_gb": round(self.total_comm_bytes / 1e9, 6),
                "total_pcie_gb": round(self.total_pcie_bytes / 1e9, 6),
                "by_category_ms": {
                    k: round(v / 1e3, 4) for k, v in sorted(self.by_category_us.items(), key=lambda kv: -kv[1])
                },
                "by_category_count": dict(self.by_category_count),
                "by_source_count": dict(self.by_source_count),
                "top_ops_ms": {
                    k: round(v / 1e3, 4)
                    for k, v in sorted(self.by_op_us.items(), key=lambda kv: -kv[1])[:20]
                },
            }

    def export_chrome_trace(self, path: str | Path) -> Path:
        """Export recorded operator timeline in Chrome / Perfetto JSON trace format."""
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        with self._lock:
            trace_events = [
                {
                    "name": ev.op_name,
                    "cat": ev.category,
                    "ph": "X",
                    "ts": round(ev.start_us, 3),
                    "dur": round(ev.dur_us, 3),
                    "pid": 0,
                    "tid": 0,
                    "args": {
                        "flops": ev.flops,
                        "hbm_bytes": ev.hbm_bytes,
                        "comm_bytes": ev.comm_bytes,
                        "source": ev.source,
                    },
                }
                for ev in self.events
            ]
        out.write_text(json.dumps({"traceEvents": trace_events}, indent=2), encoding="utf-8")
        return out
