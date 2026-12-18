"""Core nested PyTorch dispatch modes and active SimulationClock integration."""

from __future__ import annotations

import contextlib
import threading
from collections import Counter
from dataclasses import dataclass, field
from typing import Any, Iterator

import torch
from torch._subclasses.fake_tensor import FakeTensor, FakeTensorMode
from torch.overrides import TorchFunctionMode
from torch.utils._python_dispatch import TorchDispatchMode

from ..config import ClockMode, get_config, is_meta_paused, pause_meta_modes as _pause_meta_modes
from ..cost_model.aten_flops import compute_aten_op_cost
from ..cost_model.calibration import CalibrationProfile, load_builtin_calibration
from ..cost_model.clock import SimulationClock
from ..cost_model.hardware import HardwareProfile, get_hardware_profile
from ..cost_model.roofline import OpCost, RooflineEstimator

_CLOCK_TLS = threading.local()


def _clock_stack() -> list[SimulationClock]:
    stk = getattr(_CLOCK_TLS, "stack", None)
    if stk is None:
        stk = []
        _CLOCK_TLS.stack = stk
    return stk


def get_active_clock() -> SimulationClock | None:
    """Return the innermost active ``SimulationClock`` on this thread, or ``None``."""
    stk = _clock_stack()
    return stk[-1] if stk else None


def is_aten_cost_suppressed() -> bool:
    return int(getattr(_CLOCK_TLS, "suppress_depth", 0)) > 0


@contextlib.contextmanager
def suppress_aten_cost() -> Iterator[None]:
    """Prevent inner helper ATen ops inside a custom Meta kernel from double-counting."""
    d = int(getattr(_CLOCK_TLS, "suppress_depth", 0))
    _CLOCK_TLS.suppress_depth = d + 1
    try:
        yield
    finally:
        _CLOCK_TLS.suppress_depth = d


def _capture_stack() -> list[list[OpCost]]:
    stk = getattr(_CLOCK_TLS, "graph_capture", None)
    if stk is None:
        stk = []
        _CLOCK_TLS.graph_capture = stk
    return stk


@contextlib.contextmanager
def capture_graph_costs(sink: list[OpCost]) -> Iterator[None]:
    """Capture ``OpCost`` objects emitted during a virtual ``torch.cuda.CUDAGraph`` capture."""
    stk = _capture_stack()
    stk.append(sink)
    try:
        yield
    finally:
        stk.pop()


def record_op_cost(cost: OpCost) -> float:
    """Record a simulated operator cost on the active clock (and active CUDAGraph capture)."""
    cap = _capture_stack()
    if cap:
        cap[-1].append(cost)
    clk = get_active_clock()
    if clk is None:
        return 0.0
    return clk.record(cost)


def _norm_dev(dev: Any, *, allow_int: bool = False) -> Any:
    if isinstance(dev, torch.device) and dev.type == "cuda":
        return torch.device("cpu")
    if isinstance(dev, str) and dev.startswith("cuda"):
        return torch.device("cpu")
    if allow_int and isinstance(dev, int) and not isinstance(dev, bool):
        return torch.device("cpu")
    return dev


@dataclass
class MetaOpStats:
    """Telemetry recorded during a ``meta_compute_context``."""

    cuda_redirects: int = 0
    pin_memory_stripped: int = 0
    scalar_resolutions: int = 0
    equal_resolutions: int = 0
    assert_resolutions: int = 0
    dispatched_ops: Counter[str] = field(default_factory=Counter)
    clock: SimulationClock | None = None

    def summary(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "cuda_redirects": self.cuda_redirects,
            "pin_memory_stripped": self.pin_memory_stripped,
            "scalar_resolutions": self.scalar_resolutions,
            "equal_resolutions": self.equal_resolutions,
            "assert_resolutions": self.assert_resolutions,
            "unique_dispatched_ops": len(self.dispatched_ops),
            "total_dispatched_ops": sum(self.dispatched_ops.values()),
        }
        if self.clock is not None:
            out["simulation"] = self.clock.summary()
        return out


class CudaToCpuFunctionMode(TorchFunctionMode):
    """Redirect CUDA device placements, casts, and pinned-memory requests to CPU."""

    def __init__(self, *, stats: MetaOpStats | None = None) -> None:
        super().__init__()
        self._stats = stats

    def _note_redirect(self) -> None:
        if self._stats is not None:
            self._stats.cuda_redirects += 1

    def __torch_function__(self, func, types_, args=(), kwargs=None):
        if is_meta_paused():
            return func(*args, **(kwargs or {}))
        kwargs = {} if kwargs is None else dict(kwargs)

        if func is torch.device:
            if args and (
                (isinstance(args[0], str) and args[0].startswith("cuda"))
                or (isinstance(args[0], torch.device) and args[0].type == "cuda")
            ):
                self._note_redirect()
                return torch.device("cpu")
            return func(*args, **kwargs)

        if func is torch.tensor and args and isinstance(args[0], (list, tuple)):
            seq = args[0]
            if any(isinstance(x, FakeTensor) for x in seq):
                target_dtype = kwargs.get("dtype")
                if target_dtype is None:
                    dtypes = [
                        x.dtype
                        if isinstance(x, torch.Tensor)
                        else (torch.float32 if isinstance(x, float) else torch.int64)
                        for x in seq
                    ]
                    target_dtype = dtypes[0]
                    for dt in dtypes[1:]:
                        target_dtype = torch.promote_types(target_dtype, dt)
                items = [
                    (
                        x.to(dtype=target_dtype, device="cpu")
                        if isinstance(x, torch.Tensor)
                        else torch.tensor(x, dtype=target_dtype, device="cpu")
                    ).reshape(())
                    for x in seq
                ]
                return torch.stack(items)

        if func is torch.Tensor.cuda:
            self._note_redirect()
            t = args[0]
            return torch.Tensor.to(t, "cpu", non_blocking=bool(kwargs.get("non_blocking", False)))

        if func is torch.Tensor.pin_memory:
            if self._stats is not None:
                self._stats.pin_memory_stripped += 1
            return args[0]

        if kwargs.get("pin_memory") is True:
            kwargs["pin_memory"] = False
            if self._stats is not None:
                self._stats.pin_memory_stripped += 1

        if "device" in kwargs:
            orig_dev = kwargs["device"]
            norm_dev = _norm_dev(orig_dev, allow_int=True)
            if norm_dev != orig_dev:
                self._note_redirect()
            kwargs["device"] = norm_dev

        if func is torch.Tensor.to:
            new_args = tuple(
                _norm_dev(
                    a,
                    allow_int=(
                        i == 0
                        and len(args) > 1
                        and args[0] is not None
                        and not isinstance(a, torch.dtype)
                    )
                    or isinstance(a, int),
                )
                if i > 0
                else a
                for i, a in enumerate(args)
            )
            if new_args != args:
                self._note_redirect()
            return func(*new_args, **kwargs)

        if any(
            (isinstance(a, torch.device) and a.type == "cuda")
            or (isinstance(a, str) and a.startswith("cuda"))
            for a in args
        ):
            self._note_redirect()
            new_args = tuple(_norm_dev(a) for a in args)
            return func(*new_args, **kwargs)

        return func(*args, **kwargs)


class FakeScalarDispatchMode(TorchDispatchMode):
    """Resolve data-dependent scalar ATen ops and feed native ATen costs into SimulationClock."""

    def __init__(
        self,
        *,
        scalar_bool: bool = True,
        scalar_int: int = 1,
        scalar_float: float = 1.0,
        stats: MetaOpStats | None = None,
        record_op_counts: bool = False,
        track_aten_costs: bool = True,
    ) -> None:
        super().__init__()
        self._scalar_bool = bool(scalar_bool)
        self._scalar_int = int(scalar_int)
        self._scalar_float = float(scalar_float)
        self._stats = stats
        self._record_op_counts = bool(record_op_counts)
        self._track_aten_costs = bool(track_aten_costs)

    def __torch_dispatch__(self, func, types_, args=(), kwargs=None):
        kwargs = {} if kwargs is None else kwargs
        if is_meta_paused():
            return func(*args, **kwargs)

        if self._stats is not None and self._record_op_counts:
            self._stats.dispatched_ops[str(func)] += 1

        if func is torch.ops.aten._local_scalar_dense.default and args and isinstance(args[0], torch.Tensor):
            t = args[0]
            if not isinstance(t, FakeTensor) and t.device.type == "cpu":
                with _pause_meta_modes():
                    return func(*args, **kwargs)
            if isinstance(t, FakeTensor):
                if self._stats is not None:
                    self._stats.scalar_resolutions += 1
                if t.dtype == torch.bool:
                    return self._scalar_bool
                if not t.dtype.is_floating_point:
                    return self._scalar_int
                return self._scalar_float

        if func is torch.ops.aten.equal.default and any(isinstance(a, FakeTensor) for a in args[:2]):
            if self._stats is not None:
                self._stats.equal_resolutions += 1
            return True

        if func is torch.ops.aten._assert_async.msg and args and isinstance(args[0], FakeTensor):
            if self._stats is not None:
                self._stats.assert_resolutions += 1
            return None

        assert_scalar = getattr(torch.ops.aten, "_assert_scalar", None)
        if assert_scalar is not None and func is assert_scalar.default and args and isinstance(args[0], FakeTensor):
            if self._stats is not None:
                self._stats.assert_resolutions += 1
            return None

        out = func(*args, **kwargs)

        if self._track_aten_costs and not is_aten_cost_suppressed():
            clk = get_active_clock()
            if clk is not None and clk.mode != ClockMode.OFF:
                cost = compute_aten_op_cost(func, args, kwargs, out)
                if cost is not None:
                    record_op_cost(cost)
        return out


def build_simulation_clock(
    *,
    gpu_profile: str | HardwareProfile | None = None,
    calibration: CalibrationProfile | str | None = None,
    clock_mode: ClockMode | str | None = None,
    record_events: bool | None = None,
    paced_batch_threshold_us: float | None = None,
) -> SimulationClock:
    """Create a ``SimulationClock`` from explicit arguments or active ``MetaOpsConfig``."""
    cfg = get_config()
    hw = get_hardware_profile(cfg.gpu_profile if gpu_profile is None else gpu_profile)
    cal: CalibrationProfile | None = None
    if isinstance(calibration, CalibrationProfile):
        cal = calibration
    elif isinstance(calibration, str):
        cal = CalibrationProfile.load(calibration)
    elif cfg.calibration_path is not None:
        cal = CalibrationProfile.load(cfg.calibration_path)
    else:
        cal = load_builtin_calibration(hw.name)

    mode = cfg.clock_mode if clock_mode is None else (
        ClockMode(clock_mode.lower()) if isinstance(clock_mode, str) else clock_mode
    )
    est = RooflineEstimator(hw, cal)
    return SimulationClock(
        est,
        mode=mode,
        paced_batch_threshold_us=(
            cfg.paced_batch_threshold_us if paced_batch_threshold_us is None else paced_batch_threshold_us
        ),
        record_events=cfg.record_events if record_events is None else record_events,
        max_events=cfg.max_events,
    )


@contextlib.contextmanager
def meta_compute_context(
    *,
    scalar_bool: bool | None = None,
    scalar_int: int | None = None,
    scalar_float: float | None = None,
    record_stats: bool = False,
    record_op_counts: bool = False,
    clock: SimulationClock | None = None,
    gpu_profile: str | HardwareProfile | None = None,
    clock_mode: ClockMode | str | None = None,
    record_events: bool | None = None,
    track_aten_costs: bool | None = None,
) -> Iterator[MetaOpStats | None]:
    """Execute unmodified PyTorch/SGLang/vLLM/Miles code under nested MetaOps dispatch & clock."""
    cfg = get_config()
    sb = cfg.scalar_bool if scalar_bool is None else bool(scalar_bool)
    si = cfg.scalar_int if scalar_int is None else int(scalar_int)
    sf = cfg.scalar_float if scalar_float is None else float(scalar_float)
    eff_track = cfg.enable_aten_cost_tracking if track_aten_costs is None else bool(track_aten_costs)

    active_clock = clock
    if active_clock is None and (
        gpu_profile is not None
        or clock_mode is not None
        or record_events is not None
        or cfg.clock_mode != ClockMode.OFF
    ):
        active_clock = build_simulation_clock(
            gpu_profile=gpu_profile,
            clock_mode=clock_mode,
            record_events=record_events,
        )

    want_stats = record_stats or record_op_counts or (active_clock is not None and record_events)
    stats = MetaOpStats(clock=active_clock) if want_stats else None

    stk = _clock_stack()
    if active_clock is not None:
        stk.append(active_clock)
    try:
        with (
            FakeTensorMode(allow_non_fake_inputs=True),
            CudaToCpuFunctionMode(stats=stats),
            FakeScalarDispatchMode(
                scalar_bool=sb,
                scalar_int=si,
                scalar_float=sf,
                stats=stats,
                record_op_counts=record_op_counts,
                track_aten_costs=eff_track,
            ),
        ):
            yield stats
    finally:
        if active_clock is not None:
            active_clock.flush_pacing()
            stk.pop()
