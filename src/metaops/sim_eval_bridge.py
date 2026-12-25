"""End-to-end capture and evaluation bridge between `metaops` and `sim_evaluator`.

Automates the exact Real-GPU (CUPTI) vs Zero-GPU (NVTX + `libmetaops_cuda.so`)
multi-run (`N >= 2`) capture protocol required by `cklxx/sim_evaluator`:

1. Keeps `LD_PRELOAD=libmetaops_cuda.so` strictly inside `env ...` *after*
   `nsys profile -t nvtx` so `nsys` itself is never hijacked.
2. Enforces `callwatch --allowed-dirs` isolation so `metaops` internal frames
   never leak into user-workload call stacks.
3. Emits a `sim-evaluator from-dir` compatible directory (`gt_0..N-1`,
   `sim_0..N-1`, plus `request.json`) and optionally invokes `sim_evaluator`
   to render `report.md` and dual-track Perfetto `.json.gz` traces.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .cuda_interposer import build_cuda_interposer, cuda_interposer_env

DEFAULT_SIM_EVAL_METRICS: tuple[str, ...] = (
    "callwatch_stack_distance",
    "callwatch_call_order_distance",
    "nsys_structure_distance",
    "executed_code_line_difference",
)


@dataclass(frozen=True)
class SimEvalCaptureConfig:
    """Configuration for paired Real-GPU vs Zero-GPU capture into a `sim_evaluator` bundle."""

    script_path: Path
    output_dir: Path
    allowed_dirs: tuple[Path, ...] = ()
    runs: int = 2
    script_args: tuple[str, ...] = ()
    gpu_id: str = "0"
    gpu_profile: str = "h20"
    num_gpus: int = 1
    python_bin: str = field(default_factory=lambda: sys.executable)
    nsys_bin: str = "nsys"
    lib_path: Path | None = None
    prepend_soname_shims: bool = False
    control_plane_cpu: bool = True
    paced: bool = False
    export_sqlite: bool = True
    repomix_line_count: int | None = None
    allow_metaops_frames: bool = False
    extra_env: Mapping[str, str] = field(default_factory=dict)

    def resolved_allowed_dirs(self) -> tuple[Path, ...]:
        if self.allowed_dirs:
            return tuple(Path(p).resolve() for p in self.allowed_dirs)
        return (Path(self.script_path).resolve().parent,)


def validate_allowed_dirs(
    allowed_dirs: Sequence[Path],
    *,
    allow_metaops_frames: bool = False,
) -> tuple[Path, ...]:
    """Ensure `callwatch --allowed-dirs` does not accidentally track `metaops` internals."""
    resolved = tuple(Path(p).resolve() for p in allowed_dirs)
    if not resolved:
        raise ValueError("allowed_dirs must contain at least one user-workload directory")

    if not allow_metaops_frames:
        metaops_pkg_dir = Path(__file__).resolve().parent
        for d in resolved:
            if d == metaops_pkg_dir or d in metaops_pkg_dir.parents or metaops_pkg_dir in d.parents:
                raise ValueError(
                    f"callwatch allowed_dir {d} overlaps with metaops package directory "
                    f"{metaops_pkg_dir}. Isolate the user workload in a dedicated directory "
                    "so metaops internal frames do not distort callwatch metrics."
                )
    return resolved


def _callwatch_argv(
    python_bin: str,
    cw_out_path: Path,
    allowed_dirs: Sequence[Path],
    script_path: Path,
    script_args: Sequence[str],
) -> list[str]:
    allowed_spec = os.pathsep.join(str(d) for d in allowed_dirs)
    return [
        python_bin,
        "-m",
        "callwatch",
        "-q",
        "--strict",
        "--max-user-code-stack-length",
        "-1",
        "-f",
        "json",
        "-o",
        str(cw_out_path),
        f"--allowed-dirs={allowed_spec}",
        str(script_path),
        *script_args,
    ]


def build_real_gpu_capture_cmd(
    cfg: SimEvalCaptureConfig,
    run_index: int,
    *,
    base_env: Mapping[str, str] | None = None,
) -> tuple[list[str], dict[str, str]]:
    """Build `(argv, env)` for one Real-GPU (`gt_{i}`) nsys + callwatch capture."""
    allowed = validate_allowed_dirs(
        cfg.resolved_allowed_dirs(),
        allow_metaops_frames=cfg.allow_metaops_frames,
    )
    out_dir = Path(cfg.output_dir).resolve()
    nsys_prefix = out_dir / f"gt_{run_index}"
    cw_out = out_dir / f"gt_{run_index}_cw.json"

    env = dict(os.environ if base_env is None else base_env)
    env.update(cfg.extra_env)
    env.pop("LD_PRELOAD", None)
    env["CUDA_VISIBLE_DEVICES"] = str(cfg.gpu_id)

    argv = [
        cfg.nsys_bin,
        "profile",
        "-t",
        "cuda,nvtx,cublas,cudnn",
        "--force-overwrite=true",
        "-o",
        str(nsys_prefix),
        *_callwatch_argv(
            cfg.python_bin,
            cw_out,
            allowed,
            Path(cfg.script_path).resolve(),
            cfg.script_args,
        ),
    ]
    return argv, env


def build_zero_gpu_capture_cmd(
    cfg: SimEvalCaptureConfig,
    run_index: int,
    *,
    lib_path: str | Path,
    base_env: Mapping[str, str] | None = None,
) -> tuple[list[str], dict[str, str]]:
    """Build `(argv, env)` for one Zero-GPU (`sim_{i}`) nsys NVTX + callwatch capture.

    Crucially, `LD_PRELOAD` and `METAOPS_*` are injected via `env ...` *after*
    `nsys profile -t nvtx` so `nsys` itself runs cleanly without `libmetaops_cuda.so`.
    """
    allowed = validate_allowed_dirs(
        cfg.resolved_allowed_dirs(),
        allow_metaops_frames=cfg.allow_metaops_frames,
    )
    out_dir = Path(cfg.output_dir).resolve()
    nsys_prefix = out_dir / f"sim_{run_index}"
    cw_out = out_dir / f"sim_{run_index}_cw.json"

    outer_env = dict(os.environ if base_env is None else base_env)
    outer_env.update(cfg.extra_env)
    outer_env.pop("LD_PRELOAD", None)

    inner_env = cuda_interposer_env(
        lib_path=lib_path,
        gpu_profile=cfg.gpu_profile,
        num_gpus=cfg.num_gpus,
        paced=cfg.paced,
        control_plane_cpu=cfg.control_plane_cpu,
        base_env=outer_env,
        prepend_soname_shims=cfg.prepend_soname_shims,
    )
    inner_env["METAOPS_CUDA_NVTX"] = "1"
    inner_env.pop("CUDA_VISIBLE_DEVICES", None)

    # Emit only keys added or modified relative to outer_env inside `env ...`
    env_assignments: list[str] = ["env", "-u", "CUDA_VISIBLE_DEVICES"]
    for key in sorted(inner_env):
        val = inner_env[key]
        if outer_env.get(key) != val or key in (
            "LD_PRELOAD",
            "METAOPS_CUDA_NVTX",
            "METAOPS_CUDA_PROFILE",
            "METAOPS_CUDA_NUM_GPUS",
            "METAOPS_CUDA_CONTROL_PLANE_CPU",
        ):
            env_assignments.append(f"{key}={val}")

    argv = [
        cfg.nsys_bin,
        "profile",
        "-t",
        "nvtx",
        "--force-overwrite=true",
        "-o",
        str(nsys_prefix),
        *env_assignments,
        *_callwatch_argv(
            cfg.python_bin,
            cw_out,
            allowed,
            Path(cfg.script_path).resolve(),
            cfg.script_args,
        ),
    ]
    return argv, outer_env


def _count_python_source_lines(dirs: Sequence[Path]) -> int:
    """Count total source lines of `.py` files under `dirs` as a consistent scope baseline."""
    total = 0
    seen: set[Path] = set()
    for d in dirs:
        if not d.is_dir():
            continue
        for py_file in sorted(d.rglob("*.py")):
            resolved = py_file.resolve()
            if resolved in seen:
                continue
            seen.add(resolved)
            try:
                total += len(resolved.read_text(encoding="utf-8").splitlines())
            except OSError:
                continue
    return total


def write_sim_evaluator_request(
    bundle_dir: str | Path,
    *,
    runs: int,
    nsys_ext: str = ".nsys-rep",
    metric_ids: tuple[str, ...] = DEFAULT_SIM_EVAL_METRICS,
    repomix_line_count: int = 0,
    include_code_diff: bool = True,
) -> Path:
    """Write a `sim_evaluator` `request.json` referencing `gt_0..N-1` and `sim_0..N-1`."""
    root = Path(bundle_dir).resolve()
    root.mkdir(parents=True, exist_ok=True)
    use_code_diff = include_code_diff or ("executed_code_line_difference" in metric_ids)
    weights = [1.0 / len(metric_ids) for _ in metric_ids]

    def _entry(prefix: str, idx: int) -> dict[str, Any]:
        item: dict[str, Any] = {
            "callwatch": {"relative_file_path": f"{prefix}_{idx}_cw.json"},
            "nsys": {"relative_file_path": f"{prefix}_{idx}{nsys_ext}"},
        }
        if use_code_diff:
            item["code_diff"] = {
                "code_diff": "",
                "repomix_line_count": repomix_line_count,
            }
        else:
            item["no_code_diff"] = None
        return item

    payload: dict[str, Any] = {
        "extra_data_root_dir": ".",
        "nsys_mode": "canonical_cuda",
        "nsys_thread_name": "cuda_runtime",
        "spec": {
            "metric_ids": list(metric_ids),
            "weights": weights,
        },
        "result": {
            "ground_truth": [_entry("gt", i) for i in range(runs)],
            "simulated": [_entry("sim", i) for i in range(runs)],
        },
    }
    req_path = root / "request.json"
    req_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return req_path


def capture_sim_eval_bundle(cfg: SimEvalCaptureConfig) -> Path:
    """Execute `N >= 2` Real-GPU and `N >= 2` Zero-GPU captures into `cfg.output_dir`."""
    if cfg.runs < 2:
        raise ValueError(f"sim_evaluator requires runs >= 2, got {cfg.runs}")
    if shutil.which(cfg.nsys_bin) is None:
        raise RuntimeError(f"nsys binary not found in PATH: {cfg.nsys_bin!r}")

    out_dir = Path(cfg.output_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    so_path = (
        Path(cfg.lib_path).resolve()
        if cfg.lib_path is not None
        else build_cuda_interposer(build_soname_shims=cfg.prepend_soname_shims).resolve()
    )

    for idx in range(cfg.runs):
        cmd, env = build_real_gpu_capture_cmd(cfg, idx)
        subprocess.run(cmd, env=env, check=True)
        if cfg.export_sqlite:
            _export_nsys_sqlite(cfg.nsys_bin, out_dir / f"gt_{idx}.nsys-rep")

    for idx in range(cfg.runs):
        cmd, env = build_zero_gpu_capture_cmd(cfg, idx, lib_path=so_path)
        subprocess.run(cmd, env=env, check=True)
        if cfg.export_sqlite:
            _export_nsys_sqlite(cfg.nsys_bin, out_dir / f"sim_{idx}.nsys-rep")

    nsys_ext = ".sqlite" if cfg.export_sqlite else ".nsys-rep"
    line_count = (
        cfg.repomix_line_count
        if cfg.repomix_line_count is not None
        else _count_python_source_lines(cfg.resolved_allowed_dirs())
    )
    write_sim_evaluator_request(
        out_dir,
        runs=cfg.runs,
        nsys_ext=nsys_ext,
        repomix_line_count=line_count,
    )
    return out_dir


def _export_nsys_sqlite(nsys_bin: str, rep_path: Path) -> Path:
    sqlite_path = rep_path.with_suffix(".sqlite")
    subprocess.run(
        [
            nsys_bin,
            "export",
            "--type=sqlite",
            "--force-overwrite=true",
            "-o",
            str(sqlite_path),
            str(rep_path),
        ],
        check=True,
    )
    return sqlite_path


def evaluate_bundle_with_sim_evaluator(
    bundle_dir: str | Path,
    *,
    title: str = "Zero-GPU vs Real GPU",
    export_perfetto: bool = True,
    zoom_start: int | None = None,
    zoom_count: int | None = None,
) -> dict[str, Any]:
    """Run `sim_evaluator` directly on a captured bundle and optionally export Perfetto traces."""
    try:
        from sim_evaluator import (
            export_perfetto_comparison,
            format_report_markdown,
        )
        from sim_evaluator.cli import run_from_dir
    except ImportError as exc:
        raise RuntimeError(
            "`sim_evaluator` is not installed in this Python environment. "
            "Install `cklxx/sim_evaluator` or run `sim-evaluator from-dir <bundle_dir>`."
        ) from exc

    root = Path(bundle_dir).resolve()
    outcome = run_from_dir(root, save_request_path=root / "request.json")
    md_text = format_report_markdown(outcome, title=title)
    (root / "report.md").write_text(md_text, encoding="utf-8")
    (root / "report.json").write_text(
        json.dumps(outcome.to_dict(), indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    summary: dict[str, Any] = {
        "bundle_dir": str(root),
        "is_ok": outcome.is_ok,
        "report_md": str(root / "report.md"),
        "report_json": str(root / "report.json"),
        "outcome": outcome.to_dict(),
    }

    if export_perfetto and outcome.is_ok:
        gt_trace = _find_first_trace(root, "gt_0")
        sim_trace = _find_first_trace(root, "sim_0")
        if gt_trace is not None and sim_trace is not None:
            full_info = export_perfetto_comparison(
                gt_trace,
                sim_trace,
                root / "perfetto_full.json.gz",
            )
            summary["perfetto_full"] = full_info.to_dict()
            if zoom_start is not None and zoom_count is not None:
                zoom_info = export_perfetto_comparison(
                    gt_trace,
                    sim_trace,
                    root / "perfetto_zoom.json.gz",
                    zoom_start_idx=zoom_start,
                    zoom_count=zoom_count,
                )
                summary["perfetto_zoom"] = zoom_info.to_dict()
    return summary


def _find_first_trace(root: Path, stem: str) -> Path | None:
    for ext in (".sqlite", ".nsys-rep", ".jsonl.gz", ".jsonl"):
        cand = root / f"{stem}{ext}"
        if cand.is_file():
            return cand
    return None


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m metaops.sim_eval_bridge",
        description="Capture Real-GPU vs Zero-GPU traces and evaluate with sim_evaluator.",
    )
    parser.add_argument("script", help="Path to user workload Python script.")
    parser.add_argument("-o", "--output-dir", required=True, help="Output bundle directory.")
    parser.add_argument(
        "--allowed-dir",
        action="append",
        default=[],
        help="callwatch --allowed-dirs entry (defaults to script parent directory).",
    )
    parser.add_argument("--runs", type=int, default=2, help="Runs per group (N >= 2).")
    parser.add_argument("--gpu-id", default="0", help="CUDA_VISIBLE_DEVICES for Real-GPU runs.")
    parser.add_argument("--gpu-profile", default="h20", help="Simulated GPU hardware profile.")
    parser.add_argument("--num-gpus", type=int, default=1, help="Simulated GPU count.")
    parser.add_argument("--title", default="Zero-GPU vs Real GPU", help="Markdown report title.")
    parser.add_argument("--capture-only", action="store_true", help="Skip invoking sim_evaluator.")
    parser.add_argument(
        "--no-export-sqlite",
        action="store_true",
        help="Skip `nsys export --type=sqlite` (keep .nsys-rep only).",
    )
    parser.add_argument("--zoom-start", type=int, default=None, help="Perfetto zoom start index.")
    parser.add_argument("--zoom-count", type=int, default=None, help="Perfetto zoom event count.")

    raw_argv = list(sys.argv[1:] if argv is None else argv)
    if "--" in raw_argv:
        sep = raw_argv.index("--")
        bridge_argv = raw_argv[:sep]
        fwd_args = raw_argv[sep + 1 :]
    else:
        bridge_argv = raw_argv
        fwd_args = []

    args = parser.parse_args(bridge_argv)

    cfg = SimEvalCaptureConfig(
        script_path=Path(args.script),
        output_dir=Path(args.output_dir),
        allowed_dirs=tuple(Path(p) for p in args.allowed_dir),
        runs=args.runs,
        script_args=tuple(fwd_args),
        gpu_id=args.gpu_id,
        gpu_profile=args.gpu_profile,
        num_gpus=args.num_gpus,
        export_sqlite=not args.no_export_sqlite,
    )
    bundle = capture_sim_eval_bundle(cfg)
    if args.capture_only:
        print(json.dumps({"bundle_dir": str(bundle), "request_json": str(bundle / "request.json")}))
        return 0

    result = evaluate_bundle_with_sim_evaluator(
        bundle,
        title=args.title,
        zoom_start=args.zoom_start,
        zoom_count=args.zoom_count,
    )
    print(Path(result["report_md"]).read_text(encoding="utf-8"))
    return 0 if result["is_ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
