"""Unit tests for `metaops.sim_eval_bridge` command construction and safety guards."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from metaops.sim_eval_bridge import (
    SimEvalCaptureConfig,
    build_real_gpu_capture_cmd,
    build_zero_gpu_capture_cmd,
    validate_allowed_dirs,
    write_sim_evaluator_request,
)


def test_validate_allowed_dirs_rejects_metaops_overlap() -> None:
    metaops_src_dir = Path(__file__).resolve().parent.parent / "src" / "metaops"
    with pytest.raises(ValueError, match="overlaps with metaops package directory"):
        validate_allowed_dirs([metaops_src_dir])
    with pytest.raises(ValueError, match="overlaps with metaops package directory"):
        validate_allowed_dirs([metaops_src_dir.parent.parent])


def test_build_real_and_zero_gpu_commands_isolate_ld_preload(tmp_path: Path) -> None:
    app_dir = tmp_path / "app"
    lib_dir = tmp_path / "user_lib"
    app_dir.mkdir()
    lib_dir.mkdir()
    script = app_dir / "train.py"
    script.write_text("print('ok')\n", encoding="utf-8")
    fake_so = tmp_path / "libmetaops_cuda.so"
    fake_so.write_bytes(b"")
    out_dir = tmp_path / "bundle"

    cfg = SimEvalCaptureConfig(
        script_path=script,
        output_dir=out_dir,
        allowed_dirs=(app_dir, lib_dir),
        runs=2,
        gpu_id="3",
        gpu_profile="h20",
        num_gpus=1,
        script_args=("--steps", "4"),
    )

    real_argv, real_env = build_real_gpu_capture_cmd(
        cfg,
        0,
        base_env={"PATH": "/usr/bin", "LD_PRELOAD": "/stale/lib.so"},
    )
    assert real_argv[:4] == ["nsys", "profile", "-t", "cuda,nvtx,cublas,cudnn"]
    assert "LD_PRELOAD" not in real_env
    assert real_env["CUDA_VISIBLE_DEVICES"] == "3"
    assert "--strict" in real_argv
    assert f"--allowed-dirs={app_dir.resolve()}:{lib_dir.resolve()}" in real_argv
    assert real_argv[-2:] == ["--steps", "4"]

    sim_argv, sim_outer_env = build_zero_gpu_capture_cmd(
        cfg,
        0,
        lib_path=fake_so,
        base_env={"PATH": "/usr/bin", "CUDA_VISIBLE_DEVICES": "3"},
    )
    # Outer nsys process MUST NEVER receive LD_PRELOAD
    assert "LD_PRELOAD" not in sim_outer_env
    assert sim_argv[:4] == ["nsys", "profile", "-t", "nvtx"]
    env_idx = sim_argv.index("env")
    cw_idx = sim_argv.index("-m")
    assert env_idx < cw_idx
    env_tokens = sim_argv[env_idx + 1 : cw_idx]
    assert any(tok == f"LD_PRELOAD={fake_so.resolve()}" for tok in env_tokens)
    assert "METAOPS_CUDA_NVTX=1" in env_tokens
    assert "METAOPS_CUDA_CONTROL_PLANE_CPU=1" in env_tokens
    assert "-u" in env_tokens and "CUDA_VISIBLE_DEVICES" in env_tokens


def test_write_sim_evaluator_request_schema(tmp_path: Path) -> None:
    req = write_sim_evaluator_request(tmp_path, runs=2, repomix_line_count=128)
    data = json.loads(req.read_text(encoding="utf-8"))
    assert data["nsys_mode"] == "canonical_cuda"
    assert data["nsys_thread_name"] == "cuda_runtime"
    assert len(data["result"]["ground_truth"]) == 2
    assert len(data["result"]["simulated"]) == 2
    assert data["result"]["ground_truth"][0]["code_diff"] == {
        "code_diff": "",
        "repomix_line_count": 128,
    }
    assert sum(data["spec"]["weights"]) == pytest.approx(1.0)

    req_no_cd = write_sim_evaluator_request(
        tmp_path / "no_cd",
        runs=2,
        metric_ids=("callwatch_stack_distance", "nsys_structure_distance"),
        include_code_diff=False,
    )
    assert req_no_cd.is_file()
    data2 = json.loads(req_no_cd.read_text(encoding="utf-8"))
    assert "no_code_diff" in data2["result"]["ground_truth"][0]
    assert data2["result"]["ground_truth"][0]["no_code_diff"] is None
