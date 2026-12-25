"""Cross-platform tests for targeted Python control-plane wrappers and nvidia-smi shim."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import torch
from torch.utils._python_dispatch import _get_current_dispatch_mode

from metaops.control_plane import (
    ControlPlaneWrapperHandle,
    install_control_plane_fallback,
    uninstall_control_plane_fallback,
)
from metaops.cuda_interposer import ensure_nvidia_smi_shim


def test_python_wrap_control_plane_avoids_global_torch_dispatch_mode() -> None:
    uninstall_control_plane_fallback()
    try:
        handle = install_control_plane_fallback(mode="python_wrap")
        assert isinstance(handle, ControlPlaneWrapperHandle)
        # Crucial invariant: NO global TorchDispatchMode is pushed onto PyTorch's dispatcher,
        # so custom ops (e.g. torch.ops.flashinfer.*) and callwatch c_native stay untouched.
        assert _get_current_dispatch_mode() is None

        # CPU tensor ops, hashing, dict keys, equality against None/str all remain intact
        x = torch.arange(0, 8, dtype=torch.int64)
        assert x.tolist() == [0, 1, 2, 3, 4, 5, 6, 7]
        assert int(x.sum().item()) == 28
        assert torch.cumsum(x, dim=0).tolist() == [0, 1, 3, 6, 10, 15, 21, 28]
        assert (x % 3).tolist() == [0, 1, 2, 0, 1, 2, 0, 1]
        assert (x == 3).nonzero().flatten().tolist() == [3]
        assert x is not None
        assert (x == None) is False  # noqa: E711
        d = {x: "ok"}
        assert d[x] == "ok"
        # Ensure `with torch.device("meta"):` still intercepts factory ops via original C constructors
        with torch.device("meta"):
            w = torch.ones(4)
            assert w.device.type == "meta"
            idx = torch.arange(4, dtype=torch.int64)
            assert idx.device.type == "meta"

        # Ensure FakeTensorMode (used by torch.compile / AOTAutograd) bypasses wrappers cleanly
        from torch._subclasses.fake_tensor import FakeTensorMode

        with FakeTensorMode():
            fx = torch.arange(0, 8, dtype=torch.int64)
            fy = (fx > 2).sum()
            assert fy.shape == ()
    finally:
        uninstall_control_plane_fallback()


def test_virtual_nvidia_smi_shim_queries(tmp_path: Path) -> None:
    bin_dir = ensure_nvidia_smi_shim(tmp_path)
    smi = bin_dir / "nvidia-smi"
    assert smi.is_file()

    env = dict(os.environ)
    env["METAOPS_CUDA_PROFILE"] = "h100"
    env["METAOPS_CUDA_NUM_GPUS"] = "3"
    res = subprocess.run(
        [sys.executable, str(smi), "--query-gpu=memory.total", "--format=csv,noheader,nounits"],
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    assert res.stdout.strip().splitlines() == ["81920", "81920", "81920"]

    res_l = subprocess.run(
        [sys.executable, str(smi), "-L"],
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    lines = res_l.stdout.strip().splitlines()
    assert len(lines) == 3
    assert "NVIDIA H100 80GB HBM3" in lines[0]
