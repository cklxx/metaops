"""Opt-in CUDA 13 ABI and cold-cache PyTorch regressions (no GPU required)."""

from __future__ import annotations

import os
from pathlib import Path
import subprocess
import sys
import sysconfig
import textwrap

import pytest

from metaops.cuda_interposer import find_csrc_dir

pytestmark = pytest.mark.skipif(
    not sys.platform.startswith("linux"), reason="CUDA interposer requires Linux ELF LD_PRELOAD"
)


def _run(command: list[str], *, env: dict[str, str] | None = None) -> subprocess.CompletedProcess[str]:
    result = subprocess.run(command, env=env, capture_output=True, text=True, timeout=120)
    assert result.returncode == 0, f"{command}\nSTDOUT:\n{result.stdout}\nSTDERR:\n{result.stderr}"
    return result


@pytest.fixture(scope="module")
def cuda13_build(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, Path]:
    configured = os.environ.get("CUDA_13_INCLUDE")
    include = Path(configured or (Path(sysconfig.get_path("purelib")) / "nvidia/cu13/include"))
    if not (include / "cuda_runtime_api.h").is_file():
        if configured:
            pytest.fail(f"CUDA_13_INCLUDE does not contain cuda_runtime_api.h: {include}")
        pytest.skip("Install CUDA 13 headers or set CUDA_13_INCLUDE")
    output = tmp_path_factory.mktemp("cuda13")
    _run(["bash", str(find_csrc_dir() / "build_cuda13.sh"), str(output), str(include)])
    return output / "libmetaops_cuda.so", include


def _mock_env() -> dict[str, str]:
    env = os.environ.copy()
    env.update(METAOPS_CUDA_PROFILE="h200", METAOPS_CUDA_NUM_GPUS="2", METAOPS_CUDA_PACED="0")
    env.pop("CUDA_VISIBLE_DEVICES", None)
    return env


def test_cuda13_abi(cuda13_build: tuple[Path, Path], tmp_path: Path) -> None:
    library, include = cuda13_build
    executable = tmp_path / "cuda13_abi"
    _run([
        os.environ.get("CC", "cc"), "-Wall", "-Wextra", f"-I{include}", f"-I{find_csrc_dir()}",
        str(Path(__file__).with_name("cuda13_abi.c")), "-o", str(executable), "-ldl",
    ])
    result = _run([str(executable), str(library)], env=_mock_env())
    assert "CUDA13_ABI_OK" in result.stdout


def test_cuda13_pytorch_cold_cache(cuda13_build: tuple[Path, Path], tmp_path: Path) -> None:
    import torch

    if torch.version.cuda != "13.0":
        pytest.skip("Requires a CUDA 13.0 PyTorch build")
    library, _ = cuda13_build
    cache = tmp_path / "kernel-cache"
    cache.mkdir()
    env = _mock_env()
    env["LD_PRELOAD"] = str(library) + (":" + env["LD_PRELOAD"] if env.get("LD_PRELOAD") else "")
    env["PYTORCH_KERNEL_CACHE_PATH"] = str(cache)
    code = textwrap.dedent("""\
        import torch
        from metaops.cuda_interposer import get_cuda_interposer_stats as stats

        assert torch.cuda.is_available() and torch.cuda.device_count() == 2
        props = torch.cuda.get_device_properties(0)
        assert (props.major, props.minor, props.multi_processor_count) == (9, 0, 132)
        assert not torch.cuda.is_current_stream_capturing()
        control = torch.arange(64, dtype=torch.int32)
        assert torch.equal(control.cuda().cpu(), control)
        torch.backends.cudnn.enabled = False
        torch.backends.cuda.enable_cudnn_sdp(False)

        x = torch.empty(1, 4, 128, 128, device='cuda', dtype=torch.bfloat16)
        before = stats()
        y = x[0, 0] @ x[0, 1]
        assert y.is_cuda and y.shape == (128, 128)
        assert stats().cublas_gemms > before.cublas_gemms
        y = torch.nn.functional.scaled_dot_product_attention(x, x, x)
        assert y.is_cuda and y.shape == x.shape
        weights = torch.empty(4, 4, 3, 3, device='cuda', dtype=torch.bfloat16)
        y = torch.nn.functional.conv2d(x, weights)
        assert y.is_cuda and y.shape == (1, 4, 126, 126)

        # The LTX vocoder's 43-element filter used to crash in NVRTC.
        signal = torch.arange(-21, 22, device='cuda', dtype=torch.float32)
        before = stats()
        y = torch.sinc(signal)
        torch.cuda.synchronize()
        assert y.is_cuda and y.shape == (43,)
        assert stats().kernel_launches > before.kernel_launches
        print('CUDA13_TORCH_OK')
    """)
    result = _run([sys.executable, "-X", "faulthandler", "-c", code], env=env)
    assert "CUDA13_TORCH_OK" in result.stdout
