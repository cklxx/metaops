"""Auto-loaded sitecustomize hook when `metaops cuda-run` enables control-plane CPU fallback."""

from __future__ import annotations

import os


def _maybe_enable() -> None:
    if os.environ.get("METAOPS_CUDA_CONTROL_PLANE_CPU", "0") != "1":
        return
    try:
        from metaops.cuda_interposer import is_cuda_interposer_active

        if not is_cuda_interposer_active():
            return
        from metaops.control_plane import install_control_plane_fallback

        install_control_plane_fallback()
    except Exception:
        pass


_maybe_enable()
