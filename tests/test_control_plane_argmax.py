"""Greedy index materialization, including CPU-only CI without a CUDA driver."""

import pytest
import torch

from metaops import control_plane


@pytest.fixture(autouse=True)
def clean_control_plane(monkeypatch):
    control_plane.uninstall_control_plane_fallback()
    yield
    control_plane.uninstall_control_plane_fallback()


@pytest.fixture
def virtual_cuda(monkeypatch):
    # Only virtualize the CUDA predicate and the host view. The real data stays
    # on CPU so we can inspect an output before and after a timing-only launch.
    monkeypatch.setattr(torch.Tensor, "is_cuda", property(lambda self: True))
    monkeypatch.setattr(control_plane, "_direct_cpu_view", lambda t: t)


@pytest.mark.parametrize("mode", ["python_wrap", "dispatch"])
def test_row_argmax_preserves_native_shape_and_out(mode, virtual_cuda):
    x = torch.tensor([[1.0, 3.0], [4.0, 2.0]])
    out = torch.full((2, 1), 999999, dtype=torch.int64)
    control_plane.install_control_plane_fallback(mode=mode)
    assert torch.argmax(x, -1).tolist() == [0, 0]
    assert x.argmax(dim=1, keepdim=True).tolist() == [[0], [0]]
    assert torch.argmax(input=x, dim=1, keepdim=True, out=out) is out
    assert out.tolist() == [[0], [0]]
    assert torch.argmax(x, 0).tolist() == [1, 0]
    assert x.argmax().item() == 2
    with pytest.raises(IndexError):
        torch.argmax(x, 2)


def test_greedy_argmax_overwrites_recycled_indices(monkeypatch, virtual_cuda):
    # Float32 1.0 in the low bytes of an int64 is outside the vocabulary.
    # A stale in-range ID is also wrong and would escape a bounds check.
    logits = torch.empty(2, 151936)
    recycled = torch.tensor([1065353216, 4242])
    calls = []

    def timing_only(x, dim, *, out=None):
        calls.append(dim)
        return recycled if out is None else out

    monkeypatch.setattr(torch, "argmax", timing_only)
    control_plane.install_control_plane_fallback()
    assert torch.argmax(logits, -1) is recycled
    assert recycled.tolist() == [0, 0]
    recycled.fill_(999999)
    assert torch.argmax(logits, 1, out=recycled) is recycled
    assert recycled.tolist() == [0, 0]
    assert calls == [-1, 1]


def test_argmax_respects_result_budget_and_host_ownership(monkeypatch, virtual_cuda):
    control_plane.install_control_plane_fallback(max_bytes=8)
    x = torch.tensor([[1.0, 3.0], [4.0, 2.0]])
    assert x.argmax(-1).tolist() == [1, 0]  # two int64 outputs exceed the budget
    monkeypatch.setattr(control_plane, "_direct_cpu_view", lambda t: None)
    assert x[:1].argmax(-1).item() == 1


def test_cpu_argmax_is_unchanged(monkeypatch):
    monkeypatch.setattr(control_plane, "_direct_cpu_view", lambda _: pytest.fail("CPU host view"))
    control_plane.install_control_plane_fallback()
    x = torch.tensor([[1.0, 3.0], [4.0, 2.0]])
    assert torch.argmax(x, -1).tolist() == [1, 0]
    assert x.argmax(dim=1).tolist() == [1, 0]
