"""Regression tests for v2.0.0rc2 wheel privacy, numerical edge cases, and CLI version text."""

from __future__ import annotations

import getpass
from pathlib import Path
import sys
import zipfile

import pytest
import torch

import luminamoon
from luminamoon.cli import _build_arg_parser
from luminamoon.nn import pos_ra_gate, ra_glu, ra_softmax, ra_swiglu, ra_tanh


def test_ra_activations_handle_infinity_without_nan_in_torch_and_simd() -> None:
    x = torch.tensor(
        [float("inf"), float("-inf"), 0.0, 2.0, -2.0, 1e10, -1e10, float("nan"), float("inf"), float("-inf")],
        dtype=torch.float32,
        requires_grad=True,
    )
    up = torch.ones_like(x, requires_grad=True)

    y_tanh = ra_tanh(x, b=1.5)
    assert torch.isclose(y_tanh[0], torch.tensor(1.5))
    assert torch.isclose(y_tanh[1], torch.tensor(-1.5))
    assert torch.isnan(y_tanh[7])
    assert torch.isclose(y_tanh[8], torch.tensor(1.5))
    assert torch.isclose(y_tanh[9], torch.tensor(-1.5))

    y_gate = pos_ra_gate(x, b=1.5)
    assert torch.isclose(y_gate[0], torch.tensor(1.0))
    assert torch.isclose(y_gate[1], torch.tensor(0.0))
    assert torch.isnan(y_gate[7])

    y_swiglu = ra_swiglu(x, up, b=1.5)
    assert torch.isinf(y_swiglu[0]) and y_swiglu[0] > 0
    assert y_swiglu[1].item() == 0.0
    assert torch.isnan(y_swiglu[7])

    y_glu = ra_glu(x, up, b=1.5)
    assert torch.isclose(y_glu[0], torch.tensor(1.5))
    assert torch.isclose(y_glu[1], torch.tensor(-1.5))

    # Backward on finite + +/-inf positions (excluding NaN) stays free of NaN.
    x_inf = torch.tensor([float("inf"), float("-inf"), 1.0, -1.0] * 3, dtype=torch.float32, requires_grad=True)
    ra_tanh(x_inf, b=1.5).sum().backward()
    assert x_inf.grad is not None and torch.isfinite(x_inf.grad).all()
    assert x_inf.grad[0].item() == 0.0 and x_inf.grad[1].item() == 0.0


def test_ra_softmax_ignores_nan_lanes_on_cpu() -> None:
    scores = torch.arange(17, dtype=torch.float32) * 0.25
    scores[3] = float("nan")
    scores[15] = float("nan")
    probs = ra_softmax(scores, dim=-1, scale=0.0625)
    assert torch.isfinite(probs).all()
    assert probs[3].item() == 0.0 and probs[15].item() == 0.0
    assert abs(float(probs.sum().item()) - 1.0) < 1e-4


def test_build_wheel_privacy_scrubber_only_touches_dist_info(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    tools_dir = Path(__file__).resolve().parents[1] / "tools"
    if str(tools_dir) not in sys.path:
        sys.path.insert(0, str(tools_dir))
    import build_wheel

    monkeypatch.delenv("CI", raising=False)
    monkeypatch.delenv("GITHUB_ACTIONS", raising=False)
    monkeypatch.setattr(getpass, "getuser", lambda: "alice_dev")

    user = "alice_dev"
    fake_root = tmp_path / "luminamoon"
    fake_root.mkdir()
    whl_path = tmp_path / "luminamoon-2.0.0rc2-cp310-abi3-win_amd64.whl"

    py_source = f'USERNAME_LITERAL = "{user}"\nREPO = "{fake_root.as_posix()}"\n'.encode("utf-8")
    meta_bytes = f"Name: luminamoon\nHome-page: {fake_root.as_posix()}\nPath: /Users/{user}/proj\n".encode("utf-8")

    with zipfile.ZipFile(whl_path, "w") as zf:
        zf.writestr("luminamoon/sample.py", py_source)
        zf.writestr("luminamoon-2.0.0rc2.dist-info/METADATA", meta_bytes)
        zf.writestr("luminamoon-2.0.0rc2.dist-info/sboms/audit.cdx.json", b'{"bom": 1}')
        zf.writestr("luminamoon-2.0.0rc2.dist-info/RECORD", b"")

    build_wheel._sanitize_wheel_privacy(whl_path, fake_root)

    with zipfile.ZipFile(whl_path, "r") as zf:
        names = set(zf.namelist())
        assert "luminamoon-2.0.0rc2.dist-info/sboms/audit.cdx.json" not in names
        assert zf.read("luminamoon/sample.py") == py_source
        scrubbed_meta = zf.read("luminamoon-2.0.0rc2.dist-info/METADATA").decode("utf-8")
        assert fake_root.as_posix() not in scrubbed_meta
        assert f"/Users/{user}" not in scrubbed_meta
        assert "/Users/runner/proj" in scrubbed_meta
        assert "/workspace/luminamoon" in scrubbed_meta


def test_cli_arg_parser_version_is_dynamic() -> None:
    desc = _build_arg_parser().description or ""
    assert luminamoon.get_version() in desc
