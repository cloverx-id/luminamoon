"""Tests for periodic second-moment reset (`v_reset_interval`) and `DynamicRaTanh`."""

from __future__ import annotations

import math
from pathlib import Path
import sys

import numpy as np
import pytest
import torch

ROOT_PYTHON = Path(__file__).resolve().parents[1] / "python"
if str(ROOT_PYTHON) not in sys.path:
    sys.path.insert(0, str(ROOT_PYTHON))

import luminamoon as lm
from luminamoon.experimental.optimizer import LuminaVL1Experimental
from luminamoon.nn import DynamicRaTanh, ra_tanh


class TestPeriodicSecondMomentReset:
    """Verify opt-in `v_reset_interval` in `LuminaVL1Experimental`."""

    @pytest.mark.parametrize("bad_val", [0, -1, -10, True, False, 1.5, "10"])
    def test_invalid_v_reset_interval_raises(self, bad_val: object) -> None:
        p = torch.nn.Parameter(torch.randn(16))
        with pytest.raises(ValueError, match="v_reset_interval"):
            LuminaVL1Experimental([p], state_mode="fp8_packed16", v_reset_interval=bad_val, warn=False)  # type: ignore[arg-type]

    def test_default_none_matches_omitted_trajectory(self) -> None:
        torch.manual_seed(11)
        w0 = torch.randn(64)
        p_a = torch.nn.Parameter(w0.clone())
        p_b = torch.nn.Parameter(w0.clone())
        opt_a = LuminaVL1Experimental([p_a], lr=1e-2, state_mode="fp8_packed16", stochastic_rounding=False, warn=False)
        opt_b = LuminaVL1Experimental(
            [p_b], lr=1e-2, state_mode="fp8_packed16", stochastic_rounding=False, v_reset_interval=None, warn=False
        )
        for step in range(6):
            g = torch.randn(64) * (0.2 + 0.1 * step)
            p_a.grad = g.clone()
            p_b.grad = g.clone()
            opt_a.step()
            opt_b.step()
        assert torch.equal(p_a.detach(), p_b.detach())

    def test_fp32_mode_ignores_v_reset_interval(self) -> None:
        torch.manual_seed(17)
        w0 = torch.randn(64)
        p_a = torch.nn.Parameter(w0.clone())
        p_b = torch.nn.Parameter(w0.clone())
        opt_a = LuminaVL1Experimental([p_a], lr=1e-2, state_mode="fp32", stochastic_rounding=False, warn=False)
        opt_b = LuminaVL1Experimental(
            [p_b], lr=1e-2, state_mode="fp32", stochastic_rounding=False, v_reset_interval=2, warn=False
        )
        for _ in range(6):
            g = torch.randn(64)
            p_a.grad = g.clone()
            p_b.grad = g.clone()
            opt_a.step()
            opt_b.step()
        assert torch.equal(p_a.detach(), p_b.detach())
        assert opt_b.state[p_b]["s_step"] == 6

    @pytest.mark.parametrize("mode", ["fp8_packed16", "mix_fp8_fp4", "fp4_packed8", "fp4_tm", "factored2d"])
    def test_reset_preserves_momentum_and_resets_s_step(self, mode: str) -> None:
        torch.manual_seed(23)
        w0 = torch.randn(8, 16)
        p_ref = torch.nn.Parameter(w0.clone())
        p_rst = torch.nn.Parameter(w0.clone())
        opt_ref = LuminaVL1Experimental(
            [p_ref], lr=1e-2, betas=(0.9, 0.99), state_mode=mode,
            block_size=16, tile_size=16, stochastic_rounding=False, warn=False,
        )
        opt_rst = LuminaVL1Experimental(
            [p_rst], lr=1e-2, betas=(0.9, 0.99), state_mode=mode,
            block_size=16, tile_size=16, stochastic_rounding=False, v_reset_interval=3, warn=False,
        )

        # Steps 1..3 must match bit-for-bit before the first reset on step 4.
        for s in range(1, 4):
            g = torch.randn_like(w0) * (10.0 if s == 1 else 0.05)
            p_ref.grad = g.clone()
            p_rst.grad = g.clone()
            opt_ref.step()
            opt_rst.step()
            assert torch.equal(p_ref.detach(), p_rst.detach())
            assert opt_rst.state[p_rst]["s_step"] == s

        # Step 4 resets second-moment s_t (s_step -> 1) while preserving first-moment m_t.
        g4 = torch.full_like(w0, 0.02)
        p_ref.grad = g4.clone()
        p_rst.grad = g4.clone()
        opt_ref.step()
        opt_rst.step()

        assert opt_rst.state[p_rst]["step"] == 4
        assert opt_rst.state[p_rst]["s_step"] == 1
        assert torch.isfinite(p_rst).all()
        # Because step 1 injected a large spike (10.0), resetting s_t on step 4 must produce a distinct update.
        assert not torch.allclose(p_ref.detach(), p_rst.detach(), atol=1e-6)

        # Step 5 advances s_step to 2.
        p_rst.grad = torch.randn_like(w0) * 0.05
        opt_rst.step()
        assert opt_rst.state[p_rst]["step"] == 5
        assert opt_rst.state[p_rst]["s_step"] == 2

    def test_first_moment_preserved_on_reset_step(self) -> None:
        torch.manual_seed(31)
        w0 = torch.randn(32)
        p = torch.nn.Parameter(w0.clone())
        opt = LuminaVL1Experimental(
            [p], lr=1e-2, betas=(0.9, 0.99), state_mode="fp8_packed16",
            block_size=16, tile_size=16, stochastic_rounding=False, v_reset_interval=2, warn=False,
        )
        p_no_rst = torch.nn.Parameter(w0.clone())
        opt_no_rst = LuminaVL1Experimental(
            [p_no_rst], lr=1e-2, betas=(0.9, 0.99), state_mode="fp8_packed16",
            block_size=16, tile_size=16, stochastic_rounding=False, warn=False,
        )

        for _ in range(3):
            g = torch.randn(32)
            p.grad = g.clone()
            p_no_rst.grad = g.clone()
            opt.step()
            opt_no_rst.step()

        # On step 3 (reset step for interval=2), m codes and m_exp must remain identical to no-reset.
        ms_rst = opt.state[p]["ms_i16"]
        ms_ref = opt_no_rst.state[p_no_rst]["ms_i16"]
        assert torch.equal(ms_rst & 0xFF, ms_ref & 0xFF)
        assert torch.equal(opt.state[p]["m_exp"], opt_no_rst.state[p_no_rst]["m_exp"])

    def test_state_dict_roundtrip_preserves_s_step_schedule(self) -> None:
        torch.manual_seed(41)
        w0 = torch.randn(32)
        p_cont = torch.nn.Parameter(w0.clone())
        p_res = torch.nn.Parameter(w0.clone())
        opt_cont = LuminaVL1Experimental(
            [p_cont], lr=1e-2, state_mode="mix_fp8_fp4", block_size=16, tile_size=16,
            stochastic_rounding=False, v_reset_interval=3, warn=False,
        )
        opt_res = LuminaVL1Experimental(
            [p_res], lr=1e-2, state_mode="mix_fp8_fp4", block_size=16, tile_size=16,
            stochastic_rounding=False, v_reset_interval=3, warn=False,
        )

        grads = [torch.randn(32) * (5.0 if i == 0 else 0.1) for i in range(7)]
        for g in grads[:3]:
            p_cont.grad = g.clone()
            p_res.grad = g.clone()
            opt_cont.step()
            opt_res.step()

        sd = opt_res.state_dict()
        p_reloaded = torch.nn.Parameter(p_res.detach().clone())
        opt_reloaded = LuminaVL1Experimental(
            [p_reloaded], lr=1e-2, state_mode="mix_fp8_fp4", block_size=16, tile_size=16,
            stochastic_rounding=False, v_reset_interval=3, warn=False,
        )
        opt_reloaded.load_state_dict(sd)
        assert opt_reloaded.state[p_reloaded]["s_step"] == 3

        for g in grads[3:]:
            p_cont.grad = g.clone()
            p_reloaded.grad = g.clone()
            opt_cont.step()
            opt_reloaded.step()

        assert torch.equal(p_cont.detach(), p_reloaded.detach())
        assert opt_reloaded.state[p_reloaded]["s_step"] == opt_cont.state[p_cont]["s_step"]

    def test_cpu_bf16_with_v_reset_interval_uses_reset_semantics(self) -> None:
        torch.manual_seed(53)
        w0 = torch.randn(32, dtype=torch.bfloat16)
        p = torch.nn.Parameter(w0.clone())
        opt = LuminaVL1Experimental(
            [p], lr=1e-2, state_mode="fp8_packed16", block_size=16, tile_size=16,
            stochastic_rounding=False, v_reset_interval=2, warn=False,
        )
        for _ in range(4):
            p.grad = torch.randn(32, dtype=torch.bfloat16)
            opt.step()
        assert opt.state[p]["step"] == 4
        assert opt.state[p]["s_step"] == 2
        assert torch.isfinite(p).all()

    def test_checkpoint_without_v_reset_key_backfills_default(self) -> None:
        torch.manual_seed(59)
        p_old = torch.nn.Parameter(torch.randn(32))
        opt_old = LuminaVL1Experimental(
            [p_old], lr=1e-2, state_mode="fp8_packed16", block_size=16, tile_size=16,
            stochastic_rounding=False, warn=False,
        )
        for _ in range(4):
            p_old.grad = torch.randn(32)
            opt_old.step()

        # Simulate a checkpoint saved before v_reset_interval and s_step existed.
        sd = opt_old.state_dict()
        for grp in sd["param_groups"]:
            grp.pop("v_reset_interval", None)
        for st_dict in sd["state"].values():
            st_dict.pop("s_step", None)

        p_new = torch.nn.Parameter(p_old.detach().clone())
        opt_new = LuminaVL1Experimental(
            [p_new], lr=1e-2, state_mode="fp8_packed16", block_size=16, tile_size=16,
            stochastic_rounding=False, v_reset_interval=3, warn=False,
        )
        opt_new.load_state_dict(sd)
        p_new.grad = torch.randn(32)
        opt_new.step()
        # Loaded step=4 >= v_reset_interval=3 resets s_step to 1 on step 5.
        assert opt_new.state[p_new]["step"] == 5
        assert opt_new.state[p_new]["s_step"] == 1

    def test_triton_kernels_compile_with_reset_s_true_and_false(self) -> None:
        triton = pytest.importorskip("triton")
        from triton.backends.compiler import GPUTarget
        from triton.compiler import ASTSource

        from luminamoon.experimental.optimizer import kernels as opt_k

        target = GPUTarget("cuda", 89, 32)
        for reset_s in (False, True):
            src_fp8 = ASTSource(
                fn=opt_k._TRITON_FP8_PACKED16_KERNEL,
                signature={
                    "w_ptr": "*fp32", "g_ptr": "*fp32", "ms_ptr": "*i16", "m_exp_ptr": "*i8", "s_exp_ptr": "*i8",
                    "n_elements": "i32", "n_blocks": "i32",
                    "lr": "fp32", "beta1": "fp32", "beta2": "fp32",
                    "inv_bc1": "fp32", "inv_bc2": "fp32", "inv_bc2_prev": "fp32",
                    "eps": "fp32", "wd": "fp32", "var_temper": "fp32",
                    "sr_seed_p": "i32", "weyl_p": "i32",
                },
                constexprs={
                    "IS_STEP_ONE": False, "USE_RTV": True, "USE_BOUND": True,
                    "USE_CAUTIOUS": True, "USE_CWD": False, "USE_NATIVE_FP8": False,
                    "USE_BF16_SR": False, "USE_FP16_SR": False,
                    "BLK": 32, "BLOCKS_PER_PROG": 32, "RESET_S": reset_s,
                },
            )
            assert len(triton.compile(src_fp8, target=target, options={"enable_fp_fusion": True}).asm["ptx"]) > 0

            src_mix = ASTSource(
                fn=opt_k._TRITON_MIX_FP8_FP4_KERNEL,
                signature={
                    "w_ptr": "*fp32", "g_ptr": "*fp32", "m_u8_ptr": "*u8", "s_pack_ptr": "*u8",
                    "m_exp_ptr": "*i8", "s_exp_ptr": "*i8", "s_tm_ptr": "*fp32",
                    "n_elements": "i32", "n_blocks": "i32",
                    "lr": "fp32", "beta1": "fp32", "beta2": "fp32",
                    "inv_bc1": "fp32", "inv_bc2": "fp32", "inv_bc2_prev": "fp32",
                    "eps": "fp32", "wd": "fp32", "var_temper": "fp32",
                    "sr_seed_p": "i32", "weyl_p": "i32",
                },
                constexprs={
                    "IS_STEP_ONE": False, "USE_RTV": True, "USE_BOUND": True,
                    "USE_CAUTIOUS": True, "USE_CWD": False, "USE_NATIVE_FP8": False,
                    "USE_BF16_SR": False, "USE_FP16_SR": False,
                    "PAIRS_PER_BLK": 16, "BLOCKS_PER_PROG": 32, "RESET_S": reset_s,
                },
            )
            assert len(triton.compile(src_mix, target=target, options={"enable_fp_fusion": True}).asm["ptx"]) > 0

            src_fp4 = ASTSource(
                fn=opt_k._TRITON_FP4_PACKED8_KERNEL,
                signature={
                    "w_ptr": "*fp32", "g_ptr": "*fp32", "ms_u8_ptr": "*u8", "m_exp_ptr": "*i8", "s_exp_ptr": "*i8",
                    "n_elements": "i32", "n_blocks": "i32",
                    "lr": "fp32", "beta1": "fp32", "beta2": "fp32",
                    "inv_bc1": "fp32", "inv_bc2": "fp32", "inv_bc2_prev": "fp32",
                    "eps": "fp32", "wd": "fp32", "var_temper": "fp32",
                    "sr_seed_p": "i32", "weyl_p": "i32",
                },
                constexprs={
                    "IS_STEP_ONE": False, "USE_RTV": True, "USE_BOUND": True,
                    "USE_CAUTIOUS": True, "USE_CWD": False,
                    "USE_BF16_SR": False, "USE_FP16_SR": False,
                    "BLK": 32, "BLOCKS_PER_PROG": 32, "RESET_S": reset_s,
                },
            )
            assert len(triton.compile(src_fp4, target=target, options={"enable_fp_fusion": True}).asm["ptx"]) > 0


class TestDynamicRaTanh:
    """Verify norm-free `DynamicRaTanh` across Torch, autograd, low-precision, and NumPy."""

    def test_formula_and_exports(self) -> None:
        assert lm.DynamicRaTanh is DynamicRaTanh
        layer = DynamicRaTanh(8, alpha_init=0.75, shift_init=0.25, learnable_shift=True, b=1.5)
        with torch.no_grad():
            layer.weight.copy_(torch.linspace(0.5, 2.0, 8))
            layer.bias.copy_(torch.linspace(-0.3, 0.3, 8))
        x = torch.randn(3, 5, 8)
        expected = layer.weight * ra_tanh(layer.alpha * x + layer.shift, b=1.5) + layer.bias
        assert torch.allclose(layer(x), expected, atol=1e-6, rtol=1e-6)

    def test_options_and_reset_parameters(self) -> None:
        no_shift = DynamicRaTanh((2, 4), learnable_shift=False, elementwise_affine=True, bias=False)
        assert no_shift.shift is None
        assert no_shift.weight is not None and no_shift.weight.shape == (2, 4)
        assert no_shift.bias is None
        x = torch.randn(3, 2, 4)
        expected = no_shift.weight * ra_tanh(no_shift.alpha * x, b=1.0)
        assert torch.allclose(no_shift(x), expected, atol=1e-6)

        no_affine = DynamicRaTanh(6, elementwise_affine=False, bias=True)
        assert no_affine.weight is None and no_affine.bias is None
        assert no_affine.alpha is not None and no_affine.shift is not None

        layer = DynamicRaTanh(4, alpha_init=0.4, shift_init=-0.1)
        with torch.no_grad():
            layer.alpha.fill_(9.0)
            layer.shift.fill_(3.0)
            layer.weight.fill_(5.0)
            layer.bias.fill_(2.0)
        layer.reset_parameters()
        assert math.isclose(float(layer.alpha.item()), 0.4, rel_tol=1e-6)
        assert math.isclose(float(layer.shift.item()), -0.1, rel_tol=1e-6)
        assert torch.allclose(layer.weight, torch.ones(4))
        assert torch.allclose(layer.bias, torch.zeros(4))

    def test_gradcheck_double_precision(self) -> None:
        torch.manual_seed(71)
        layer = DynamicRaTanh(6, alpha_init=0.6, shift_init=0.15, b=1.2, dtype=torch.float64)
        x = torch.randn(2, 3, 6, dtype=torch.float64, requires_grad=True)

        def fn(x_in: torch.Tensor, a: torch.Tensor, s: torch.Tensor, w: torch.Tensor, b_: torch.Tensor) -> torch.Tensor:
            return w * ra_tanh(x_in * a + s, b=1.2) + b_

        assert torch.autograd.gradcheck(fn, (x, layer.alpha, layer.shift, layer.weight, layer.bias), eps=1e-6, atol=1e-5)

        out = layer(x)
        out.sum().backward()
        for param in (x, layer.alpha, layer.shift, layer.weight, layer.bias):
            assert param.grad is not None and torch.isfinite(param.grad).all()

    @pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
    def test_low_precision_forward_and_backward(self, dtype: torch.dtype) -> None:
        torch.manual_seed(73)
        layer = DynamicRaTanh(16, alpha_init=0.5, shift_init=0.1, dtype=dtype)
        x = (torch.randn(2, 4, 16, dtype=dtype) * 20.0).requires_grad_(True)
        y = layer(x)
        assert y.dtype == dtype
        assert torch.isfinite(y).all()
        y.sum().backward()
        assert x.grad is not None and torch.isfinite(x.grad).all()
        assert layer.alpha.grad is not None and torch.isfinite(layer.alpha.grad).all()
        assert layer.shift.grad is not None and torch.isfinite(layer.shift.grad).all()

    def test_numpy_parity(self) -> None:
        torch.manual_seed(79)
        layer = DynamicRaTanh(8, alpha_init=0.65, shift_init=-0.2, b=1.4)
        with torch.no_grad():
            layer.weight.copy_(torch.randn(8))
            layer.bias.copy_(torch.randn(8))
        x_np = np.random.default_rng(7).normal(size=(3, 4, 8)).astype(np.float32)
        y_np = layer(x_np)
        y_th = layer(torch.from_numpy(x_np)).detach().numpy()
        assert isinstance(y_np, np.ndarray) and y_np.dtype == np.float32
        assert np.allclose(y_np, y_th, atol=1e-6, rtol=1e-5)

        # bfloat16 module parameters convert to float32 on NumPy inputs.
        layer_bf16 = DynamicRaTanh(4, alpha_init=0.5, shift_init=0.1, dtype=torch.bfloat16)
        x_bf_np = np.array([1.0, -1.0, 0.5, -0.5], dtype=np.float32)
        y_bf_np = layer_bf16(x_bf_np)
        assert isinstance(y_bf_np, np.ndarray) and np.isfinite(y_bf_np).all()

        # Integer Torch tensors promote to float32 (matching NumPy) instead of truncating alpha.
        layer_f32 = DynamicRaTanh(4, alpha_init=0.5, shift_init=0.0)
        x_int = torch.tensor([1, 2, -1, -2], dtype=torch.int64)
        y_int = layer_f32(x_int)
        assert y_int.dtype == torch.float32
        assert torch.allclose(y_int, layer_f32(x_int.to(torch.float32)), atol=1e-6)

    def test_torch_compile_eager_parity(self) -> None:
        torch.manual_seed(83)
        layer = DynamicRaTanh(8, alpha_init=0.5, shift_init=0.1, b=1.25)
        compiled = torch.compile(layer, backend="eager")
        x = torch.randn(2, 4, 8, requires_grad=True)
        y = compiled(x)
        y_ref = layer(x.detach())
        assert torch.allclose(y, y_ref, atol=1e-6, rtol=1e-6)
        y.sum().backward()
        assert x.grad is not None and torch.isfinite(x.grad).all()

    def test_validation_errors(self) -> None:
        with pytest.raises(ValueError, match="normalized_shape"):
            DynamicRaTanh(0)
        with pytest.raises(ValueError, match="normalized_shape"):
            DynamicRaTanh(True)  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="alpha_init"):
            DynamicRaTanh(4, alpha_init=float("nan"))
        with pytest.raises(ValueError, match="shift_init"):
            DynamicRaTanh(4, shift_init=float("inf"))
        with pytest.raises(ValueError, match="b must be finite"):
            DynamicRaTanh(4, b=0.0)
        layer = DynamicRaTanh(8)
        with pytest.raises(ValueError, match="Expected input trailing shape"):
            layer(torch.randn(2, 7))
        with pytest.raises(ValueError, match="complex input dtype"):
            layer(torch.zeros(2, 8, dtype=torch.complex64))
        with pytest.raises(TypeError, match="Unsupported input type"):
            layer([1.0] * 8)
