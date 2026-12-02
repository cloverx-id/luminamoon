from __future__ import annotations

import pytest
import torch
import torch.nn as nn

import luminamoon
from luminamoon.experimental import detect_lowbit_capabilities
from luminamoon.experimental.nn import HadamardRaNorm, QuaternionLinear
from luminamoon.experimental.optimizer import (
    L1SphereConstraint,
    LuminaVHybridSpectralExperimental,
    LuminaVL1Experimental,
    ScaledWeightDecayScheduler,
    pack_2x8_into_int16,
    tiled_newton_schulz,
    unpack_int16_to_2x8,
)
from luminamoon.nn import LinearCrossEntropy, RaAttention, RaNorm, RaSwiGLU
from luminamoon.optimizer import LuminaV


class _CompositeExperimentalBlock(nn.Module):
    """Combines core luminamoon.nn with luminamoon.experimental.nn to catch collisions."""

    def __init__(self, dim: int = 32, vocab: int = 64) -> None:
        super().__init__()
        self.embed = nn.Embedding(vocab, dim)
        self.norm1 = HadamardRaNorm(dim, block_size=16, warn=False)
        self.attn = RaAttention(dim=dim, num_heads=4, is_causal=True)
        self.norm2 = RaNorm(dim)
        self.q_proj = QuaternionLinear(dim, dim, warn=False)
        self.ffn = RaSwiGLU(dim, dim * 2)
        self.head_weight = nn.Parameter(torch.randn(vocab, dim) * 0.05)
        self.loss_fn = LinearCrossEntropy()

    def forward(self, tokens: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        x = self.embed(tokens)
        x = x + self.attn(self.norm1(x))
        x = x + self.ffn(self.q_proj(self.norm2(x)))
        return self.loss_fn(x.reshape(-1, x.shape[-1]), self.head_weight, targets.reshape(-1))


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_t2_l1_mix_fp8_fp4_state_memory_and_convergence(dtype: torch.dtype) -> None:
    torch.manual_seed(23)
    w_star = torch.randn(64, 64, dtype=torch.float32) * 0.5
    p_mix = nn.Parameter(torch.randn(64, 64, dtype=dtype))
    p_ref = nn.Parameter(p_mix.detach().clone().to(torch.float32))

    opt_mix = LuminaVL1Experimental([p_mix], lr=5e-2, state_mode="mix_fp8_fp4", warn=False)
    opt_ref = LuminaVL1Experimental([p_ref], lr=5e-2, state_mode="fp32", warn=False)

    init_loss = ((p_mix.detach().to(torch.float32) - w_star) ** 2).mean().item()
    for _ in range(30):
        opt_mix.zero_grad()
        loss_m = ((p_mix.to(torch.float32) - w_star) ** 2).mean()
        loss_m.backward()
        opt_mix.step()

        opt_ref.zero_grad()
        loss_r = ((p_ref - w_star) ** 2).mean()
        loss_r.backward()
        opt_ref.step()

    final_mix = ((p_mix.detach().to(torch.float32) - w_star) ** 2).mean().item()
    final_ref = ((p_ref.detach() - w_star) ** 2).mean().item()
    assert final_mix < init_loss * 0.5
    assert final_mix < final_ref * 1.5 + 1e-3

    # Verify resident state memory stays compact (< 2.0 B/param vs 8.0 B/param FP32).
    bpp = opt_mix.state_bytes() / float(p_mix.numel())
    assert bpp < 2.0, f"Expected < 2.0 B/param for mix_fp8_fp4, got {bpp:.3f}"


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize(
    "opt_kind",
    ["luminav_in_backward_swd", "luminav_t1_cwd", "l1_mix_fp8_fp4_swd", "l1_factored2d"],
)
def test_cross_module_composability_matrix_no_collisions(
    dtype: torch.dtype,
    opt_kind: str,
) -> None:
    """Verify core luminamoon + experimental modules compose without errors in FP32 and BF16."""
    assert hasattr(luminamoon, "experimental")
    torch.manual_seed(101)
    model = _CompositeExperimentalBlock(dim=32, vocab=64).to(dtype)
    tokens = torch.randint(0, 64, (2, 16))
    targets = torch.randint(0, 64, (2, 16))

    before = model.q_proj.weight.detach().clone().to(torch.float32)
    ctrl = None
    swd = None

    if opt_kind == "luminav_in_backward_swd":
        opt = LuminaV(model.parameters(), lr=2e-3, buffer="t2", variance_type="rtv", weight_decay=0.05)
        ctrl = opt.attach_in_backward(clear_grad=True, warn=False)
        swd = ScaledWeightDecayScheduler(opt, lr_max=2e-3, warn=False)
    elif opt_kind == "luminav_t1_cwd":
        opt = LuminaV(
            model.parameters(),
            lr=2e-3,
            buffer="t1",
            weight_decay=0.05,
            cautious_weight_decay=True,
        )
    elif opt_kind == "l1_mix_fp8_fp4_swd":
        opt = LuminaVL1Experimental(
            model.parameters(),
            lr=2e-3,
            weight_decay=0.05,
            state_mode="mix_fp8_fp4",
            warn=False,
        )
        swd = ScaledWeightDecayScheduler(opt, lr_max=2e-3, warn=False)
    else:
        opt = LuminaVL1Experimental(
            model.parameters(),
            lr=2e-3,
            weight_decay=0.05,
            state_mode="factored2d",
            warn=False,
        )

    losses: list[float] = []
    try:
        for step in range(4):
            if ctrl is None:
                opt.zero_grad()
            loss = model(tokens, targets)
            assert torch.isfinite(loss), f"Non-finite loss at step {step} ({dtype}, {opt_kind})"
            losses.append(float(loss.item()))
            loss.backward()
            if ctrl is not None:
                assert ctrl.finish_step() > 0
            else:
                opt.step()
            if swd is not None:
                opt.param_groups[0]["lr"] = 2e-3 * (1.0 - 0.1 * (step + 1))
                eff_wd = swd.step()
                assert eff_wd[0] < 0.05
    finally:
        if ctrl is not None:
            ctrl.detach()

    after = model.q_proj.weight.detach().to(torch.float32)
    assert torch.isfinite(after).all()
    assert not torch.equal(before, after), "Expected weights to update"
    assert all(torch.isfinite(p).all() for p in model.parameters())


def test_himuon_hybrid_spectral_and_l1_sphere_constraint() -> None:
    torch.manual_seed(81)
    ns = tiled_newton_schulz(torch.randn(96, 96), tile_size=64, steps=5)
    assert torch.isfinite(ns).all()

    p = nn.Parameter(torch.randn(32, 32))
    opt = LuminaVHybridSpectralExperimental([p], lr=1e-2, l1_sphere_radius=12.0, warn=False)
    for _ in range(5):
        opt.zero_grad()
        p.pow(2).mean().backward()
        opt.step()
    row_l1 = p.detach().abs().sum(dim=-1)
    assert torch.allclose(row_l1, torch.full_like(row_l1, 12.0), atol=1e-4)

    p2 = nn.Parameter(torch.randn(16, 24))
    cons = L1SphereConstraint(radius=8.0, warn=False)
    assert cons.apply([p2]) == 1
    assert torch.allclose(p2.detach().abs().sum(dim=-1), torch.full((16,), 8.0), atol=1e-5)


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_fp8_packed16_2x8_slicing_and_rtv_state_budget(dtype: torch.dtype) -> None:
    lo = torch.arange(256, dtype=torch.uint8)
    hi = torch.arange(255, -1, -1, dtype=torch.uint8)
    packed = pack_2x8_into_int16(lo, hi)
    assert packed.dtype == torch.int16
    lo2, hi2 = unpack_int16_to_2x8(packed)
    assert torch.equal(lo, lo2) and torch.equal(hi, hi2)

    torch.manual_seed(97)
    w_star = torch.randn(64, 64, dtype=torch.float32) * 0.5
    p = nn.Parameter(torch.randn(64, 64, dtype=dtype))
    opt = LuminaVL1Experimental([p], lr=5e-2, state_mode="fp8_packed16", variance_type="rtv", warn=False)

    init_loss = ((p.detach().to(torch.float32) - w_star) ** 2).mean().item()
    for step in range(25):
        opt.zero_grad()
        loss = ((p.to(torch.float32) - w_star) ** 2).mean()
        loss.backward()
        if step == 10 and p.grad is not None:
            p.grad[0, 0] += 50.0  # outlier spike guarded by RTV
        opt.step()

    final_loss = ((p.detach().to(torch.float32) - w_star) ** 2).mean().item()
    assert final_loss < init_loss * 0.5
    assert torch.isfinite(p).all()
    bpp = opt.state_bytes() / float(p.numel())
    assert bpp < 2.25, f"Expected ~2.125 B/param for fp8_packed16, got {bpp:.3f}"


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_fp4_packed8_1byte_state_budget_and_convergence(dtype: torch.dtype) -> None:
    torch.manual_seed(103)
    w_star = torch.randn(64, 64, dtype=torch.float32) * 0.5
    p = nn.Parameter(torch.randn(64, 64, dtype=dtype))
    opt = LuminaVL1Experimental([p], lr=5e-2, state_mode="fp4_packed8", variance_type="rtv", warn=False)
    init_loss = ((p.detach().to(torch.float32) - w_star) ** 2).mean().item()
    for _ in range(25):
        opt.zero_grad()
        ((p.to(torch.float32) - w_star) ** 2).mean().backward()
        opt.step()
    final_loss = ((p.detach().to(torch.float32) - w_star) ** 2).mean().item()
    assert final_loss < init_loss * 0.6
    assert torch.isfinite(p).all()
    bpp = opt.state_bytes() / float(p.numel())
    assert bpp < 1.15, f"Expected ~1.06 B/param for fp4_packed8, got {bpp:.3f}"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA GPU required for Triton parity check")
@pytest.mark.parametrize("state_mode", ["fp8_packed16", "mix_fp8_fp4", "fp4_packed8"])
@pytest.mark.parametrize("fuse_tensors", [False, True])
def test_cuda_triton_t2_l1_matches_cpu_reference(state_mode: str, fuse_tensors: bool) -> None:
    """Verify Triton CUDA T2-L1 kernels (including Tile-Mean mix_fp8_fp4 & blockwise cautious) match CPU."""
    torch.manual_seed(113)
    w_init = torch.randn(64, 37, dtype=torch.float32) * 0.25  # non-multiple-of-32 tail
    grads = [torch.randn(64, 37, dtype=torch.float32) * 0.1 for _ in range(6)]

    p_cpu = nn.Parameter(w_init.clone())
    p_gpu = nn.Parameter(w_init.clone().cuda())

    opt_cpu = LuminaVL1Experimental(
        [p_cpu],
        lr=1e-2,
        weight_decay=0.01,
        state_mode=state_mode,  # type: ignore[arg-type]
        variance_type="rtv",
        cautious=True,
        cautious_weight_decay=True,
        stochastic_rounding=False,
        warn=False,
    )
    opt_gpu = LuminaVL1Experimental(
        [p_gpu],
        lr=1e-2,
        weight_decay=0.01,
        state_mode=state_mode,  # type: ignore[arg-type]
        variance_type="rtv",
        cautious=True,
        cautious_weight_decay=True,
        stochastic_rounding=False,
        fuse_tensors=fuse_tensors,
        warn=False,
    )

    for g in grads:
        p_cpu.grad = g.clone()
        p_gpu.grad = g.cuda()
        opt_cpu.step()
        opt_gpu.step()

    diff = (p_cpu.detach() - p_gpu.detach().cpu()).abs()
    rel_l2 = (p_cpu.detach() - p_gpu.detach().cpu()).norm() / (p_cpu.detach().norm() + 1e-12)
    assert torch.isfinite(p_gpu).all()
    assert rel_l2.item() < 2e-2, f"{state_mode} (fuse={fuse_tensors}) CPU vs Triton rel_l2={rel_l2.item():.4f}, max={diff.max().item():.4e}"


def test_detect_lowbit_capabilities_auto_routing(monkeypatch: pytest.MonkeyPatch) -> None:
    cpu_caps = detect_lowbit_capabilities("cpu")
    assert cpu_caps.device_type == "cpu"
    assert cpu_caps.recommended_linear_mode == "fp16_e8m0"
    assert cpu_caps.recommended_optimizer_mode == "mix_fp8_fp4"

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    for cc, expected_linear, exp_fp8, exp_fp4 in [
        ((8, 0), "fp16_e8m0", False, False),
        ((8, 9), "w8a8g8", True, False),
        ((9, 0), "w8a8g8", True, False),
        ((10, 0), "w4a4g8", True, True),
        ((12, 0), "w4a4g8", True, True),
    ]:
        monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _dev=None, _cc=cc: _cc)
        caps = detect_lowbit_capabilities(torch.device("cuda", 0))
        assert caps.arch == f"sm_{cc[0]}{cc[1]}"
        assert caps.native_fp8_tc is exp_fp8
        assert caps.native_fp4_tc is exp_fp4
        assert caps.recommended_linear_mode == expected_linear
        assert caps.recommended_optimizer_mode == "mix_fp8_fp4"


@pytest.mark.parametrize("state_mode", ["fp8_packed16", "mix_fp8_fp4", "fp4_packed8"])
def test_t2_l1_fp16_stochastic_rounding_and_convergence(state_mode: str) -> None:
    """Verify LuminaVL1Experimental converges in FP16 with unbiased stochastic rounding."""
    torch.manual_seed(151)
    w_star = torch.randn(32, 32, dtype=torch.float32) * 0.5
    p = nn.Parameter(torch.randn(32, 32, dtype=torch.float16))
    opt = LuminaVL1Experimental(
        [p],
        lr=3e-2,
        weight_decay=0.01,
        state_mode=state_mode,  # type: ignore[arg-type]
        stochastic_rounding=True,
        warn=False,
    )
    init_loss = ((p.detach().to(torch.float32) - w_star) ** 2).mean().item()
    for _ in range(25):
        opt.zero_grad()
        ((p.to(torch.float32) - w_star) ** 2).mean().backward()
        opt.step()
    final_loss = ((p.detach().to(torch.float32) - w_star) ** 2).mean().item()
    assert torch.isfinite(p).all()
    assert p.dtype == torch.float16
    assert final_loss < init_loss * 0.6


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA GPU required for Triton FP16 parity check")
@pytest.mark.parametrize("state_mode", ["fp8_packed16", "mix_fp8_fp4", "fp4_packed8"])
@pytest.mark.parametrize("fuse_tensors", [False, True])
def test_cuda_triton_t2_l1_fp16_matches_cpu_reference(state_mode: str, fuse_tensors: bool) -> None:
    """Verify CUDA Triton FP16 fast path (per-tensor and fused bucket) matches CPU reference."""
    torch.manual_seed(163)
    w_init = (torch.randn(64, 37) * 0.25).half()
    grads = [(torch.randn(64, 37) * 0.1).half() for _ in range(5)]

    p_cpu = nn.Parameter(w_init.clone())
    p_gpu = nn.Parameter(w_init.clone().cuda())

    opt_cpu = LuminaVL1Experimental(
        [p_cpu], lr=1e-2, weight_decay=0.01, state_mode=state_mode,  # type: ignore[arg-type]
        cautious=True, cautious_weight_decay=True, stochastic_rounding=False, warn=False,
    )
    opt_gpu = LuminaVL1Experimental(
        [p_gpu], lr=1e-2, weight_decay=0.01, state_mode=state_mode,  # type: ignore[arg-type]
        cautious=True, cautious_weight_decay=True, stochastic_rounding=False,
        fuse_tensors=fuse_tensors, warn=False,
    )
    for g in grads:
        p_cpu.grad = g.clone()
        p_gpu.grad = g.cuda()
        opt_cpu.step()
        opt_gpu.step()

    assert torch.isfinite(p_gpu).all() and p_gpu.dtype == torch.float16
    rel_l2 = (p_cpu.detach().float() - p_gpu.detach().cpu().float()).norm() / (p_cpu.detach().float().norm() + 1e-12)
    assert rel_l2.item() < 2e-2, f"FP16 {state_mode} (fuse={fuse_tensors}) rel_l2={rel_l2.item():.4f}"
