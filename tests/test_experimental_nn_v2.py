from __future__ import annotations

from pathlib import Path
import warnings

import pytest
import torch
import torch.nn as nn

from luminamoon.experimental import (
    LuminaExperimentalWarning,
    reset_experimental_warnings,
)
from luminamoon.experimental.data import (
    F2LinearHashPartitioner,
    compress_bf16_lossless,
    decompress_bf16_lossless,
)
from luminamoon.experimental.nn import (
    FP4TranspositionInvariantLinear,
    HadamardKVCacheQuantizer,
    HadamardRaNorm,
    PrecisionWrapper,
    QuaternionLinear,
    ScaleResilientConv2d,
    ScaleResilientLinear,
    TMac2BitLinear,
    hadamard_transform,
    quantize_fp4_2d_block,
    quaternion_linear,
    unwrap_scale_resilient,
    wrap_scale_resilient,
)
from luminamoon.experimental.optimizer import LuminaVL1Experimental
from luminamoon.nn import RaNorm


def _explicit_hamilton_weight(weight: torch.Tensor) -> torch.Tensor:
    wr, wi, wj, wk = weight[0], weight[1], weight[2], weight[3]
    row0 = torch.cat((wr, -wi, -wj, -wk), dim=1)
    row1 = torch.cat((wi, wr, wk, -wj), dim=1)
    row2 = torch.cat((wj, -wk, wr, wi), dim=1)
    row3 = torch.cat((wk, wj, -wi, wr), dim=1)
    return torch.cat((row0, row1, row2, row3), dim=0)


def test_experimental_warning_once_and_suppression(monkeypatch: pytest.MonkeyPatch) -> None:
    reset_experimental_warnings()
    monkeypatch.delenv("LUMINAMOON_SUPPRESS_EXPERIMENTAL_WARNINGS", raising=False)
    monkeypatch.delenv("LUMINAMOON_SUPPRESS_WARNINGS", raising=False)

    with pytest.warns(LuminaExperimentalWarning, match="QuaternionLinear"):
        _ = QuaternionLinear(16, 16)

    # Second instantiation must not re-emit the same warning.
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        _ = QuaternionLinear(16, 16)
    assert not [w for w in caught if issubclass(w.category, LuminaExperimentalWarning)]

    # Explicit warn=False suppresses on a fresh cache.
    reset_experimental_warnings()
    with warnings.catch_warnings(record=True) as caught_kw:
        warnings.simplefilter("always")
        _ = QuaternionLinear(16, 16, warn=False)
    assert not caught_kw

    # Environment variable suppresses globally.
    reset_experimental_warnings()
    monkeypatch.setenv("LUMINAMOON_SUPPRESS_EXPERIMENTAL_WARNINGS", "1")
    with warnings.catch_warnings(record=True) as caught_env:
        warnings.simplefilter("always")
        _ = HadamardRaNorm(16)
    assert not caught_env


@pytest.mark.parametrize("dtype", [torch.float64, torch.float32, torch.bfloat16])
@pytest.mark.parametrize("block_size", [16, 64])
def test_hadamard_involution_and_parseval(dtype: torch.dtype, block_size: int) -> None:
    torch.manual_seed(7)
    x = torch.randn(4, 64, dtype=dtype)
    rot = hadamard_transform(x, block_size=block_size)
    inv = hadamard_transform(rot, block_size=block_size)

    tol = 1e-12 if dtype == torch.float64 else (1e-5 if dtype == torch.float32 else 2e-2)
    assert inv.dtype == dtype
    assert torch.allclose(inv, x, atol=tol, rtol=tol)
    norm_dtype = torch.float64 if dtype == torch.float64 else torch.float32
    norm_x = x.to(norm_dtype).norm(dim=-1)
    norm_r = rot.to(norm_dtype).norm(dim=-1)
    assert torch.allclose(norm_r, norm_x, atol=tol * 4, rtol=tol * 4)


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_hadamard_ranorm_and_kv_cache_parity(dtype: torch.dtype) -> None:
    torch.manual_seed(11)
    x = torch.zeros(2, 64, dtype=dtype)
    x[:, 0] = 50.0  # extreme 1-hot channel outlier

    h_norm = HadamardRaNorm(64, block_size=16, warn=False).to(dtype)
    base_norm = RaNorm(64).to(dtype)
    y_h = h_norm(x)
    y_b = base_norm(x)
    assert torch.isfinite(y_h).all()
    assert y_h.dtype == dtype
    assert y_h.abs().max().item() < y_b.abs().max().item()

    # KV-cache INT8 + H16 preserves attention score dot product under channel outliers.
    q = torch.randn(2, 32, 64, dtype=dtype)
    k = torch.randn(2, 32, 64, dtype=dtype)
    k[:, :, :4] *= 30.0
    quantizer = HadamardKVCacheQuantizer(block_size=16, warn=False)
    k_q, k_scales = quantizer.quantize(k)
    assert k_q.dtype == torch.int8

    k_rot_rec = quantizer.dequantize(k_q, k_scales, invert=False, dtype=torch.float32)
    q_rot = hadamard_transform(q.to(torch.float32), block_size=16)
    scores_rec = torch.matmul(q_rot, k_rot_rec.transpose(-1, -2))
    scores_ref = torch.matmul(q.to(torch.float32), k.to(torch.float32).transpose(-1, -2))
    cos = torch.nn.functional.cosine_similarity(scores_rec.reshape(-1), scores_ref.reshape(-1), dim=0)
    assert cos.item() > 0.995


def test_quaternion_linear_exact_hamilton_parity_and_gradcheck() -> None:
    torch.manual_seed(19)
    x = torch.randn(3, 16, dtype=torch.float64, requires_grad=True)
    w = torch.randn(4, 3, 4, dtype=torch.float64, requires_grad=True)
    b = torch.randn(12, dtype=torch.float64, requires_grad=True)

    y_fast = quaternion_linear(x, w, b)
    y_ref = torch.nn.functional.linear(x, _explicit_hamilton_weight(w), b)
    assert torch.allclose(y_fast, y_ref, atol=1e-13, rtol=1e-13)
    assert torch.autograd.gradcheck(lambda inp, wt, bs: quaternion_linear(inp, wt, bs), (x, w, b))


def test_f2_linear_hash_homomorphism_and_prefix_balance() -> None:
    part = F2LinearHashPartitioner(16, seed=42, warn=False)
    for i in range(128):
        x = (i * 0x123456789ABCDEF1) & 0xFFFFFFFFFFFFFFFF
        y = ((i + 13) * 0x0FEDCBA987654321) & 0xFFFFFFFFFFFFFFFF
        assert part.partition_one(x ^ y) == (part.partition_one(x) ^ part.partition_one(y))

    prefix = 0xDEADBEEFCAFE0000
    counts = [0] * 16
    for low in range(4096):
        counts[part.partition_one(prefix | low)] += 1
    assert min(counts) > 200 and max(counts) < 320


@pytest.mark.parametrize("mode", ["w8a8g8", "w4a8g8", "w4a4g8", "fp16_e8m0"])
@pytest.mark.parametrize("scale", [1e-18, 1.0, 1e18])
def test_scale_resilient_linear_extreme_dynamic_range(mode: str, scale: float) -> None:
    torch.manual_seed(31)
    # Prime shapes (13 -> 37) test non-multiple-of-16/32 padding boundaries.
    base = nn.Linear(13, 37)
    wrapped = ScaleResilientLinear(base, mode=mode, block_size=32, warn=False)  # type: ignore[arg-type]
    x = (torch.randn(4, 13) * scale).requires_grad_(True)
    y = wrapped(x)
    assert torch.isfinite(y).all()
    loss = (y / scale).pow(2).mean()
    loss.backward()
    assert x.grad is not None and torch.isfinite(x.grad).all()
    assert wrapped.weight.grad is not None and torch.isfinite(wrapped.weight.grad).all()


def test_scale_resilient_alternating_1step_transient_spikes() -> None:
    """Alternating 200x 1-step transient channel spikes must stay bounded."""
    torch.manual_seed(43)
    base = nn.Linear(32, 32, bias=False)
    wrapped = ScaleResilientLinear(base, mode="w4a8g8", smooth_diag=True, use_hadamard=True, warn=False)
    wrapped.train()

    for step in range(8):
        x = torch.randn(16, 32)
        spike_ch = step % 2
        x[:, spike_ch] *= 200.0
        x.requires_grad_(True)

        y = wrapped(x)
        with torch.no_grad():
            y_ref = torch.nn.functional.linear(x, base.weight)
            rel_l2 = (y - y_ref).norm() / (y_ref.norm() + 1e-12)
        assert torch.isfinite(y).all()
        assert rel_l2.item() < 0.25, f"Transient spike error too high at step {step}: {rel_l2.item():.4f}"

        y.pow(2).mean().backward()
        assert wrapped.weight.grad is not None and torch.isfinite(wrapped.weight.grad).all()
        wrapped.zero_grad()


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_wrap_scale_resilient_transformer_and_conv2d_with_luminav(dtype: torch.dtype) -> None:
    torch.manual_seed(55)
    enc = nn.TransformerEncoderLayer(d_model=32, nhead=4, dim_feedforward=64, batch_first=True)
    wrap_scale_resilient(enc, mode="w4a8g8", warn=False)
    # Exact nn.Linear children are wrapped; MHA out_proj subclass must stay untouched.
    assert isinstance(enc.linear1, ScaleResilientLinear)
    assert isinstance(enc.linear2, ScaleResilientLinear)
    assert not isinstance(enc.self_attn.out_proj, ScaleResilientLinear)

    conv_net = nn.Sequential(nn.Conv2d(3, 8, kernel_size=3, padding=1), nn.ReLU())
    wrap_scale_resilient(conv_net, mode="w4a8g8", warn=False)
    assert isinstance(conv_net[0], ScaleResilientConv2d)

    enc = enc.to(dtype)
    conv_net = conv_net.to(dtype)
    params = list(enc.parameters()) + list(conv_net.parameters())
    opt = LuminaVL1Experimental(params, lr=1e-3, state_mode="mix_fp8_fp4", warn=False)

    x_seq = torch.randn(2, 8, 32, dtype=dtype)
    x_img = torch.randn(2, 3, 8, 8, dtype=dtype)
    loss = enc(x_seq).pow(2).mean() + conv_net(x_img).pow(2).mean()
    assert torch.isfinite(loss)
    loss.backward()
    opt.step()
    assert all(torch.isfinite(p).all() for p in params)


def test_zipnn_bf16_lossless_all_bit_patterns_and_security_bounds() -> None:
    # All 65,536 possible BF16 bit patterns (including -0.0, subnormals, Inf, NaN payloads).
    all_u16 = torch.arange(65536, dtype=torch.int32).to(torch.uint16)
    all_bf16 = all_u16.view(torch.bfloat16).reshape(256, 256)
    payload = compress_bf16_lossless(all_bf16, warn=False)
    decoded = decompress_bf16_lossless(payload)
    assert decoded.shape == all_bf16.shape
    assert torch.equal(decoded.view(torch.uint16), all_u16.reshape(256, 256))

    # Realistic Gaussian BF16 weights must compress meaningfully.
    torch.manual_seed(61)
    weights = (torch.randn(256, 256) * 0.02).to(torch.bfloat16)
    w_payload = compress_bf16_lossless(weights, warn=False)
    assert len(w_payload) < weights.numel() * 2 * 0.75
    w_dec = decompress_bf16_lossless(w_payload)
    assert torch.equal(w_dec.view(torch.uint16), weights.view(torch.uint16))

    # Anti-zip-bomb & corruption guards must reject before allocating.
    with pytest.raises(ValueError, match="exceeds max_output_bytes"):
        decompress_bf16_lossless(w_payload, max_output_bytes=1024)
    with pytest.raises(ValueError, match="Truncated"):
        decompress_bf16_lossless(b"LMZ1")
    with pytest.raises(ValueError, match="Corrupted"):
        decompress_bf16_lossless(w_payload + b"\x00")

    # Shared LMZ1 RLE codec (Rust-compatible codec=0) must be bit-exact across all 65,536 patterns.
    rle_payload = compress_bf16_lossless(all_bf16, codec="rle", warn=False)
    rle_dec = decompress_bf16_lossless(rle_payload)
    assert rle_dec.shape == all_bf16.shape
    assert torch.equal(rle_dec.view(torch.uint16), all_u16.reshape(256, 256))


def test_fp4_2d_exact_transposition_invariance_and_training() -> None:
    torch.manual_seed(71)
    w = torch.randn(77, 113)
    w[:10, :] *= 200.0
    q_w = quantize_fp4_2d_block(w, block_size=32)
    q_wt = quantize_fp4_2d_block(w.T, block_size=32)
    assert float((q_w.T - q_wt).abs().max().item()) == 0.0

    layer = FP4TranspositionInvariantLinear(32, 24, block_size=32, warn=False)
    x = torch.randn(4, 32, requires_grad=True)
    y = layer(x)
    assert torch.isfinite(y).all()
    y.pow(2).mean().backward()
    assert x.grad is not None and torch.isfinite(x.grad).all()
    assert layer.weight.grad is not None and torch.isfinite(layer.weight.grad).all()


def test_tmac_2bit_0mul_exact_parity_across_prime_shapes() -> None:
    torch.manual_seed(91)
    for in_f, out_f in [(13, 37), (64, 128)]:
        lin = nn.Linear(in_f, out_f)
        tmac = TMac2BitLinear.from_float(lin, warn=False)
        x = torch.randn(4, in_f)
        y_tmac = tmac(x)
        y_ref = torch.nn.functional.linear(x, tmac.dequantize_weight(), tmac.bias)
        assert float((y_tmac - y_ref).abs().max().item()) < 1e-4


def test_scale_resilient_backward_preserves_non_spike_channels_under_outlier() -> None:
    """Decoupled per-column backward scaling must prevent a 200x spike from zeroing peer channels."""
    torch.manual_seed(109)
    base = nn.Linear(32, 32, bias=False)
    wrapped = ScaleResilientLinear(base, mode="w4a4g8", smooth_diag=True, use_hadamard=True, warn=False)
    x = torch.randn(16, 32, requires_grad=True)
    with torch.no_grad():
        x_spiked = x.clone()
        x_spiked[:, 0] *= 200.0
    x_spiked.requires_grad_(True)

    y = wrapped(x_spiked)
    dy = torch.randn_like(y)
    y.backward(dy)

    dw_ref = dy.transpose(0, 1) @ x_spiked.detach()
    assert wrapped.weight.grad is not None
    # Non-spike columns (1..31) must stay close to reference instead of collapsing to zero.
    non_spike_err = (wrapped.weight.grad[:, 1:] - dw_ref[:, 1:]).norm() / (dw_ref[:, 1:].norm() + 1e-12)
    assert non_spike_err.item() < 0.25, f"Non-spike dW channels degraded: {non_spike_err.item():.4f}"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA GPU required for Triton H16 parity check")
def test_cuda_triton_h16_matches_cpu_reference() -> None:
    torch.manual_seed(127)
    x_cpu = torch.randn(12, 64, dtype=torch.float32, requires_grad=True)
    x_gpu = x_cpu.detach().clone().cuda().requires_grad_(True)
    y_cpu = hadamard_transform(x_cpu, block_size=16)
    y_gpu = hadamard_transform(x_gpu, block_size=16)
    assert torch.allclose(y_cpu, y_gpu.cpu(), atol=1e-5, rtol=1e-5)

    dy = torch.randn_like(y_cpu)
    y_cpu.backward(dy)
    y_gpu.backward(dy.cuda())
    assert x_cpu.grad is not None and x_gpu.grad is not None
    assert torch.allclose(x_cpu.grad, x_gpu.grad.cpu(), atol=1e-5, rtol=1e-5)


def test_precision_wrapper_auto_unwrap_and_optimizer_auto_mode() -> None:
    torch.manual_seed(131)
    net = nn.Sequential(nn.Linear(32, 32), nn.ReLU(), nn.Linear(32, 16))
    orig_l0, orig_l2 = net[0], net[2]
    wrapped = PrecisionWrapper(net, mode="auto", warn=False)
    assert wrapped.resolved_mode == "fp16_e8m0"  # CPU host resolves to fp16_e8m0
    assert isinstance(net[0], ScaleResilientLinear)
    assert isinstance(net[2], ScaleResilientLinear)

    opt = LuminaVL1Experimental(wrapped.parameters(), lr=1e-2, warn=False)
    assert opt.resolved_state_mode == "mix_fp8_fp4"

    before = orig_l0.weight.detach().clone()
    x = torch.randn(4, 32)
    loss = wrapped(x).pow(2).mean()
    loss.backward()
    opt.step()
    assert not torch.equal(before, orig_l0.weight.detach())

    restored = wrapped.unwrap()
    assert restored is net
    assert net[0] is orig_l0 and net[2] is orig_l2

    # Single-layer wrapping and unwrap also work directly.
    single = nn.Linear(16, 16)
    w_single = PrecisionWrapper(single, mode="auto", warn=False)
    assert isinstance(w_single.module, ScaleResilientLinear)
    assert w_single.unwrap() is single
    assert unwrap_scale_resilient(single) is single


def test_precision_wrapper_fp16_anti_nan_without_grad_scaler() -> None:
    """FP16 (model.half()) wrapped with mode='fp16_e8m0' must stay finite under spikes without GradScaler."""
    torch.manual_seed(137)
    base = nn.Sequential(nn.Linear(32, 32), nn.ReLU(), nn.Linear(32, 32)).half()
    wrapped = PrecisionWrapper(base, mode="fp16_e8m0", warn=False)
    opt = LuminaVL1Experimental(wrapped.parameters(), lr=5e-3, warn=False)

    # Large spikes + tiny signals that overflow or underflow raw FP16 training.
    for scale in (1e-4, 500.0, 2000.0):
        opt.zero_grad()
        x = (torch.randn(8, 32) * scale).clamp(-60000.0, 60000.0).half().requires_grad_(True)
        y = wrapped(x)
        assert y.dtype == torch.float16
        assert torch.isfinite(y).all(), f"Non-finite FP16 output at scale={scale}"
        loss = (y.float() / max(scale, 1.0)).pow(2).mean()
        loss.backward()
        assert x.grad is not None and torch.isfinite(x.grad).all()
        assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in wrapped.parameters())
        opt.step()
        assert all(torch.isfinite(p).all() for p in wrapped.parameters())

    # Conv2d FP16 path also stays finite without GradScaler.
    conv_net = nn.Sequential(nn.Conv2d(4, 8, kernel_size=3, padding=1), nn.ReLU()).half()
    w_conv = PrecisionWrapper(conv_net, mode="fp16_e8m0", warn=False)
    img = (torch.randn(2, 4, 8, 8) * 500.0).half().requires_grad_(True)
    out_img = w_conv(img)
    assert out_img.dtype == torch.float16 and torch.isfinite(out_img).all()
    (out_img.float() / 500.0).pow(2).mean().backward()
    assert img.grad is not None and torch.isfinite(img.grad).all()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in w_conv.parameters())


@pytest.mark.parametrize("param_dtype", [torch.float32, torch.bfloat16, torch.float16])
@pytest.mark.parametrize("input_dtype", [torch.float32, torch.bfloat16, torch.float16])
def test_precision_wrapper_inherits_param_and_input_dtypes(
    param_dtype: torch.dtype,
    input_dtype: torch.dtype,
) -> None:
    """PrecisionWrapper must never alter parameter dtypes and must match grad dtypes to each tensor."""
    torch.manual_seed(149)
    lin = nn.Linear(32, 16, bias=True).to(param_dtype)
    wrapped = PrecisionWrapper(lin, mode="fp16_e8m0", warn=False)
    assert lin.weight.dtype == param_dtype
    assert lin.bias is not None and lin.bias.dtype == param_dtype

    x = torch.randn(4, 32, dtype=input_dtype, requires_grad=True)
    y = wrapped(x)
    assert y.dtype == input_dtype
    y.float().pow(2).mean().backward()
    assert x.grad is not None and x.grad.dtype == input_dtype
    assert lin.weight.grad is not None and lin.weight.grad.dtype == param_dtype
    assert lin.bias.grad is not None and lin.bias.grad.dtype == param_dtype


def test_scale_resilient_linear_buffers_inherit_linear_device() -> None:
    """ScaleResilientLinear EMA buffers must be created on the wrapped linear's device."""
    dev = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")
    lin = nn.Linear(32, 16, bias=True, device=dev, dtype=torch.bfloat16)
    wrapped = PrecisionWrapper(lin, mode="auto", warn=False)
    assert isinstance(wrapped.module, ScaleResilientLinear)
    assert wrapped.module._act_ema.device == lin.weight.device
    assert wrapped.module._ema_ready.device == lin.weight.device
    x = torch.randn(4, 32, device=dev, dtype=torch.bfloat16, requires_grad=True)
    y = wrapped(x)
    assert y.device == lin.weight.device and torch.isfinite(y).all()
    y.float().pow(2).mean().backward()
    assert x.grad is not None and torch.isfinite(x.grad).all()


def test_precision_wrapper_fp16_e8m0_conv2d_and_linear_ema_parity() -> None:
    """Verify Conv2d FP16 E8M0 parity (groups and string padding) and zero-sync Linear NaN EMA handling."""
    torch.manual_seed(157)
    # 1. Grouped Conv2d FP16 E8M0 parity (forward + backward dX, dW, dB)
    conv_ref = nn.Conv2d(4, 8, kernel_size=3, padding=1, groups=2, bias=True)
    conv_wrap = PrecisionWrapper(
        nn.Conv2d(4, 8, kernel_size=3, padding=1, groups=2, bias=True),
        mode="fp16_e8m0",
        warn=False,
    )
    with torch.no_grad():
        conv_wrap.module.weight.copy_(conv_ref.weight)
        assert conv_wrap.module.bias is not None and conv_ref.bias is not None
        conv_wrap.module.bias.copy_(conv_ref.bias)

    x_ref = torch.randn(2, 4, 8, 8, requires_grad=True)
    x_wrap = x_ref.detach().clone().requires_grad_(True)
    y_ref = conv_ref(x_ref)
    y_wrap = conv_wrap(x_wrap)
    assert torch.allclose(y_wrap, y_ref, atol=2e-2, rtol=2e-2)
    y_ref.pow(2).mean().backward()
    y_wrap.pow(2).mean().backward()
    assert x_wrap.grad is not None and x_ref.grad is not None
    assert torch.allclose(x_wrap.grad, x_ref.grad, atol=2e-2, rtol=2e-2)
    assert conv_wrap.module.weight.grad is not None and conv_ref.weight.grad is not None
    assert torch.allclose(conv_wrap.module.weight.grad, conv_ref.weight.grad, atol=2e-2, rtol=2e-2)
    assert conv_wrap.module.bias is not None and conv_ref.bias is not None
    assert conv_wrap.module.bias.grad is not None and conv_ref.bias.grad is not None
    assert torch.allclose(conv_wrap.module.bias.grad, conv_ref.bias.grad, atol=2e-2, rtol=2e-2)

    # 2. String padding="same", 3D unbatched input, and non-zero padding_mode match nn.Conv2d behavior
    conv_same = PrecisionWrapper(nn.Conv2d(4, 8, kernel_size=3, padding="same"), mode="fp16_e8m0", warn=False)
    out_same = conv_same(torch.randn(2, 4, 8, 8))
    assert out_same.shape == (2, 8, 8, 8) and torch.isfinite(out_same).all()

    for use_bias in (False, True):
        c3d = PrecisionWrapper(nn.Conv2d(4, 8, kernel_size=3, padding=1, bias=use_bias), mode="fp16_e8m0", warn=False)
        x3d = torch.randn(4, 8, 8, requires_grad=True)
        y3d = c3d(x3d)
        assert y3d.shape == (8, 8, 8) and torch.isfinite(y3d).all()
        y3d.pow(2).mean().backward()
        assert x3d.grad is not None and x3d.grad.shape == (4, 8, 8) and torch.isfinite(x3d.grad).all()

    for pad_mode in ("reflect", "replicate", "circular"):
        c_raw = nn.Conv2d(4, 8, kernel_size=3, padding=1, padding_mode=pad_mode)
        c_wrap = PrecisionWrapper(
            nn.Conv2d(4, 8, kernel_size=3, padding=1, padding_mode=pad_mode),
            mode="fp16_e8m0",
            warn=False,
        )
        with torch.no_grad():
            c_wrap.module.weight.copy_(c_raw.weight)
            assert c_wrap.module.bias is not None and c_raw.bias is not None
            c_wrap.module.bias.copy_(c_raw.bias)
        xp = torch.randn(2, 4, 8, 8)
        assert torch.allclose(c_wrap(xp), c_raw(xp), atol=2e-2, rtol=2e-2)

    # 3. Large k_dim headroom shift stays finite in FP16 scaling without clipping exp at 16
    from luminamoon.experimental.nn.precision_wrapper import _scale_tensor_to_fp16

    big_fp16 = torch.full((4, 4), 65504.0, dtype=torch.float16)
    scaled_big, s_big = _scale_tensor_to_fp16(big_fp16, k_dim=262144)
    assert float(s_big.item()) >= 262144.0
    assert float(scaled_big.abs().max().item()) <= 0.25 + 1e-3

    # 4. Zero-sync EMA smooth_scale keeps EMA intact on NaN batches
    lin_w8 = ScaleResilientLinear(nn.Linear(32, 16), mode="w8a8g8", smooth_diag=True, warn=False)
    lin_w8.train()
    _ = lin_w8(torch.randn(4, 32))
    ema_before = lin_w8._act_ema.clone()
    x_nan = torch.randn(4, 32)
    x_nan[0, 0] = float("nan")
    _ = lin_w8(x_nan)
    assert torch.equal(lin_w8._act_ema, ema_before)


def test_experimental_files_respect_line_budget() -> None:
    exp_root = Path(__file__).resolve().parents[1] / "python" / "luminamoon" / "experimental"
    for py_file in sorted(exp_root.rglob("*.py")):
        lines = len(py_file.read_text(encoding="utf-8").splitlines())
        limit = 600 if py_file.name == "kernels.py" else 450
        assert lines <= limit, f"{py_file.relative_to(exp_root)} has {lines} lines (limit {limit})"

    tests_root = Path(__file__).resolve().parent
    for test_file in sorted(tests_root.glob("test_experimental_*_v2.py")):
        lines = len(test_file.read_text(encoding="utf-8").splitlines())
        assert lines <= 650, f"{test_file.name} has {lines} lines (limit 650)"
