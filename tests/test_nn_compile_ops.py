from __future__ import annotations

import pytest
import torch
import torch.nn as nn

from luminamoon.nn import DynamicRaTanh, RaBatchNorm2d, RaGELU, RaNorm, ra_attention, ra_softmax
from luminamoon.nn._compile_ops import HAS_COMPILE_CUSTOM_OPS
from luminamoon.nn.kernels._attn_hybrid import should_use_hybrid_ra_attention
from luminamoon.nn.kernels._vision_bn_nhwc import _is_channels_last_4d


def test_compile_custom_ops_registered_and_fake_shapes() -> None:
    if not HAS_COMPILE_CUSTOM_OPS:
        pytest.skip("torch.library.triton_op or Triton not available")

    assert hasattr(torch.ops.luminamoon, "ra_batch_norm2d_fwd")
    assert hasattr(torch.ops.luminamoon, "ra_batch_norm2d_bwd")
    assert hasattr(torch.ops.luminamoon, "ra_norm_fwd")
    assert hasattr(torch.ops.luminamoon, "ra_norm_bwd")

    from torch._subclasses.fake_tensor import FakeTensorMode

    with FakeTensorMode():
        x_nchw = torch.empty((2, 16, 8, 8), dtype=torch.float32)
        w = torch.ones((16,), dtype=torch.float32)
        b = torch.zeros((16,), dtype=torch.float32)
        rm = torch.zeros((16,), dtype=torch.float32)
        rmad = torch.ones((16,), dtype=torch.float32)
        y, mean_f32, mad_f32, inv_d_f32 = torch.ops.luminamoon.ra_batch_norm2d_fwd(
            x_nchw, w, b, rm, rmad, True, 1e-5
        )
        assert y.shape == x_nchw.shape and y.dtype == x_nchw.dtype
        assert mean_f32.shape == (16,) and mad_f32.shape == (16,) and inv_d_f32.shape == (16,)

        x_nhwc = x_nchw.to(memory_format=torch.channels_last)
        y_nhwc, _, _, _ = torch.ops.luminamoon.ra_batch_norm2d_fwd(
            x_nhwc, w, b, rm, rmad, True, 1e-5
        )
        assert y_nhwc.is_contiguous(memory_format=torch.channels_last)

        x_norm = torch.empty((4, 32), dtype=torch.float32)
        y_norm, inv_d = torch.ops.luminamoon.ra_norm_fwd(x_norm, torch.ones(32), None, 1e-6)
        assert y_norm.shape == x_norm.shape and inv_d.shape == (4,)

        xq = torch.empty((2, 4, 16, 64), dtype=torch.float16)
        xk = torch.empty((2, 2, 16, 64), dtype=torch.float16)
        trig = torch.empty((16, 16), dtype=torch.float32)
        yq = torch.ops.luminamoon.qrope_fwd(xq, trig, trig, trig, trig, 1.0)
        assert yq.shape == xq.shape and yq.dtype == xq.dtype
        oq, ok = torch.ops.luminamoon.qrope_qk_fwd(xq, xk, trig, trig, trig, trig, 1.0)
        assert oq.shape == xq.shape and ok.shape == xk.shape


def test_is_channels_last_4d_helper() -> None:
    x = torch.randn(2, 16, 8, 8)
    assert not _is_channels_last_4d(x)
    x_cl = x.to(memory_format=torch.channels_last)
    assert _is_channels_last_4d(x_cl)
    # 1x1 spatial tensors are simultaneously NCHW and NHWC contiguous; keep on NCHW path.
    assert not _is_channels_last_4d(torch.randn(2, 16, 1, 1).to(memory_format=torch.channels_last))


@pytest.mark.skipif(
    not (torch.cuda.is_available() and HAS_COMPILE_CUSTOM_OPS),
    reason="Requires CUDA + Triton + torch.library.triton_op",
)
@pytest.mark.parametrize("dtype", [torch.float32, torch.float16])
@pytest.mark.parametrize("channels_last", [False, True])
def test_cuda_ra_batch_norm2d_nhwc_and_fullgraph_compile_parity(
    dtype: torch.dtype,
    channels_last: bool,
) -> None:
    torch.manual_seed(42)
    B, C, H, W = 8, 64, 16, 16
    x_ref = torch.randn(B, C, H, W, device="cuda", dtype=dtype, requires_grad=True)
    x_cmp = x_ref.detach().clone()
    if channels_last:
        x_cmp = x_cmp.to(memory_format=torch.channels_last)
    x_cmp.requires_grad_(True)

    bn_ref = RaBatchNorm2d(C, eps=1e-5, momentum=0.1).to(device="cuda", dtype=dtype)
    bn_cmp = RaBatchNorm2d(C, eps=1e-5, momentum=0.1).to(device="cuda", dtype=dtype)
    bn_cmp.load_state_dict(bn_ref.state_dict())

    # Eager Triton reference
    y_ref = bn_ref(x_ref)
    gy = torch.randn_like(y_ref)
    y_ref.backward(gy)

    # Compiled fullgraph=True (with NHWC when channels_last=True)
    compiled_bn = torch.compile(bn_cmp, fullgraph=True)
    y_cmp = compiled_bn(x_cmp)
    if channels_last:
        assert y_cmp.is_contiguous(memory_format=torch.channels_last)
    gy_cmp = gy.to(memory_format=torch.channels_last) if channels_last else gy
    y_cmp.backward(gy_cmp)

    atol = 1e-4 if dtype == torch.float32 else 2e-2
    rtol = 1e-4 if dtype == torch.float32 else 2e-2
    torch.testing.assert_close(y_cmp.contiguous(), y_ref, atol=atol, rtol=rtol)
    torch.testing.assert_close(x_cmp.grad.contiguous(), x_ref.grad, atol=atol, rtol=rtol)
    torch.testing.assert_close(bn_cmp.weight.grad, bn_ref.weight.grad, atol=atol, rtol=rtol)
    torch.testing.assert_close(bn_cmp.bias.grad, bn_ref.bias.grad, atol=atol, rtol=rtol)
    torch.testing.assert_close(bn_cmp.running_mean, bn_ref.running_mean, atol=atol, rtol=rtol)
    torch.testing.assert_close(bn_cmp.running_mad, bn_ref.running_mad, atol=atol, rtol=rtol)
    assert int(bn_cmp.num_batches_tracked.item()) == int(bn_ref.num_batches_tracked.item()) == 1


@pytest.mark.skipif(
    not (torch.cuda.is_available() and HAS_COMPILE_CUSTOM_OPS),
    reason="Requires CUDA + Triton + torch.library.triton_op",
)
def test_cuda_conv_bn_gelu_norm_and_exp_hadamard_fullgraph_compile() -> None:
    from luminamoon.experimental.nn import HadamardRaNorm

    torch.manual_seed(7)
    block = nn.Sequential(
        nn.Conv2d(32, 32, kernel_size=3, padding=1, bias=False),
        RaBatchNorm2d(32),
        RaGELU(),
    ).cuda().to(memory_format=torch.channels_last)
    x = torch.randn(4, 32, 16, 16, device="cuda").to(memory_format=torch.channels_last).requires_grad_(True)
    y = torch.compile(block, fullgraph=True)(x)
    assert y.is_contiguous(memory_format=torch.channels_last)
    y.sum().backward()
    assert x.grad is not None and torch.isfinite(x.grad).all()

    norm = RaNorm(64, bias=True).cuda()
    xn = torch.randn(8, 16, 64, device="cuda", requires_grad=True)
    yn = torch.compile(norm, fullgraph=True)(xn)
    yn.sum().backward()
    assert xn.grad is not None and torch.isfinite(xn.grad).all()

    hnorm = HadamardRaNorm(64, block_size=16, warn=False).cuda()
    xh = torch.randn(8, 16, 64, device="cuda", requires_grad=True)
    yh = torch.compile(hnorm, fullgraph=True)(xh)
    yh.sum().backward()
    assert xh.grad is not None and torch.isfinite(xh.grad).all()


@pytest.mark.skipif(
    not (torch.cuda.is_available() and HAS_COMPILE_CUSTOM_OPS),
    reason="Requires CUDA + Triton + torch.library.triton_op",
)
@pytest.mark.parametrize("dtype", [torch.float32, torch.float16])
def test_cuda_dynamic_ra_tanh_erf_hadamard_and_softmax_parity(dtype: torch.dtype) -> None:
    from luminamoon.experimental.nn import DynamicRaErf, HadamardRaNorm

    torch.manual_seed(11)
    atol = 1e-4 if dtype == torch.float32 else 2e-2
    rtol = 1e-4 if dtype == torch.float32 else 2e-2

    for mod_cls, kw in [(DynamicRaTanh, {}), (DynamicRaErf, {"warn": False})]:
        mod_g = mod_cls(96, **kw).to(device="cuda", dtype=dtype)
        mod_c = mod_cls(96, **kw).to(device="cpu", dtype=torch.float32)
        mod_c.load_state_dict({k: v.float().cpu() for k, v in mod_g.state_dict().items()})
        xg = torch.randn(8, 16, 96, device="cuda", dtype=dtype, requires_grad=True)
        gy = torch.randn_like(xg)
        xc = xg.detach().float().cpu().requires_grad_(True)
        yg = torch.compile(mod_g, fullgraph=True)(xg)
        yg.backward(gy)
        yc = mod_c(xc)
        yc.backward(gy.float().cpu())
        torch.testing.assert_close(yg.float().cpu(), yc, atol=atol, rtol=rtol)
        torch.testing.assert_close(xg.grad.float().cpu(), xc.grad, atol=atol, rtol=rtol)

    hrn_g = HadamardRaNorm(96, block_size=16, inverse_transform=True, warn=False).to(device="cuda", dtype=dtype)
    hrn_c = HadamardRaNorm(96, block_size=16, inverse_transform=True, warn=False).to(device="cpu", dtype=torch.float32)
    hrn_c.load_state_dict({k: v.float().cpu() for k, v in hrn_g.state_dict().items()})
    xh = torch.randn(8, 16, 96, device="cuda", dtype=dtype, requires_grad=True)
    gyh = torch.randn_like(xh)
    xhc = xh.detach().float().cpu().requires_grad_(True)
    yh = hrn_g(xh)
    yh.backward(gyh)
    yhc = hrn_c(xhc)
    yhc.backward(gyh.float().cpu())
    torch.testing.assert_close(yh.float().cpu(), yhc, atol=atol, rtol=rtol)
    torch.testing.assert_close(xh.grad.float().cpu(), xhc.grad, atol=atol, rtol=rtol)

    xs = torch.randn(16, 96, device="cuda", dtype=dtype, requires_grad=True)
    gys = torch.randn_like(xs)
    xsc = xs.detach().float().cpu().requires_grad_(True)
    ys = ra_softmax(xs, dim=-1)
    ys.backward(gys)
    ysc = ra_softmax(xsc, dim=-1)
    ysc.backward(gys.float().cpu())
    torch.testing.assert_close(ys.float().cpu(), ysc, atol=atol, rtol=rtol)
    torch.testing.assert_close(xs.grad.float().cpu(), xsc.grad, atol=atol, rtol=rtol)


@pytest.mark.skipif(
    not (torch.cuda.is_available() and HAS_COMPILE_CUSTOM_OPS),
    reason="Requires CUDA + Triton + torch.library.triton_op",
)
@pytest.mark.parametrize("dtype", [torch.float32, torch.float16])
def test_cuda_ra_attention_gqa_doc_ids_and_hybrid_parity(dtype: torch.dtype) -> None:
    torch.manual_seed(19)
    # On sm_80+, Triton tl.dot uses TF32 tensor cores for float32 (~1e-3 fwd, ~6e-3 bwd vs CPU FP32).
    is_sm80_plus = torch.cuda.get_device_capability()[0] >= 8
    atol = (1e-2 if is_sm80_plus else 1e-4) if dtype == torch.float32 else 2e-2
    rtol = (1e-2 if is_sm80_plus else 1e-4) if dtype == torch.float32 else 2e-2
    expected_hybrid = not is_sm80_plus and getattr(torch.version, "hip", None) is None
    assert should_use_hybrid_ra_attention(torch.device("cuda"), 8192, has_decay=False, return_block_mask=False) == expected_hybrid
    assert not should_use_hybrid_ra_attention(torch.device("cuda"), 512, has_decay=True, return_block_mask=False)
    assert not should_use_hybrid_ra_attention(torch.device("cuda"), 512, has_decay=False, return_block_mask=True)

    doc_ids = torch.cat([
        torch.full((2, 100), 1, dtype=torch.int32),
        torch.full((2, 120), 2, dtype=torch.int32),
        torch.zeros((2, 80), dtype=torch.int32),
    ], dim=1)
    qg = torch.randn(2, 8, 300, 64, device="cuda", dtype=dtype, requires_grad=True)
    kg = torch.randn(2, 2, 300, 64, device="cuda", dtype=dtype, requires_grad=True)
    vg = torch.randn(2, 2, 300, 64, device="cuda", dtype=dtype, requires_grad=True)
    gy = torch.randn_like(qg)
    qc, kc, vc = qg.detach().float().cpu().requires_grad_(True), kg.detach().float().cpu().requires_grad_(True), vg.detach().float().cpu().requires_grad_(True)

    yg = ra_attention(qg, kg, vg, is_causal=True, doc_ids=doc_ids.cuda())
    yg.backward(gy)
    yc = ra_attention(qc, kc, vc, is_causal=True, doc_ids=doc_ids)
    yc.backward(gy.float().cpu())

    torch.testing.assert_close(yg.float().cpu(), yc, atol=atol, rtol=rtol)
    torch.testing.assert_close(qg.grad.float().cpu(), qc.grad, atol=atol, rtol=rtol)
    torch.testing.assert_close(kg.grad.float().cpu(), kc.grad, atol=atol, rtol=rtol)
    torch.testing.assert_close(vg.grad.float().cpu(), vc.grad, atol=atol, rtol=rtol)
