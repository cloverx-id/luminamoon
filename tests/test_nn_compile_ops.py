from __future__ import annotations

import pytest
import torch
import torch.nn as nn

from luminamoon.nn import RaBatchNorm2d, RaGELU, RaNorm
from luminamoon.nn._compile_ops import HAS_COMPILE_CUSTOM_OPS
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
