from __future__ import annotations

import math
from typing import TYPE_CHECKING, Any

from ._ffi import (
    fused_cutmix_cpu as _rust_cutmix_cpu,
    fused_mixup_cpu as _rust_mixup_cpu,
)

if TYPE_CHECKING:
    import torch

try:
    import triton
    import triton.language as tl

    _TRITON_AVAILABLE = True
except Exception:
    triton = None  # type: ignore[assignment]
    tl = None  # type: ignore[assignment]
    _TRITON_AVAILABLE = False


if TYPE_CHECKING:
    _fused_mixup_kernel: Any = None
    _fused_cutmix_kernel: Any = None
elif _TRITON_AVAILABLE:

    @triton.jit(do_not_specialize=("total_elems", "sample_stride", "B"))
    def _fused_mixup_kernel(
        x_ptr,
        out_ptr,
        B,
        total_elems,
        sample_stride,
        lam,
        one_minus_lam,
        BLOCK_SIZE: tl.constexpr,
    ):
        pid_b = tl.program_id(0)
        pid_x = tl.program_id(1)
        offs = pid_x * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
        mask = offs < sample_stride

        pb = (B - 1) - pid_b
        base_a = pid_b.to(tl.int64) * sample_stride + offs
        base_b = pb.to(tl.int64) * sample_stride + offs
        va = tl.load(x_ptr + base_a, mask=mask, other=0.0).to(tl.float32)
        vb = tl.load(x_ptr + base_b, mask=mask, other=0.0).to(tl.float32)
        tl.store(out_ptr + base_a, va * lam + vb * one_minus_lam, mask=mask)

    @triton.jit(do_not_specialize=("B", "C", "H", "W", "y1", "y2", "x1", "x2"))
    def _fused_cutmix_kernel(
        x_ptr,
        out_ptr,
        B,
        C,
        H,
        W,
        s_b,
        s_c,
        s_h,
        s_w,
        y1,
        y2,
        x1,
        x2,
        IS_NHWC: tl.constexpr,
        BLOCK_SIZE: tl.constexpr,
    ):
        # 2D grid: (B * H, cdiv(W * C, BLOCK_SIZE)) for NHWC or (B * C * H, cdiv(W, BLOCK_SIZE)) for NCHW.
        pid_row = tl.program_id(0)
        pid_col = tl.program_id(1)
        col = pid_col * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)

        if IS_NHWC:
            row_len = W * C
            mask = col < row_len
            b = pid_row // H
            y = pid_row - b * H
            x = col // C
            c = col - x * C
            pb = (B - 1) - b
            in_box = (y >= y1) & (y < y2) & (x >= x1) & (x < x2)
            src_b = tl.where(in_box, pb, b)
            dst_off = b.to(tl.int64) * s_b + y.to(tl.int64) * s_h + col
            src_off = src_b.to(tl.int64) * s_b + y.to(tl.int64) * s_h + col
            val = tl.load(x_ptr + src_off, mask=mask, other=0.0)
            tl.store(out_ptr + dst_off, val, mask=mask)
        else:
            mask = col < W
            ch = C * H
            b = pid_row // ch
            rem = pid_row - b * ch
            c = rem // H
            y = rem - c * H
            pb = (B - 1) - b
            in_y = (y >= y1) & (y < y2)
            in_box = in_y & (col >= x1) & (col < x2)
            src_b = tl.where(in_box, pb, b)
            row_off = c.to(tl.int64) * s_c + y.to(tl.int64) * s_h + col
            dst_off = b.to(tl.int64) * s_b + row_off
            src_off = src_b.to(tl.int64) * s_b + row_off
            val = tl.load(x_ptr + src_off, mask=mask, other=0.0)
            tl.store(out_ptr + dst_off, val, mask=mask)


def _sample_beta(alpha: float, generator: Any | None) -> float:
    import torch

    gamma_fn = getattr(torch, "_standard_gamma")
    g1 = gamma_fn(torch.tensor(float(alpha), dtype=torch.float64), generator=generator)
    g2 = gamma_fn(torch.tensor(float(alpha), dtype=torch.float64), generator=generator)
    denom = float(g1 + g2)
    return float(g1) / denom if denom > 0.0 else 0.5


def _smooth_one_hot(labels: torch.Tensor, num_classes: int, label_smoothing: float) -> torch.Tensor:
    import torch

    if labels.ndim == 2:
        if labels.shape[1] != num_classes:
            raise ValueError(f"Soft labels dim {labels.shape[1]} != num_classes {num_classes}")
        return labels.to(torch.float32)
    if labels.ndim != 1:
        raise ValueError(f"Expected 1D class indices or 2D soft labels, got shape {tuple(labels.shape)}")
    off = float(label_smoothing) / float(num_classes)
    on = 1.0 - float(label_smoothing) + off
    out = torch.full((labels.shape[0], num_classes), off, dtype=torch.float32, device=labels.device)
    out.scatter_(1, labels.to(torch.long).unsqueeze(1), on)
    return out


def fused_mixup_cutmix(
    images: torch.Tensor,
    labels: torch.Tensor,
    *,
    num_classes: int,
    mixup_alpha: float = 0.8,
    cutmix_alpha: float = 1.0,
    prob: float = 1.0,
    switch_prob: float = 0.5,
    label_smoothing: float = 0.1,
    generator: Any | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Single-pass GPU Triton / CPU fused Mixup & CutMix with label smoothing."""
    import torch

    if images.ndim != 4:
        raise ValueError(f"Expected 4D image batch [B, C, H, W], got shape {tuple(images.shape)}")
    B, C, H, W = (int(images.shape[0]), int(images.shape[1]), int(images.shape[2]), int(images.shape[3]))
    if labels.shape[0] != B:
        raise ValueError(f"labels batch size {labels.shape[0]} != images batch size {B}")
    if num_classes <= 0:
        raise ValueError("num_classes must be > 0")
    if not (0.0 <= label_smoothing < 1.0):
        raise ValueError("label_smoothing must be in [0.0, 1.0)")

    targets = _smooth_one_hot(labels, num_classes, label_smoothing)

    use_mixup = mixup_alpha > 0.0
    use_cutmix = cutmix_alpha > 0.0
    if B < 2 or prob <= 0.0 or (not use_mixup and not use_cutmix):
        return images, targets

    draw_prob = float(torch.rand((), generator=generator).item())
    if draw_prob >= prob:
        return images, targets

    if use_mixup and use_cutmix:
        do_cutmix = float(torch.rand((), generator=generator).item()) < switch_prob
    else:
        do_cutmix = use_cutmix

    targets_b = targets.flip(0)

    if do_cutmix:
        lam_raw = _sample_beta(cutmix_alpha, generator)
        cut_ratio = math.sqrt(max(0.0, 1.0 - lam_raw))
        cut_h = int(H * cut_ratio)
        cut_w = int(W * cut_ratio)
        cy = int(torch.randint(0, H, (), generator=generator).item())
        cx = int(torch.randint(0, W, (), generator=generator).item())
        y1 = max(0, cy - cut_h // 2)
        y2 = min(H, cy + cut_h // 2)
        x1 = max(0, cx - cut_w // 2)
        x2 = min(W, cx + cut_w // 2)
        lam = 1.0 - ((y2 - y1) * (x2 - x1)) / float(H * W)
        mixed_targets = targets * lam + targets_b * (1.0 - lam)

        if y1 >= y2 or x1 >= x2:
            return images, mixed_targets

        is_nhwc = images.is_contiguous(memory_format=torch.channels_last)
        use_triton = (
            _TRITON_AVAILABLE
            and images.is_cuda
            and (is_nhwc or images.is_contiguous())
            and images.dtype in (torch.float32, torch.float16, torch.bfloat16)
        )
        if use_triton:
            out = torch.empty_like(images)
            s_b, s_c, s_h, s_w = images.stride()
            if is_nhwc:
                block_size = 256 if (W * C) <= 1024 else 512
                grid = (B * H, triton.cdiv(W * C, block_size))
            else:
                block_size = 256 if W <= 512 else 512
                grid = (B * C * H, triton.cdiv(W, block_size))
            _fused_cutmix_kernel[grid](
                images, out, B, C, H, W, s_b, s_c, s_h, s_w,
                y1, y2, x1, x2, IS_NHWC=is_nhwc, BLOCK_SIZE=block_size, num_warps=4,
            )
            return out, mixed_targets

        if (
            _rust_cutmix_cpu is not None
            and images.device.type == "cpu"
            and (is_nhwc or images.is_contiguous())
        ):
            out = torch.empty_like(images)
            _rust_cutmix_cpu(
                images.data_ptr(), out.data_ptr(), images.numel() * images.element_size(),
                B, C, H, W, y1, y2, x1, x2, is_nhwc, images.element_size(),
            )
            return out, mixed_targets

        out = images.clone()
        out[:, :, y1:y2, x1:x2] = images.flip(0)[:, :, y1:y2, x1:x2]
        return out, mixed_targets

    lam = _sample_beta(mixup_alpha, generator)
    mixed_targets = targets * lam + targets_b * (1.0 - lam)
    is_nhwc = images.is_contiguous(memory_format=torch.channels_last)
    use_triton = (
        _TRITON_AVAILABLE
        and images.is_cuda
        and (is_nhwc or images.is_contiguous())
        and images.dtype in (torch.float32, torch.float16, torch.bfloat16)
    )
    if use_triton:
        out = torch.empty_like(images)
        sample_stride = C * H * W
        block_size = 1024
        grid = (B, triton.cdiv(sample_stride, block_size))
        _fused_mixup_kernel[grid](
            images, out, B, images.numel(), sample_stride,
            float(lam), float(1.0 - lam), BLOCK_SIZE=block_size, num_warps=8,
        )
        return out, mixed_targets

    if (
        _rust_mixup_cpu is not None
        and images.device.type == "cpu"
        and (is_nhwc or images.is_contiguous())
        and images.dtype in (torch.float32, torch.bfloat16)
    ):
        out = torch.empty_like(images)
        dtype_code = 0 if images.dtype == torch.float32 else 1
        _rust_mixup_cpu(
            images.data_ptr(), out.data_ptr(), images.numel() * images.element_size(),
            B, C * H * W, float(lam), dtype_code,
        )
        return out, mixed_targets

    out = images.to(torch.float32) * lam + images.flip(0).to(torch.float32) * (1.0 - lam)
    return out.to(images.dtype), mixed_targets


__all__ = ["fused_mixup_cutmix"]
