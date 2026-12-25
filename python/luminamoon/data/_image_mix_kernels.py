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

    @triton.jit
    def _fused_mixup_kernel(
        x_ptr,
        out_ptr,
        perm_ptr,
        total_elems,
        sample_stride,
        lam,
        one_minus_lam,
        BLOCK_SIZE: tl.constexpr,
    ):
        pid = tl.program_id(0)
        idx = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
        mask = idx < total_elems

        b = idx // sample_stride
        within = idx - b * sample_stride
        pb = tl.load(perm_ptr + b, mask=mask, other=0)

        va = tl.load(x_ptr + idx, mask=mask, other=0.0).to(tl.float32)
        vb = tl.load(x_ptr + pb * sample_stride + within, mask=mask, other=0.0).to(tl.float32)
        out = va * lam + vb * one_minus_lam
        tl.store(out_ptr + idx, out, mask=mask)

    @triton.jit
    def _fused_cutmix_kernel(
        x_ptr,
        out_ptr,
        perm_ptr,
        total_elems,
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
        pid = tl.program_id(0)
        idx = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
        mask = idx < total_elems

        if IS_NHWC:
            hwc = H * W * C
            b = idx // hwc
            rem = idx - b * hwc
            wc = W * C
            y = rem // wc
            rem2 = rem - y * wc
            x = rem2 // C
            c = rem2 - x * C
        else:
            chw = C * H * W
            b = idx // chw
            rem = idx - b * chw
            hw = H * W
            c = rem // hw
            rem2 = rem - c * hw
            y = rem2 // W
            x = rem2 - y * W

        pb = tl.load(perm_ptr + b, mask=mask, other=0)
        in_box = (y >= y1) & (y < y2) & (x >= x1) & (x < x2)
        src_b = tl.where(in_box, pb, b)
        src_off = src_b * s_b + c * s_c + y * s_h + x * s_w
        dst_off = b * s_b + c * s_c + y * s_h + x * s_w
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
    num_classes: int,
    *,
    mixup_alpha: float = 0.8,
    cutmix_alpha: float = 1.0,
    prob: float = 1.0,
    switch_prob: float = 0.5,
    label_smoothing: float = 0.1,
    generator: Any | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fused single-pass GPU Triton (or PyTorch CPU) MixUp / CutMix with soft-label smoothing.

    Supports both `NCHW` and `channels_last` (`NHWC`) 4D tensors (`bf16`/`fp16`/`fp32`)
    without allocating intermediate rolled or mask tensors on GPU.
    """
    import torch

    if images.ndim != 4:
        raise ValueError(f"Expected 4D image tensor [B, C, H, W], got shape {tuple(images.shape)}")
    if num_classes <= 0:
        raise ValueError("num_classes must be positive")
    if not (0.0 <= label_smoothing < 1.0):
        raise ValueError("label_smoothing must be in [0.0, 1.0)")

    B, C, H, W = images.shape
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

    perm = torch.arange(B - 1, -1, -1, device=images.device, dtype=torch.int64)
    targets_b = targets.index_select(0, perm)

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
            total_elems = images.numel()
            block_size = 512
            grid = (triton.cdiv(total_elems, block_size),)
            _fused_cutmix_kernel[grid](
                images,
                out,
                perm,
                total_elems,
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
                IS_NHWC=is_nhwc,
                BLOCK_SIZE=block_size,
            )
            return out, mixed_targets

        if (
            _rust_cutmix_cpu is not None
            and not images.is_cuda
            and (is_nhwc or images.is_contiguous())
        ):
            out = torch.empty_like(images)
            _rust_cutmix_cpu(
                images.data_ptr(),
                out.data_ptr(),
                images.numel() * images.element_size(),
                B,
                C,
                H,
                W,
                y1,
                y2,
                x1,
                x2,
                is_nhwc,
                images.element_size(),
            )
            return out, mixed_targets

        out = images.clone()
        out[:, :, y1:y2, x1:x2] = images.index_select(0, perm)[:, :, y1:y2, x1:x2]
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
        total_elems = images.numel()
        sample_stride = C * H * W
        block_size = 512
        grid = (triton.cdiv(total_elems, block_size),)
        _fused_mixup_kernel[grid](
            images,
            out,
            perm,
            total_elems,
            sample_stride,
            lam,
            1.0 - lam,
            BLOCK_SIZE=block_size,
        )
        return out, mixed_targets

    if (
        _rust_mixup_cpu is not None
        and not images.is_cuda
        and (is_nhwc or images.is_contiguous())
        and images.dtype in (torch.float32, torch.bfloat16)
    ):
        out = torch.empty_like(images)
        dtype_code = 0 if images.dtype == torch.float32 else 1
        _rust_mixup_cpu(
            images.data_ptr(),
            out.data_ptr(),
            images.numel() * images.element_size(),
            B,
            C * H * W,
            float(lam),
            dtype_code,
        )
        return out, mixed_targets

    out = (images.to(torch.float32) * lam + images.index_select(0, perm).to(torch.float32) * (1.0 - lam)).to(
        images.dtype
    )
    return out, mixed_targets


__all__ = ["fused_mixup_cutmix"]
