from __future__ import annotations

from typing import TYPE_CHECKING, Any

from ._ffi import fused_image_preprocess_cpu as _rust_image_preprocess_cpu

if TYPE_CHECKING:
    import torch

IMAGENET_MEAN: tuple[float, float, float] = (0.485, 0.456, 0.406)
IMAGENET_STD: tuple[float, float, float] = (0.229, 0.224, 0.225)

try:
    import triton
    import triton.language as tl

    _TRITON_AVAILABLE = True
except Exception:
    triton = None  # type: ignore[assignment]
    tl = None  # type: ignore[assignment]
    _TRITON_AVAILABLE = False


if TYPE_CHECKING:
    _fused_image_preprocess_kernel: Any = None
    _fused_image_preprocess_coalesced_kernel: Any = None
elif _TRITON_AVAILABLE:

    @triton.jit
    def _fused_image_preprocess_coalesced_kernel(
        x_ptr, out_ptr, flip_ptr, H, W, s_b, s_h, s_w, s_c,
        scale0, scale1, scale2, bias0, bias1, bias2,
        HAS_FLIP: tl.constexpr, IS_PATCH: tl.constexpr,
        PATCH_SIZE: tl.constexpr, BLOCK_ELEMS: tl.constexpr,
    ):
        # 2D grid eliminates per-element // hw and // W divisions.
        pid_row = tl.program_id(0)
        pid_col = tl.program_id(1)
        col = pid_col * BLOCK_ELEMS + tl.arange(0, BLOCK_ELEMS)

        if IS_PATCH:
            grid_w = W // PATCH_SIZE
            grid_h = H // PATCH_SIZE
            num_patches = grid_h * grid_w
            patch_dim = PATCH_SIZE * PATCH_SIZE * 3
            mask = col < patch_dim
            b = pid_row // num_patches
            patch_idx = pid_row - b * num_patches
            py = patch_idx // grid_w
            px = patch_idx - py * grid_w
            local_pix = col // 3
            c = col - local_pix * 3
            ly = local_pix // PATCH_SIZE
            lx = local_pix - ly * PATCH_SIZE
            y = py * PATCH_SIZE + ly
            x = px * PATCH_SIZE + lx
            out_off = pid_row.to(tl.int64) * patch_dim + col
        else:
            row_len = W * 3
            mask = col < row_len
            b = pid_row // H
            y = pid_row - b * H
            x = col // 3
            c = col - x * 3
            out_off = pid_row.to(tl.int64) * row_len + col

        scale = tl.where(c == 0, scale0, tl.where(c == 1, scale1, scale2))
        bias = tl.where(c == 0, bias0, tl.where(c == 1, bias1, bias2))

        if HAS_FLIP:
            do_flip = tl.load(flip_ptr + b)
            src_x = tl.where(do_flip != 0, (W - 1) - x, x)
        else:
            src_x = x

        src_off = b.to(tl.int64) * s_b + y.to(tl.int64) * s_h + src_x.to(tl.int64) * s_w + c * s_c
        val = tl.load(x_ptr + src_off, mask=mask, other=0).to(tl.float32) * scale + bias
        tl.store(out_ptr + out_off, val, mask=mask)

    @triton.jit
    def _fused_image_preprocess_kernel(
        x_ptr,
        out_ptr,
        flip_ptr,
        total_pixels,
        H,
        W,
        s_b,
        s_h,
        s_w,
        s_c,
        scale0,
        scale1,
        scale2,
        bias0,
        bias1,
        bias2,
        HAS_FLIP: tl.constexpr,
        BLOCK_PIX: tl.constexpr,
    ):
        pid = tl.program_id(0)
        idx = pid * BLOCK_PIX + tl.arange(0, BLOCK_PIX)
        mask = idx < total_pixels

        hw = H * W
        b = idx // hw
        rem = idx - b * hw
        y = rem // W
        x = rem - y * W

        if HAS_FLIP:
            do_flip = tl.load(flip_ptr + b, mask=mask, other=0)
            src_x = tl.where(do_flip != 0, (W - 1) - x, x)
        else:
            src_x = x

        base = b * s_b + y * s_h + src_x * s_w
        r = tl.load(x_ptr + base, mask=mask, other=0).to(tl.float32) * scale0 + bias0
        g = tl.load(x_ptr + base + s_c, mask=mask, other=0).to(tl.float32) * scale1 + bias1
        bl = tl.load(x_ptr + base + 2 * s_c, mask=mask, other=0).to(tl.float32) * scale2 + bias2

        c_base = b * (3 * hw) + rem
        tl.store(out_ptr + c_base, r, mask=mask)
        tl.store(out_ptr + c_base + hw, g, mask=mask)
        tl.store(out_ptr + c_base + 2 * hw, bl, mask=mask)


def _infer_input_nhwc(images: torch.Tensor) -> tuple[bool, int, int, int]:
    if images.ndim != 4:
        raise ValueError(f"Expected 4D image tensor, got shape {tuple(images.shape)}")
    b = int(images.shape[0])
    if images.shape[-1] == 3 and images.shape[1] != 3:
        return True, b, int(images.shape[1]), int(images.shape[2])
    if images.shape[1] == 3 and images.shape[-1] != 3:
        return False, b, int(images.shape[2]), int(images.shape[3])
    if images.shape[-1] == 3:
        return True, b, int(images.shape[1]), int(images.shape[2])
    raise ValueError(
        f"Expected 3-channel RGB image tensor [B, H, W, 3] or [B, 3, H, W], got {tuple(images.shape)}"
    )


def fused_image_preprocess(
    images: torch.Tensor,
    *,
    mean: tuple[float, float, float] = IMAGENET_MEAN,
    std: tuple[float, float, float] = IMAGENET_STD,
    dtype: Any | None = None,
    layout: str = "channels_last",
    hflip_prob: float = 0.0,
    patch_size: int | None = None,
    generator: Any | None = None,
    input_layout: str = "auto",
) -> torch.Tensor:
    """Single-pass GPU Triton (or PyTorch CPU) image preprocessing from `uint8` RGB batches.

    Fuses `uint8 -> dtype`, optional per-sample `RandomHorizontalFlip`, `(x / 255 - mean) / std`,
    and output layout (`channels_last` `[B, 3, H, W]` NHWC, `nchw` `[B, 3, H, W]`, `nhwc` `[B, H, W, 3]`,
    or fused `patchify` `[B, (H//P)*(W//P), P*P*3]`) in one VRAM pass with zero intermediate tensors.
    """
    import torch

    if dtype is None:
        dtype = torch.bfloat16 if images.is_cuda else torch.float32
    if layout not in ("channels_last", "nchw", "nhwc"):
        raise ValueError(f"Unsupported layout '{layout}'. Expected 'channels_last', 'nchw', or 'nhwc'.")
    if not (0.0 <= hflip_prob <= 1.0):
        raise ValueError("hflip_prob must be in [0.0, 1.0]")
    if len(mean) != 3 or len(std) != 3:
        raise ValueError("mean and std must be 3-element tuples for RGB")
    if any(s <= 0.0 for s in std):
        raise ValueError("std values must be strictly positive")

    if input_layout == "nhwc":
        if images.ndim != 4 or images.shape[-1] != 3:
            raise ValueError(f"Expected NHWC [B, H, W, 3], got {tuple(images.shape)}")
        is_nhwc, B, H, W = True, int(images.shape[0]), int(images.shape[1]), int(images.shape[2])
    elif input_layout == "nchw":
        if images.ndim != 4 or images.shape[1] != 3:
            raise ValueError(f"Expected NCHW [B, 3, H, W], got {tuple(images.shape)}")
        is_nhwc, B, H, W = False, int(images.shape[0]), int(images.shape[2]), int(images.shape[3])
    elif input_layout == "auto":
        is_nhwc, B, H, W = _infer_input_nhwc(images)
    else:
        raise ValueError(f"Unsupported input_layout '{input_layout}'")

    if patch_size is not None:
        if patch_size <= 0 or H % patch_size != 0 or W % patch_size != 0:
            raise ValueError(
                f"patch_size={patch_size} must divide image height ({H}) and width ({W})"
            )

    scale0, scale1, scale2 = (1.0 / (255.0 * float(s)) for s in std)
    bias0, bias1, bias2 = (-float(m) / float(s) for m, s in zip(mean, std, strict=True))

    flip_mask: torch.Tensor | None = None
    if hflip_prob > 0.0 and B > 0:
        flip_mask = (
            torch.rand(B, device=images.device, generator=generator) < float(hflip_prob)
        ).to(torch.uint8)

    use_triton = (
        _TRITON_AVAILABLE
        and images.is_cuda
        and B > 0
        and H > 0
        and W > 0
        and dtype in (torch.float32, torch.float16, torch.bfloat16)
    )

    if use_triton:
        if is_nhwc:
            s_b, s_h, s_w, s_c = images.stride()
        else:
            s_b, s_c, s_h, s_w = images.stride()

        if patch_size is not None:
            num_patches = (H // patch_size) * (W // patch_size)
            patch_dim = patch_size * patch_size * 3
            out = torch.empty((B, num_patches, patch_dim), dtype=dtype, device=images.device)
            out_mode = 2
            p_const = int(patch_size)
        elif layout == "channels_last":
            out = torch.empty(
                (B, 3, H, W),
                dtype=dtype,
                device=images.device,
                memory_format=torch.channels_last,
            )
            out_mode = 0
            p_const = 1
        elif layout == "nhwc":
            out = torch.empty((B, H, W, 3), dtype=dtype, device=images.device)
            out_mode = 0
            p_const = 1
        else:
            out = torch.empty((B, 3, H, W), dtype=dtype, device=images.device)
            out_mode = 1
            p_const = 1

        dummy_flip = flip_mask if flip_mask is not None else images
        if out_mode in (0, 2):
            if out_mode == 2:
                num_patches = (H // p_const) * (W // p_const)
                patch_dim = p_const * p_const * 3
                block_elems = 256 if patch_dim <= 512 else 512
                grid = (B * num_patches, triton.cdiv(patch_dim, block_elems))
            else:
                row_len = W * 3
                block_elems = 256 if row_len <= 1024 else 512
                grid = (B * H, triton.cdiv(row_len, block_elems))
            _fused_image_preprocess_coalesced_kernel[grid](
                images, out, dummy_flip, H, W, s_b, s_h, s_w, s_c,
                scale0, scale1, scale2, bias0, bias1, bias2,
                HAS_FLIP=flip_mask is not None, IS_PATCH=(out_mode == 2),
                PATCH_SIZE=p_const, BLOCK_ELEMS=block_elems, num_warps=4,
            )
        else:
            total_pixels = B * H * W
            block_pix = 512
            grid = (triton.cdiv(total_pixels, block_pix),)
            _fused_image_preprocess_kernel[grid](
                images, out, dummy_flip, total_pixels, H, W, s_b, s_h, s_w, s_c,
                scale0, scale1, scale2, bias0, bias1, bias2,
                HAS_FLIP=flip_mask is not None, BLOCK_PIX=block_pix, num_warps=8,
            )
        return out

    # Fast Rust Rayon LUT single-pass CPU path for uint8 NHWC -> float32/bfloat16.
    if (
        _rust_image_preprocess_cpu is not None
        and images.device.type == "cpu"
        and images.dtype == torch.uint8
        and is_nhwc
        and images.is_contiguous()
        and B > 0
        and H > 0
        and W > 0
        and dtype in (torch.float32, torch.bfloat16)
    ):
        out_dtype_code = 0 if dtype == torch.float32 else 1
        if patch_size is not None:
            num_patches = (H // patch_size) * (W // patch_size)
            patch_dim = patch_size * patch_size * 3
            out = torch.empty((B, num_patches, patch_dim), dtype=dtype)
            out_mode = 2
            p_val = int(patch_size)
        elif layout == "channels_last":
            out = torch.empty((B, 3, H, W), dtype=dtype, memory_format=torch.channels_last)
            out_mode = 0
            p_val = 1
        elif layout == "nhwc":
            out = torch.empty((B, H, W, 3), dtype=dtype)
            out_mode = 0
            p_val = 1
        else:
            out = torch.empty((B, 3, H, W), dtype=dtype)
            out_mode = 1
            p_val = 1

        flip_ptr = flip_mask.data_ptr() if flip_mask is not None else 0
        flip_len = flip_mask.numel() if flip_mask is not None else 0
        _rust_image_preprocess_cpu(
            images.data_ptr(),
            images.numel(),
            out.data_ptr(),
            out.numel() * out.element_size(),
            flip_ptr,
            flip_len,
            B,
            H,
            W,
            scale0,
            scale1,
            scale2,
            bias0,
            bias1,
            bias2,
            out_mode,
            p_val,
            out_dtype_code,
        )
        return out

    x = images if is_nhwc else images.permute(0, 2, 3, 1)
    if flip_mask is not None:
        flipped = torch.flip(x, dims=(2,))
        x = torch.where(flip_mask.view(B, 1, 1, 1).bool(), flipped, x)

    scale_t = torch.tensor([scale0, scale1, scale2], dtype=torch.float32, device=images.device)
    bias_t = torch.tensor([bias0, bias1, bias2], dtype=torch.float32, device=images.device)
    y = (x.to(torch.float32) * scale_t + bias_t).to(dtype)

    if patch_size is not None:
        return patchify_images(y, patch_size, input_layout="nhwc")
    if layout == "nhwc":
        return y.contiguous()
    if layout == "channels_last":
        return y.permute(0, 3, 1, 2).contiguous(memory_format=torch.channels_last)
    return y.permute(0, 3, 1, 2).contiguous()


def patchify_images(
    images: torch.Tensor,
    patch_size: int,
    *,
    input_layout: str = "auto",
) -> torch.Tensor:
    """Converts `[B, H, W, C]` or `[B, C, H, W]` images into `[B, (H//P)*(W//P), P*P*C]` patch tokens."""
    import torch

    if images.ndim != 4:
        raise ValueError(f"Expected 4D tensor, got shape {tuple(images.shape)}")
    if patch_size <= 0:
        raise ValueError("patch_size must be positive")

    if input_layout == "nhwc":
        is_nhwc = True
    elif input_layout == "nchw":
        is_nhwc = False
    elif input_layout == "auto":
        is_nhwc = images.shape[-1] in (1, 3, 4) and images.shape[1] not in (1, 3, 4)
        if not is_nhwc and images.shape[-1] == 3 and images.shape[1] == 3:
            is_nhwc = not images.is_contiguous(memory_format=torch.contiguous_format)
    else:
        raise ValueError(f"Unsupported input_layout '{input_layout}'")

    x = images if is_nhwc else images.permute(0, 2, 3, 1)
    B, H, W, C = x.shape
    if H % patch_size != 0 or W % patch_size != 0:
        raise ValueError(f"patch_size={patch_size} must divide H={H} and W={W}")
    gh, gw = H // patch_size, W // patch_size
    return (
        x.contiguous()
        .reshape(B, gh, patch_size, gw, patch_size, C)
        .permute(0, 1, 3, 2, 4, 5)
        .reshape(B, gh * gw, patch_size * patch_size * C)
    )


def unpatchify_images(
    patches: torch.Tensor,
    patch_size: int,
    height: int,
    width: int,
    *,
    layout: str = "channels_last",
) -> torch.Tensor:
    """Reconstructs `[B, C, H, W]` or `[B, H, W, C]` images from `[B, (H//P)*(W//P), P*P*C]` patches."""
    import torch

    if patches.ndim != 3:
        raise ValueError(f"Expected 3D patch tensor [B, N, D], got shape {tuple(patches.shape)}")
    if patch_size <= 0 or height % patch_size != 0 or width % patch_size != 0:
        raise ValueError(f"patch_size={patch_size} must divide height={height} and width={width}")
    B, N, D = patches.shape
    gh, gw = height // patch_size, width // patch_size
    if N != gh * gw:
        raise ValueError(f"Patch count mismatch: got {N}, expected {gh * gw}")
    pp = patch_size * patch_size
    if D % pp != 0:
        raise ValueError(f"Patch dim {D} is not divisible by patch_size^2 ({pp})")
    C = D // pp
    x = (
        patches.reshape(B, gh, gw, patch_size, patch_size, C)
        .permute(0, 1, 3, 2, 4, 5)
        .reshape(B, height, width, C)
    )
    if layout == "nhwc":
        return x.contiguous()
    if layout == "channels_last":
        return x.permute(0, 3, 1, 2).contiguous(memory_format=torch.channels_last)
    if layout == "nchw":
        return x.permute(0, 3, 1, 2).contiguous()
    raise ValueError(f"Unsupported layout '{layout}'. Expected 'channels_last', 'nchw', or 'nhwc'.")


__all__ = [
    "IMAGENET_MEAN",
    "IMAGENET_STD",
    "fused_image_preprocess",
    "patchify_images",
    "unpatchify_images",
]
