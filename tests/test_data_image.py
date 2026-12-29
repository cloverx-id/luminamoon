from __future__ import annotations

import io
from pathlib import Path
import tempfile

import numpy as np
import pytest
import torch

import luminamoon.data as lm_data
from luminamoon.data.image import (
    IMAGENET_MEAN,
    IMAGENET_STD,
    ImagePrefetcher,
    ImageShardReader,
    LuneImage,
    dhash_hamming,
    dhash_image_blobs,
    filter_image_headers,
    fused_image_preprocess,
    fused_mixup_cutmix,
    inspect_image_headers,
    pack_image_shard,
    patchify_images,
    unpatchify_images,
)


def _make_blob(w: int, h: int, fmt: str = "JPEG", mode: str = "RGB", seed: int = 0) -> bytes:
    pil_image = pytest.importorskip("PIL.Image")
    rng = np.random.default_rng(seed)
    if mode == "L":
        arr = rng.integers(0, 256, size=(h, w), dtype=np.uint8)
    elif mode == "RGBA":
        arr = rng.integers(0, 256, size=(h, w, 4), dtype=np.uint8)
    else:
        # Smooth gradient + texture so resize/dhash checks are meaningful.
        y = np.linspace(0, 255, h, dtype=np.float32)[:, None]
        x = np.linspace(0, 255, w, dtype=np.float32)[None, :]
        r, g, b = np.broadcast_arrays(
            ((x + seed * 17) % 256).astype(np.uint8),
            ((y + seed * 31) % 256).astype(np.uint8),
            (((x + y) * 0.5 + seed * 13) % 256).astype(np.uint8),
        )
        arr = np.stack([r, g, b], axis=-1)
    buf = io.BytesIO()
    pil_image.fromarray(arr, mode=mode).save(buf, format=fmt)
    return buf.getvalue()


def test_public_exports_and_header_inspection() -> None:
    assert hasattr(lm_data, "LuneImage")
    assert hasattr(lm_data, "image")
    assert hasattr(lm_data, "fused_image_preprocess")
    assert hasattr(lm_data, "fused_mixup_cutmix")
    assert hasattr(lm_data, "patchify_images")
    assert hasattr(lm_data, "unpatchify_images")

    blobs = [
        _make_blob(320, 240, "JPEG", seed=1),
        _make_blob(128, 256, "PNG", mode="RGBA", seed=2),
        b"not-an-image",
    ]
    headers = inspect_image_headers(blobs)
    assert headers == [
        (True, 320, 240, "jpeg"),
        (True, 128, 256, "png"),
        (False, 0, 0, "unknown"),
    ]

    keep = filter_image_headers(blobs, min_width=100, min_height=100, min_aspect=0.6, max_aspect=2.0)
    assert keep == [True, False, False]


def test_decode_batch_ragged_and_png_modes() -> None:
    blobs = [
        _make_blob(64, 48, "JPEG", seed=1),
        _make_blob(32, 40, "PNG", mode="RGB", seed=2),
        _make_blob(40, 32, "PNG", mode="RGBA", seed=3),
        _make_blob(24, 24, "PNG", mode="L", seed=4),
    ]
    it = LuneImage.decode_batch(blobs)
    assert len(it) == 4
    assert not it.is_uniform
    assert it.uniform_shape is None
    assert it.shapes == [(48, 64, 3), (40, 32, 3), (32, 40, 3), (24, 24, 3)]
    assert len(it.image_bytes(0)) == 48 * 64 * 3
    assert len(it.image_bytes(-1)) == 24 * 24 * 3

    with pytest.raises(ValueError, match="uniform"):
        it.to_numpy()

    resized = it.resize((32, 32), mode="letterbox", pad_value=114)
    assert resized.is_uniform
    assert resized.uniform_shape == (4, 32, 32, 3)
    arr = resized.to_numpy(copy=False)
    assert arr.shape == (4, 32, 32, 3)
    assert arr.dtype == np.uint8
    # Letterbox borders for 64x48 -> 32x32 should be padded with 114 at top/bottom rows.
    assert int(arr[0, 0, 0, 0]) == 114
    assert int(arr[0, 31, 31, 2]) == 114


def test_decode_resize_modes_and_zero_copy_torch() -> None:
    blobs = [_make_blob(256, 192, "JPEG", seed=i) for i in range(6)]

    # Direct zero-copy decode into torch.Tensor (NHWC & NCHW).
    t_nhwc = LuneImage.decode_resize_to_torch(
        blobs,
        224,
        mode="center_crop",
        resize_shorter=256,
        filter="bilinear",
        layout="nhwc",
    )
    assert t_nhwc.shape == (6, 224, 224, 3)
    assert t_nhwc.dtype == torch.uint8

    t_nchw = LuneImage.decode_resize_to_torch(
        blobs,
        (112, 112),
        mode="resize",
        filter="bicubic",
        layout="nchw",
    )
    assert t_nchw.shape == (6, 3, 112, 112)
    assert t_nchw.dtype == torch.uint8

    # Deterministic RandomResizedCrop across repeated calls with same seed.
    rrc_a = LuneImage.decode_resize_to_torch(
        blobs, 128, mode="random_resized_crop", seed=42
    )
    rrc_b = LuneImage.decode_resize_to_torch(
        blobs, 128, mode="random_resized_crop", seed=42
    )
    rrc_c = LuneImage.decode_resize_to_torch(
        blobs, 128, mode="random_resized_crop", seed=99
    )
    assert torch.equal(rrc_a, rrc_b)
    assert not torch.equal(rrc_a, rrc_c)


def test_decode_resize_files_to_torch() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        paths: list[Path] = []
        for i in range(4):
            p = Path(tmp) / f"img_{i}.jpg"
            p.write_bytes(_make_blob(160, 120, "JPEG", seed=i + 10))
            paths.append(p)
        t = LuneImage.decode_resize_files_to_torch(paths, 64, mode="center_crop")
        assert t.shape == (4, 64, 64, 3)
        assert t.dtype == torch.uint8
        assert int(t.sum().item()) > 0


def test_dhash_near_duplicate_and_distinct() -> None:
    pil_image = pytest.importorskip("PIL.Image")
    b_orig = _make_blob(256, 256, "PNG", seed=7)
    # Re-encode the same image as JPEG at lower resolution -> near-duplicate should have low Hamming distance.
    with pil_image.open(io.BytesIO(b_orig)) as im:
        buf = io.BytesIO()
        im.resize((128, 128)).save(buf, format="JPEG", quality=80)
        b_near = buf.getvalue()
    # Horizontally flipped gradient should produce a clearly different dHash.
    with pil_image.open(io.BytesIO(b_orig)) as im:
        buf2 = io.BytesIO()
        im.transpose(pil_image.Transpose.FLIP_LEFT_RIGHT).save(buf2, format="PNG")
        b_flip = buf2.getvalue()

    hashes = dhash_image_blobs([b_orig, b_near, b_flip])
    assert len(hashes) == 3
    assert dhash_hamming(hashes[0], hashes[1]) <= 4
    assert dhash_hamming(hashes[0], hashes[2]) >= 16


def test_decompression_bomb_guard() -> None:
    blob = _make_blob(128, 128, "PNG", seed=1)
    with pytest.raises(ValueError, match="max_pixels"):
        LuneImage.decode_batch([blob], max_pixels=1024)


def test_fused_image_preprocess_and_patchify_roundtrip() -> None:
    gen = torch.Generator().manual_seed(123)
    x_u8 = torch.randint(0, 256, (4, 32, 32, 3), dtype=torch.uint8, generator=gen)

    # Channels-last output parity vs manual reference.
    y_cl = fused_image_preprocess(
        x_u8,
        mean=IMAGENET_MEAN,
        std=IMAGENET_STD,
        dtype=torch.float32,
        layout="channels_last",
        hflip_prob=0.0,
    )
    assert y_cl.shape == (4, 3, 32, 32)
    assert y_cl.is_contiguous(memory_format=torch.channels_last)
    mean_t = torch.tensor(IMAGENET_MEAN).view(1, 3, 1, 1)
    std_t = torch.tensor(IMAGENET_STD).view(1, 3, 1, 1)
    ref = (x_u8.permute(0, 3, 1, 2).float() / 255.0 - mean_t) / std_t
    assert torch.allclose(y_cl, ref, atol=1e-5)

    # Fused patchify parity vs separate preprocess + patchify + unpatchify roundtrip.
    patches_fused = fused_image_preprocess(
        x_u8,
        mean=IMAGENET_MEAN,
        std=IMAGENET_STD,
        dtype=torch.float32,
        patch_size=8,
        hflip_prob=0.0,
    )
    assert patches_fused.shape == (4, 16, 8 * 8 * 3)
    patches_sep = patchify_images(y_cl, patch_size=8)
    assert torch.allclose(patches_fused, patches_sep, atol=1e-5)

    reconstructed = unpatchify_images(patches_fused, patch_size=8, height=32, width=32, layout="channels_last")
    assert torch.allclose(reconstructed, y_cl, atol=1e-6)


def test_fused_mixup_cutmix_semantics() -> None:
    x = torch.arange(4 * 3 * 16 * 16, dtype=torch.float32).reshape(4, 3, 16, 16)
    labels = torch.tensor([0, 1, 2, 3], dtype=torch.long)

    # Pure MixUp.
    g1 = torch.Generator().manual_seed(7)
    mx, my = fused_mixup_cutmix(
        x,
        labels,
        num_classes=10,
        mixup_alpha=0.8,
        cutmix_alpha=0.0,
        prob=1.0,
        label_smoothing=0.1,
        generator=g1,
    )
    assert mx.shape == x.shape
    assert my.shape == (4, 10)
    assert torch.allclose(my.sum(dim=-1), torch.ones(4), atol=1e-6)
    assert not torch.allclose(mx, x)

    # Pure CutMix.
    g2 = torch.Generator().manual_seed(11)
    cx, cy = fused_mixup_cutmix(
        x,
        labels,
        num_classes=10,
        mixup_alpha=0.0,
        cutmix_alpha=1.0,
        prob=1.0,
        label_smoothing=0.1,
        generator=g2,
    )
    assert cx.shape == x.shape
    assert cy.shape == (4, 10)
    assert torch.allclose(cy.sum(dim=-1), torch.ones(4), atol=1e-6)
    # Every pixel in CutMix must come from either sample b or sample (B-1-b).
    perm = torch.tensor([3, 2, 1, 0])
    from_a = (cx == x)
    from_b = (cx == x[perm])
    assert bool((from_a | from_b).all().item())

    # BF16 channels_last Rust CPU MixUp + CutMix parity.
    x_bf16 = x.to(torch.bfloat16).contiguous(memory_format=torch.channels_last)
    mx_b, _ = fused_mixup_cutmix(x_bf16, labels, num_classes=10, mixup_alpha=0.8, cutmix_alpha=0.0, generator=torch.Generator().manual_seed(3))
    cx_b, _ = fused_mixup_cutmix(x_bf16, labels, num_classes=10, mixup_alpha=0.0, cutmix_alpha=1.0, generator=torch.Generator().manual_seed(5))
    assert mx_b.dtype == torch.bfloat16
    assert cx_b.dtype == torch.bfloat16
    assert cx_b.is_contiguous(memory_format=torch.channels_last)


def test_packed_image_shard_optional_preresize_and_prefetcher() -> None:
    blobs = [_make_blob(320, 240, "JPEG", seed=i) for i in range(8)]
    labels = [i % 5 for i in range(8)]

    with tempfile.TemporaryDirectory() as tmp:
        from luminamoon.data import LuneReader, is_lune_file

        shard_path = Path(tmp) / "train.lune"
        count = pack_image_shard(shard_path, blobs, labels, max_shorter=128, filter="box")
        assert count == 8
        assert shard_path.is_file()
        assert is_lune_file(shard_path)
        assert LuneReader.open(shard_path).modality == "raw_rgb"

        reader = ImageShardReader(shard_path, preload_ram=True)
        assert len(reader) == 8
        assert reader.labels() == labels

        disk_reader = ImageShardReader(shard_path, preload_ram=False)
        imgs_disk, y_disk = disk_reader.read_resize_to_torch(
            [0, 2, 4, 6], 64, mode="center_crop", filter="box"
        )
        assert imgs_disk.shape == (4, 64, 64, 3)
        assert y_disk.tolist() == [0, 2, 4, 1]

        imgs, y = reader.read_resize_to_torch(
            [0, 2, 4, 6], 64, mode="random_resized_crop", filter="box", seed=42
        )
        assert imgs.shape == (4, 64, 64, 3)
        assert imgs.dtype == torch.uint8
        assert y.tolist() == [0, 2, 4, 1]

        # Async double-buffered ImagePrefetcher over shard batches.
        batches = [[0, 1, 2, 3], [4, 5, 6, 7]]
        prefetcher = ImagePrefetcher(
            batches,
            lambda idxs, slot: reader.read_resize_to_torch(
                idxs, 64, mode="center_crop", filter="bilinear", out=slot
            ),
            shape=(4, 64, 64, 3),
            pin_memory=False,
            prefetch_depth=2,
        )
        collected = [lbls.tolist() for _, lbls in prefetcher]
        assert collected == [[0, 1, 2, 3], [4, 0, 1, 2]]


def test_webp_bmp_hf_dicts_and_tensor_constructors() -> None:
    b_webp_rgb = _make_blob(96, 64, "WEBP", mode="RGB", seed=1)
    b_webp_rgba = _make_blob(80, 60, "WEBP", mode="RGBA", seed=2)
    b_bmp = _make_blob(48, 32, "BMP", mode="RGB", seed=3)

    headers = inspect_image_headers([b_webp_rgb, b_webp_rgba, b_bmp])
    assert headers == [
        (True, 96, 64, "webp"),
        (True, 80, 60, "webp"),
        (True, 48, 32, "bmp"),
    ]

    it = LuneImage.decode_batch([b_webp_rgb, b_webp_rgba, b_bmp])
    assert it.shapes == [(64, 96, 3), (60, 80, 3), (32, 48, 3)]

    # Hugging Face `Image(decode=False)` dict rows (`bytes` + `path` fallback).
    with tempfile.TemporaryDirectory() as tmp:
        p = Path(tmp) / "sample.webp"
        p.write_bytes(b_webp_rgb)
        hf_rows = [{"bytes": b_bmp, "path": None}, {"bytes": None, "path": str(p)}]
        t_hf = LuneImage.decode_resize_to_torch(hf_rows, 32, mode="resize")
        assert t_hf.shape == (2, 32, 32, 3)

    # NumPy & PyTorch uint8 constructors + Rust resize.
    arr = np.full((2, 32, 32, 3), 120, dtype=np.uint8)
    it_np = LuneImage.from_numpy(arr).resize(16)
    assert it_np.uniform_shape == (2, 16, 16, 3)

    t_nchw = torch.full((2, 3, 32, 32), 77, dtype=torch.uint8)
    it_th = LuneImage.from_torch(t_nchw).resize(16)
    assert it_th.uniform_shape == (2, 16, 16, 3)

    # Optional Arrow BinaryArray zero-loop import when pyarrow is installed.
    pa = pytest.importorskip("pyarrow")
    pa_arr = pa.array([b_webp_rgb, b_bmp], type=pa.binary())
    t_arrow = LuneImage.decode_resize_to_torch(pa_arr, 32, mode="center_crop")
    assert t_arrow.shape == (2, 32, 32, 3)
