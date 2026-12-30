from __future__ import annotations

from collections.abc import Sequence
import ctypes
import io
import math
import random
from typing import Any

DEFAULT_MAX_IMAGE_PIXELS = 67_108_864


def _require_pil() -> Any:
    try:
        from PIL import Image
    except ImportError as exc:
        raise ImportError(
            "Pure-Python LuneImage fallback requires Pillow (`pip install pillow`) "
            "when the native Rust extension is unavailable."
        ) from exc
    return Image


def _detect_format(blob: bytes) -> str:
    if len(blob) >= 3 and blob[0] == 0xFF and blob[1] == 0xD8 and blob[2] == 0xFF:
        return "jpeg"
    if len(blob) >= 8 and blob[:8] == b"\x89PNG\r\n\x1a\n":
        return "png"
    if len(blob) >= 12 and blob[:4] == b"RIFF" and blob[8:12] == b"WEBP":
        return "webp"
    if len(blob) >= 2 and blob[:2] == b"BM":
        return "bmp"
    return "unknown"


def _pil_resample(filter_name: str, pil_image: Any) -> Any:
    resampling = getattr(pil_image, "Resampling", pil_image)
    mapping = {
        "nearest": resampling.NEAREST,
        "bilinear": resampling.BILINEAR,
        "linear": resampling.BILINEAR,
        "bicubic": resampling.BICUBIC,
        "cubic": resampling.BICUBIC,
        "lanczos": resampling.LANCZOS,
        "lanczos3": resampling.LANCZOS,
    }
    key = filter_name.lower()
    if key not in mapping:
        raise ValueError(f"Unsupported interpolation filter '{filter_name}'")
    return mapping[key]


def _resize_pil(
    img: Any,
    out_h: int,
    out_w: int,
    mode: str,
    filter_name: str,
    resize_shorter: int,
    scale_min: float,
    scale_max: float,
    ratio_min: float,
    ratio_max: float,
    seed: int,
    pad_value: int,
    sample_idx: int,
) -> Any:
    pil_image = _require_pil()
    resample = _pil_resample(filter_name, pil_image)
    src_w, src_h = img.size
    m = mode.lower()

    if m == "resize":
        return img.resize((out_w, out_h), resample=resample)
    if m in ("center_crop", "center"):
        if resize_shorter > 0:
            scale = resize_shorter / min(src_w, src_h)
            crop_w = min(src_w, max(1.0, out_w / scale))
            crop_h = min(src_h, max(1.0, out_h / scale))
        else:
            target_aspect = out_w / out_h
            src_aspect = src_w / src_h
            if src_aspect > target_aspect:
                crop_h = float(src_h)
                crop_w = min(float(src_w), max(1.0, crop_h * target_aspect))
            else:
                crop_w = float(src_w)
                crop_h = min(float(src_h), max(1.0, crop_w / target_aspect))
        left = (src_w - crop_w) * 0.5
        top = (src_h - crop_h) * 0.5
        return img.resize((out_w, out_h), resample=resample, box=(left, top, left + crop_w, top + crop_h))
    if m in ("random_resized_crop", "rrc"):
        rng = random.Random(seed ^ (sample_idx * 0x9E3779B97F4A7C15))
        area = src_w * src_h
        log_min, log_max = math.log(ratio_min), math.log(ratio_max)
        for _ in range(10):
            target_area = area * rng.uniform(scale_min, scale_max)
            aspect = math.exp(rng.uniform(log_min, log_max))
            w = int(round(math.sqrt(target_area * aspect)))
            h = int(round(math.sqrt(target_area / aspect)))
            if 0 < w <= src_w and 0 < h <= src_h:
                left = rng.randint(0, src_w - w)
                top = rng.randint(0, src_h - h)
                return img.resize((out_w, out_h), resample=resample, box=(left, top, left + w, top + h))
        in_ratio = src_w / src_h
        if in_ratio < ratio_min:
            cw, ch = src_w, min(src_h, max(1, int(round(src_w / ratio_min))))
        elif in_ratio > ratio_max:
            ch, cw = src_h, min(src_w, max(1, int(round(src_h * ratio_max))))
        else:
            cw, ch = src_w, src_h
        left = (src_w - cw) // 2
        top = (src_h - ch) // 2
        return img.resize((out_w, out_h), resample=resample, box=(left, top, left + cw, top + ch))
    if m in ("letterbox", "pad"):
        scale = min(out_w / src_w, out_h / src_h)
        new_w = max(1, min(out_w, int(round(src_w * scale))))
        new_h = max(1, min(out_h, int(round(src_h * scale))))
        resized = img.resize((new_w, new_h), resample=resample)
        canvas = pil_image.new("RGB", (out_w, out_h), (pad_value, pad_value, pad_value))
        canvas.paste(resized, ((out_w - new_w) // 2, (out_h - new_h) // 2))
        return canvas
    raise ValueError(f"Unsupported resize mode '{mode}'")


def _dhash_pil(img: Any) -> int:
    pil_image = _require_pil()
    resampling = getattr(pil_image, "Resampling", pil_image)
    small = img.convert("RGB").resize((9, 8), resample=resampling.BILINEAR)
    raw = small.tobytes()
    luma = [77 * raw[i] + 150 * raw[i + 1] + 29 * raw[i + 2] for i in range(0, len(raw), 3)]
    h = 0
    bit = 0
    for row in range(8):
        base = row * 9
        for col in range(8):
            if luma[base + col] < luma[base + col + 1]:
                h |= 1 << bit
            bit += 1
    return h


class LuneImage:
    def __init__(
        self,
        data: bytes,
        shapes: list[tuple[int, int, int]],
        offsets: list[int],
        uniform_shape: tuple[int, int, int, int] | None,
    ) -> None:
        self._data = data
        self._shapes = shapes
        self._offsets = offsets
        self._uniform_shape = uniform_shape

    @staticmethod
    def decode_batch(blobs: Sequence[bytes], max_pixels: int = DEFAULT_MAX_IMAGE_PIXELS) -> LuneImage:
        pil_image = _require_pil()
        chunks: list[bytes] = []
        shapes: list[tuple[int, int, int]] = []
        offsets: list[int] = []
        off = 0
        for blob in blobs:
            with pil_image.open(io.BytesIO(bytes(blob))) as im:
                w, h = im.size
                if w * h > max_pixels:
                    raise ValueError(f"Image pixel count {w * h} exceeds max_pixels {max_pixels}")
                rgb = im.convert("RGB").tobytes()
            offsets.append(off)
            shapes.append((h, w, 3))
            chunks.append(rgb)
            off += len(rgb)
        uniform = None
        if shapes and all(s == shapes[0] for s in shapes):
            uniform = (len(shapes), shapes[0][0], shapes[0][1], 3)
        return LuneImage(b"".join(chunks), shapes, offsets, uniform)

    @staticmethod
    def decode_resize_batch(
        blobs: Sequence[bytes],
        out_h: int,
        out_w: int,
        mode: str = "resize",
        filter: str = "bilinear",
        resize_shorter: int = 0,
        scale_min: float = 0.08,
        scale_max: float = 1.0,
        ratio_min: float = 0.75,
        ratio_max: float = 4.0 / 3.0,
        seed: int = 0,
        pad_value: int = 0,
        max_pixels: int = DEFAULT_MAX_IMAGE_PIXELS,
    ) -> LuneImage:
        pil_image = _require_pil()
        chunks: list[bytes] = []
        shapes: list[tuple[int, int, int]] = []
        offsets: list[int] = []
        stride = out_h * out_w * 3
        for idx, blob in enumerate(blobs):
            with pil_image.open(io.BytesIO(bytes(blob))) as im:
                w, h = im.size
                if w * h > max_pixels:
                    raise ValueError(f"Image pixel count {w * h} exceeds max_pixels {max_pixels}")
                resized = _resize_pil(
                    im.convert("RGB"),
                    out_h,
                    out_w,
                    mode,
                    filter,
                    resize_shorter,
                    scale_min,
                    scale_max,
                    ratio_min,
                    ratio_max,
                    seed,
                    pad_value,
                    idx,
                )
                chunks.append(resized.tobytes())
            offsets.append(idx * stride)
            shapes.append((out_h, out_w, 3))
        uniform = (len(shapes), out_h, out_w, 3) if shapes else None
        return LuneImage(b"".join(chunks), shapes, offsets, uniform)

    @staticmethod
    def from_uniform_ptr(
        src_ptr: int,
        src_len: int,
        batch: int,
        height: int,
        width: int,
    ) -> LuneImage:
        expected = batch * height * width * 3
        if src_len != expected:
            raise ValueError(f"Expected {expected} RGB bytes, got {src_len}")
        if expected == 0:
            return LuneImage(b"", [], [], None)
        if src_ptr == 0:
            raise ValueError("src_ptr must not be null")
        raw = ctypes.string_at(src_ptr, expected)
        stride = height * width * 3
        shapes = [(height, width, 3)] * batch
        offsets = [i * stride for i in range(batch)]
        return LuneImage(raw, shapes, offsets, (batch, height, width, 3))

    @staticmethod
    def decode_resize_files(paths: Sequence[str], *args: Any, **kwargs: Any) -> LuneImage:
        blobs: list[bytes] = []
        for p in paths:
            with open(p, "rb") as f:
                blobs.append(f.read())
        return LuneImage.decode_resize_batch(blobs, *args, **kwargs)

    @staticmethod
    def decode_resize_into(
        blobs: Sequence[bytes],
        dst_ptr: int,
        dst_len: int,
        out_h: int,
        out_w: int,
        *args: Any,
        **kwargs: Any,
    ) -> None:
        tensor = LuneImage.decode_resize_batch(blobs, out_h, out_w, *args, **kwargs)
        tensor.copy_into_ptr(dst_ptr, dst_len)

    @staticmethod
    def decode_resize_files_into(
        paths: Sequence[str],
        dst_ptr: int,
        dst_len: int,
        out_h: int,
        out_w: int,
        *args: Any,
        **kwargs: Any,
    ) -> None:
        blobs: list[bytes] = []
        for p in paths:
            with open(p, "rb") as f:
                blobs.append(f.read())
        LuneImage.decode_resize_into(blobs, dst_ptr, dst_len, out_h, out_w, *args, **kwargs)

    def resize(
        self,
        out_h: int,
        out_w: int,
        mode: str = "resize",
        filter: str = "bilinear",
        resize_shorter: int = 0,
        scale_min: float = 0.08,
        scale_max: float = 1.0,
        ratio_min: float = 0.75,
        ratio_max: float = 4.0 / 3.0,
        seed: int = 0,
        pad_value: int = 0,
    ) -> LuneImage:
        pil_image = _require_pil()
        chunks: list[bytes] = []
        shapes: list[tuple[int, int, int]] = []
        offsets: list[int] = []
        stride = out_h * out_w * 3
        for idx, (h, w, _) in enumerate(self._shapes):
            raw = self.image_bytes(idx)
            im = pil_image.frombytes("RGB", (w, h), raw)
            resized = _resize_pil(
                im,
                out_h,
                out_w,
                mode,
                filter,
                resize_shorter,
                scale_min,
                scale_max,
                ratio_min,
                ratio_max,
                seed,
                pad_value,
                idx,
            )
            chunks.append(resized.tobytes())
            offsets.append(idx * stride)
            shapes.append((out_h, out_w, 3))
        uniform = (len(shapes), out_h, out_w, 3) if shapes else None
        return LuneImage(b"".join(chunks), shapes, offsets, uniform)

    def dhash(self) -> list[int]:
        pil_image = _require_pil()
        out: list[int] = []
        for idx, (h, w, _) in enumerate(self._shapes):
            im = pil_image.frombytes("RGB", (w, h), self.image_bytes(idx))
            out.append(_dhash_pil(im))
        return out

    def __len__(self) -> int:
        return len(self._shapes)

    @property
    def nbytes(self) -> int:
        return len(self._data)

    @property
    def is_uniform(self) -> bool:
        return self._uniform_shape is not None

    @property
    def uniform_shape(self) -> tuple[int, int, int, int] | None:
        return self._uniform_shape

    @property
    def shapes(self) -> list[tuple[int, int, int]]:
        return list(self._shapes)

    def to_bytes(self) -> bytes:
        return self._data

    def image_bytes(self, index: int) -> bytes:
        if index < 0:
            index += len(self._shapes)
        if index < 0 or index >= len(self._shapes):
            raise IndexError("LuneImage index out of range")
        h, w, c = self._shapes[index]
        start = self._offsets[index]
        return self._data[start : start + h * w * c]

    def copy_into_ptr(self, dst_ptr: int, dst_len: int) -> None:
        if dst_len != len(self._data):
            raise ValueError(f"copy_into_ptr length mismatch: got {dst_len}, expected {len(self._data)}")
        if dst_len == 0:
            return
        if dst_ptr == 0:
            raise ValueError("dst_ptr must not be null")
        ctypes.memmove(dst_ptr, self._data, dst_len)


def inspect_image_headers(blobs: Sequence[bytes]) -> list[tuple[bool, int, int, str]]:
    pil_image = _require_pil()
    out: list[tuple[bool, int, int, str]] = []
    for blob in blobs:
        raw = bytes(blob)
        fmt = _detect_format(raw)
        if fmt == "unknown":
            out.append((False, 0, 0, fmt))
            continue
        try:
            with pil_image.open(io.BytesIO(raw)) as im:
                w, h = im.size
            out.append((w > 0 and h > 0, int(w), int(h), fmt))
        except Exception:
            out.append((False, 0, 0, fmt))
    return out


def filter_image_headers(
    blobs: Sequence[bytes],
    min_width: int = 1,
    min_height: int = 1,
    max_width: int = 0,
    max_height: int = 0,
    min_aspect: float = 0.0,
    max_aspect: float = 0.0,
) -> list[bool]:
    out: list[bool] = []
    for valid, w, h, _ in inspect_image_headers(blobs):
        if not valid or w < min_width or h < min_height:
            out.append(False)
            continue
        if (max_width > 0 and w > max_width) or (max_height > 0 and h > max_height):
            out.append(False)
            continue
        aspect = w / h
        if (min_aspect > 0.0 and aspect < min_aspect) or (max_aspect > 0.0 and aspect > max_aspect):
            out.append(False)
            continue
        out.append(True)
    return out


def dhash_image_blobs(blobs: Sequence[bytes], max_pixels: int = DEFAULT_MAX_IMAGE_PIXELS) -> list[int]:
    return LuneImage.decode_batch(blobs, max_pixels=max_pixels).dhash()


def dhash_hamming(a: int, b: int) -> int:
    return (int(a) ^ int(b)).bit_count()


fused_image_preprocess_cpu: Any = None
fused_mixup_cpu: Any = None
fused_cutmix_cpu: Any = None
pack_image_shard: Any = None
ImageShardReader: Any = None
