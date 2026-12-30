from __future__ import annotations

from collections.abc import Sequence
from typing import Any

class LuneImage:
    @staticmethod
    def from_uniform_ptr(src_ptr: int, src_len: int, batch: int, height: int, width: int) -> LuneImage: ...
    @staticmethod
    def decode_batch(blobs: Any, max_pixels: int = 67_108_864) -> LuneImage: ...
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
        ratio_max: float = 1.3333333333333333,
        seed: int = 0,
        pad_value: int = 0,
        max_pixels: int = 67_108_864,
    ) -> LuneImage: ...
    @staticmethod
    def decode_resize_files(
        paths: Sequence[str],
        out_h: int,
        out_w: int,
        mode: str = "resize",
        filter: str = "bilinear",
        resize_shorter: int = 0,
        scale_min: float = 0.08,
        scale_max: float = 1.0,
        ratio_min: float = 0.75,
        ratio_max: float = 1.3333333333333333,
        seed: int = 0,
        pad_value: int = 0,
        max_pixels: int = 67_108_864,
    ) -> LuneImage: ...
    @staticmethod
    def decode_resize_into(
        blobs: Sequence[bytes],
        dst_ptr: int,
        dst_len: int,
        out_h: int,
        out_w: int,
        mode: str = "resize",
        filter: str = "bilinear",
        resize_shorter: int = 0,
        scale_min: float = 0.08,
        scale_max: float = 1.0,
        ratio_min: float = 0.75,
        ratio_max: float = 1.3333333333333333,
        seed: int = 0,
        pad_value: int = 0,
        max_pixels: int = 67_108_864,
    ) -> None: ...
    @staticmethod
    def decode_resize_files_into(
        paths: Sequence[str],
        dst_ptr: int,
        dst_len: int,
        out_h: int,
        out_w: int,
        mode: str = "resize",
        filter: str = "bilinear",
        resize_shorter: int = 0,
        scale_min: float = 0.08,
        scale_max: float = 1.0,
        ratio_min: float = 0.75,
        ratio_max: float = 1.3333333333333333,
        seed: int = 0,
        pad_value: int = 0,
        max_pixels: int = 67_108_864,
    ) -> None: ...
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
        ratio_max: float = 1.3333333333333333,
        seed: int = 0,
        pad_value: int = 0,
    ) -> LuneImage: ...
    def dhash(self) -> list[int]: ...
    def __len__(self) -> int: ...
    @property
    def nbytes(self) -> int: ...
    @property
    def is_uniform(self) -> bool: ...
    @property
    def uniform_shape(self) -> tuple[int, int, int, int] | None: ...
    @property
    def shapes(self) -> list[tuple[int, int, int]]: ...
    @property
    def data_ptr(self) -> int: ...
    def to_bytes(self) -> bytes: ...
    def image_bytes(self, index: int) -> bytes: ...
    def copy_into_ptr(self, dst_ptr: int, dst_len: int) -> None: ...


def inspect_image_headers(blobs: Sequence[bytes]) -> list[tuple[bool, int, int, str]]: ...
def filter_image_headers(
    blobs: Sequence[bytes],
    min_width: int = 1,
    min_height: int = 1,
    max_width: int = 0,
    max_height: int = 0,
    min_aspect: float = 0.0,
    max_aspect: float = 0.0,
) -> list[bool]: ...
def dhash_image_blobs(blobs: Sequence[bytes], max_pixels: int = 67_108_864) -> list[int]: ...
def dhash_hamming(a: int, b: int) -> int: ...
def fused_image_preprocess_cpu(
    src_ptr: int,
    src_len: int,
    dst_ptr: int,
    dst_len: int,
    flip_ptr: int,
    flip_len: int,
    batch: int,
    height: int,
    width: int,
    scale0: float,
    scale1: float,
    scale2: float,
    bias0: float,
    bias1: float,
    bias2: float,
    out_mode: int,
    patch_size: int,
    out_dtype: int,
) -> None: ...
def fused_mixup_cpu(
    src_ptr: int,
    dst_ptr: int,
    nbytes: int,
    batch: int,
    sample_elems: int,
    lam: float,
    dtype_code: int,
) -> None: ...
def fused_cutmix_cpu(
    src_ptr: int,
    dst_ptr: int,
    nbytes: int,
    batch: int,
    channels: int,
    height: int,
    width: int,
    y1: int,
    y2: int,
    x1: int,
    x2: int,
    is_nhwc: bool,
    elem_bytes: int,
) -> None: ...
def pack_image_shard(
    path: str,
    blobs: Sequence[bytes],
    labels: Sequence[int],
    max_shorter: int = 0,
    filter: str = "bilinear",
    max_pixels: int = 67_108_864,
) -> int: ...


class ImageShardReader:
    def __init__(self, path: str, preload_ram: bool = True) -> None: ...
    def __len__(self) -> int: ...
    def labels(self) -> list[int]: ...
    def read_resize_into(
        self,
        indices: Sequence[int],
        dst_ptr: int,
        dst_len: int,
        out_h: int,
        out_w: int,
        mode: str = "resize",
        filter: str = "bilinear",
        resize_shorter: int = 0,
        scale_min: float = 0.08,
        scale_max: float = 1.0,
        ratio_min: float = 0.75,
        ratio_max: float = 1.3333333333333333,
        seed: int = 0,
        pad_value: int = 0,
    ) -> list[int]: ...
