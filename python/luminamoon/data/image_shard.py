from __future__ import annotations

from collections.abc import Callable, Iterator, Sequence
from pathlib import Path
import queue
import threading
from typing import TYPE_CHECKING, Any

from ._ffi import (
    ImageShardReader as _RawImageShardReader,
    pack_image_shard as _raw_pack_image_shard,
)
from .lune_image import DEFAULT_MAX_IMAGE_PIXELS, _normalize_size

if TYPE_CHECKING:
    import torch


def pack_image_shard(
    path: str | Path,
    blobs: Sequence[bytes],
    labels: Sequence[int],
    *,
    max_shorter: int = 0,
    filter: str = "bilinear",
    max_pixels: int = DEFAULT_MAX_IMAGE_PIXELS,
) -> int:
    """Packs JPEG/PNG/WebP/BMP blobs once into a `.lune` (`raw_rgb`) vision shard.

    Set `max_shorter` (e.g. `256` or `320`) to optionally pre-resize larger images once at pack time,
    or leave `max_shorter=0` to store decoded RGB at original resolution.
    """
    if _raw_pack_image_shard is None:
        raise RuntimeError("pack_image_shard requires the native Rust extension.")
    return int(
        _raw_pack_image_shard(
            str(path),
            blobs,
            [int(x) for x in labels],
            max_shorter=int(max_shorter),
            filter=filter,
            max_pixels=int(max_pixels),
        )
    )


class ImageShardReader:
    """Reader for packed `.lune` (`raw_rgb`) vision shards without repeated image decoding."""

    def __init__(self, path: str | Path, *, preload_ram: bool = True) -> None:
        if _RawImageShardReader is None:
            raise RuntimeError("ImageShardReader requires the native Rust extension.")
        self._raw = _RawImageShardReader(str(path), preload_ram=bool(preload_ram))

    def __len__(self) -> int:
        return len(self._raw)

    def labels(self) -> list[int]:
        return self._raw.labels()

    def read_resize_to_torch(
        self,
        indices: Sequence[int],
        size: int | tuple[int, int],
        *,
        mode: str = "resize",
        filter: str = "bilinear",
        resize_shorter: int = 0,
        scale: tuple[float, float] = (0.08, 1.0),
        ratio: tuple[float, float] = (0.75, 4.0 / 3.0),
        seed: int = 0,
        pad_value: int = 0,
        pin_memory: bool = False,
        out: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Reads and crops/resizes selected shard indices directly into a `uint8` `[B, H, W, 3]` tensor."""
        import torch

        out_h, out_w = _normalize_size(size)
        idx_list = [int(i) for i in indices]
        batch = len(idx_list)

        if out is not None:
            if (
                out.device.type != "cpu"
                or out.dtype != torch.uint8
                or not out.is_contiguous()
                or tuple(out.shape) != (batch, out_h, out_w, 3)
            ):
                raise ValueError(
                    f"out buffer must be a contiguous CPU uint8 tensor of shape {(batch, out_h, out_w, 3)}"
                )
            buf = out
        else:
            use_pin = bool(pin_memory and torch.cuda.is_available())
            buf = torch.empty((batch, out_h, out_w, 3), dtype=torch.uint8, pin_memory=use_pin)

        labels = self._raw.read_resize_into(
            idx_list,
            buf.data_ptr(),
            buf.numel(),
            out_h,
            out_w,
            mode=mode,
            filter=filter,
            resize_shorter=resize_shorter,
            scale_min=float(scale[0]),
            scale_max=float(scale[1]),
            ratio_min=float(ratio[0]),
            ratio_max=float(ratio[1]),
            seed=int(seed),
            pad_value=int(pad_value),
        )
        return buf, torch.tensor(labels, dtype=torch.long)


class ImagePrefetcher:
    """Double-buffered background prefetcher that overlaps Rust Rayon decode/resize with GPU training."""

    def __init__(
        self,
        batches: Sequence[Any],
        load_fn: Callable[[Any, torch.Tensor | None], tuple[torch.Tensor, Any]],
        *,
        shape: tuple[int, int, int, int] | None = None,
        pin_memory: bool = True,
        prefetch_depth: int = 2,
    ) -> None:
        if prefetch_depth < 1:
            raise ValueError("prefetch_depth must be >= 1")
        self._batches = batches
        self._load_fn = load_fn
        self._shape = shape
        self._pin_memory = pin_memory
        self._prefetch_depth = int(prefetch_depth)

    def __iter__(self) -> Iterator[tuple[torch.Tensor, Any]]:
        import torch

        q: queue.Queue[tuple[torch.Tensor, Any] | BaseException | None] = queue.Queue(
            maxsize=self._prefetch_depth
        )
        stop_event = threading.Event()
        use_pin = bool(self._pin_memory and torch.cuda.is_available())

        buffers: list[torch.Tensor] | None = None
        if self._shape is not None:
            buffers = [
                torch.empty(self._shape, dtype=torch.uint8, pin_memory=use_pin)
                for _ in range(self._prefetch_depth + 1)
            ]

        def _worker() -> None:
            try:
                for step, batch_spec in enumerate(self._batches):
                    if stop_event.is_set():
                        break
                    slot = buffers[step % len(buffers)] if buffers is not None else None
                    item = self._load_fn(batch_spec, slot)
                    q.put(item)
            except BaseException as exc:
                q.put(exc)
            finally:
                q.put(None)

        thread = threading.Thread(target=_worker, daemon=True)
        thread.start()
        try:
            while True:
                item = q.get()
                if item is None:
                    break
                if isinstance(item, BaseException):
                    raise item
                yield item
        finally:
            stop_event.set()
            while thread.is_alive():
                try:
                    q.get_nowait()
                except queue.Empty:
                    pass
                thread.join(timeout=0.05)


__all__ = [
    "ImagePrefetcher",
    "ImageShardReader",
    "pack_image_shard",
]
