"""Dual-stage RAM -> GPU lookahead prefetcher for `LuneString`, `.lune`,
external `numpy.memmap`, tokenizers, and PyTorch `DataLoader` pipelines.
"""

from __future__ import annotations

from collections import deque
from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass
import queue
import threading
from typing import Any

from .lune_string import LuneString

_SENTINEL = object()


@dataclass(frozen=True)
class PrefetchStats:
    """Snapshot of `PreTensorPrefetcher` runtime queue occupancy and configuration."""

    batches_yielded: int
    ram_queued: int
    gpu_queued: int
    device: str
    prefetch_ram: int
    prefetch_gpu: int


def _import_torch() -> Any:
    import torch

    return torch


def _to_host_tensors(obj: Any, *, pin_memory: bool, torch_mod: Any) -> Any:
    """Recursively converts `LuneString` / NumPy arrays into host PyTorch tensors."""
    if isinstance(obj, LuneString):
        t_off, t_pay = obj.to_torch_gpu(device="cpu")
        if pin_memory:
            t_off = t_off.pin_memory()
            t_pay = t_pay.pin_memory()
        return {"offsets": t_off, "payload": t_pay}

    if isinstance(obj, torch_mod.Tensor):
        if pin_memory and obj.device.type == "cpu" and not obj.is_pinned():
            return obj.pin_memory()
        return obj

    # Handle numpy.ndarray / numpy.memmap without hard-importing numpy at module load.
    if hasattr(obj, "__array_interface__") and not isinstance(obj, (bytes, bytearray)):
        flags = getattr(obj, "flags", None)
        strides = getattr(obj, "strides", None)
        if (
            (flags is not None and not getattr(flags, "writeable", True))
            or (strides is not None and any(s < 0 for s in strides))
        ):
            obj = obj.copy()
        t = torch_mod.as_tensor(obj)
        if pin_memory and t.device.type == "cpu" and not t.is_pinned():
            t = t.pin_memory()
        return t

    if isinstance(obj, dict):
        return {k: _to_host_tensors(v, pin_memory=pin_memory, torch_mod=torch_mod) for k, v in obj.items()}
    if isinstance(obj, tuple):
        return tuple(_to_host_tensors(v, pin_memory=pin_memory, torch_mod=torch_mod) for v in obj)
    if isinstance(obj, list):
        return [_to_host_tensors(v, pin_memory=pin_memory, torch_mod=torch_mod) for v in obj]
    return obj


def _move_to_device(obj: Any, device: Any, *, non_blocking: bool, torch_mod: Any) -> Any:
    if isinstance(obj, torch_mod.Tensor):
        return obj.to(device=device, non_blocking=non_blocking)
    if isinstance(obj, dict):
        return {k: _move_to_device(v, device, non_blocking=non_blocking, torch_mod=torch_mod) for k, v in obj.items()}
    if isinstance(obj, tuple):
        return tuple(_move_to_device(v, device, non_blocking=non_blocking, torch_mod=torch_mod) for v in obj)
    if isinstance(obj, list):
        return [_move_to_device(v, device, non_blocking=non_blocking, torch_mod=torch_mod) for v in obj]
    return obj


def _record_stream(obj: Any, stream: Any, torch_mod: Any) -> None:
    if isinstance(obj, torch_mod.Tensor):
        if obj.is_cuda:
            obj.record_stream(stream)
    elif isinstance(obj, dict):
        for v in obj.values():
            _record_stream(v, stream, torch_mod)
    elif isinstance(obj, (tuple, list)):
        for v in obj:
            _record_stream(v, stream, torch_mod)


class PreTensorPrefetcher:
    """Dual-stage bounded RAM -> GPU lookahead prefetcher.

    Stage 1 (background thread): pulls batches from any iterable `source` (`LuneReader`,
    `LuneString` chunks, external `numpy.memmap`, Hugging Face datasets, or PyTorch
    `DataLoader`), applies optional `transform` (e.g., an external tokenizer or image
    preprocessor), converts `LuneString` / NumPy arrays into tensors, and buffers up to
    `prefetch_ram` batches in pinned host RAM.

    Stage 2 (GPU lookahead): stages `prefetch_gpu` batches ahead onto `device` using a
    dedicated CUDA stream (`non_blocking=True`) so PCIe H2D transfers overlap with compute.
    On CPU-only machines, Stage 1 background prefetching remains active without CUDA errors.
    """

    def __init__(
        self,
        source: Iterable[Any],
        *,
        device: str | Any | None = None,
        prefetch_gpu: int = 2,
        prefetch_ram: int = 8,
        transform: Callable[[Any], Any] | None = None,
        pin_memory: bool | None = None,
    ) -> None:
        if prefetch_gpu < 0:
            raise ValueError(f"prefetch_gpu must be >= 0, got {prefetch_gpu}.")
        if prefetch_ram < 1:
            raise ValueError(f"prefetch_ram must be >= 1, got {prefetch_ram}.")

        self._torch = _import_torch()
        if device is None:
            self._device = self._torch.device("cuda" if self._torch.cuda.is_available() else "cpu")
        else:
            self._device = self._torch.device(device)

        self._is_cuda = self._device.type == "cuda" and bool(self._torch.cuda.is_available())
        self._pin_memory = bool(self._is_cuda if pin_memory is None else (pin_memory and self._is_cuda))
        self._source = source
        self._transform = transform
        self._prefetch_gpu = int(prefetch_gpu)
        self._prefetch_ram = int(prefetch_ram)

        self._ram_queue: queue.Queue[Any] = queue.Queue(maxsize=self._prefetch_ram)
        self._gpu_queue: deque[tuple[Any, Any]] = deque()
        self._stop_event = threading.Event()
        self._producer: threading.Thread | None = None
        self._stream: Any = self._torch.cuda.Stream(device=self._device) if self._is_cuda else None
        self._exhausted = False
        self._pending_error: BaseException | None = None
        self._closed = False
        self._batches_yielded = 0

    def _start_producer(self) -> None:
        if self._producer is not None:
            return
        self._producer = threading.Thread(
            target=self._produce_loop,
            name="luminamoon-ram-prefetcher",
            daemon=True,
        )
        self._producer.start()

    def _put_bounded(self, item: Any) -> bool:
        while not self._stop_event.is_set():
            try:
                self._ram_queue.put(item, timeout=0.05)
                return True
            except queue.Full:
                continue
        return False

    def _produce_loop(self) -> None:
        sent_terminal = False
        try:
            for raw_batch in self._source:
                if self._stop_event.is_set():
                    return
                item = self._transform(raw_batch) if self._transform is not None else raw_batch
                host_item = _to_host_tensors(item, pin_memory=self._pin_memory, torch_mod=self._torch)
                if not self._put_bounded(("ok", host_item)):
                    return
            sent_terminal = self._put_bounded(("done", _SENTINEL))
        except BaseException as exc:  # noqa: BLE001
            sent_terminal = self._put_bounded(("err", exc))
        finally:
            if not sent_terminal:
                try:
                    self._ram_queue.put_nowait(("done", _SENTINEL))
                except queue.Full:
                    pass

    def _stage_one_to_gpu(self) -> bool:
        if self._exhausted:
            return False
        tag, payload = self._ram_queue.get()
        if tag == "done" or (self._stop_event.is_set() and tag != "err"):
            self._exhausted = True
            return False
        if tag == "err":
            self._pending_error = payload
            self._exhausted = True
            return False

        if self._is_cuda and self._stream is not None:
            with self._torch.cuda.stream(self._stream):
                gpu_batch = _move_to_device(
                    payload, self._device, non_blocking=True, torch_mod=self._torch
                )
            ev = self._torch.cuda.Event()
            ev.record(self._stream)
            self._gpu_queue.append((gpu_batch, ev))
        elif self._device.type != "cpu":
            gpu_batch = _move_to_device(payload, self._device, non_blocking=False, torch_mod=self._torch)
            self._gpu_queue.append((gpu_batch, None))
        else:
            self._gpu_queue.append((payload, None))
        return True

    def _fill_gpu_lookahead(self) -> None:
        target = max(1, self._prefetch_gpu)
        while len(self._gpu_queue) < target and not self._exhausted:
            if not self._stage_one_to_gpu():
                break

    def stats(self) -> PrefetchStats:
        return PrefetchStats(
            batches_yielded=self._batches_yielded,
            ram_queued=self._ram_queue.qsize(),
            gpu_queued=len(self._gpu_queue),
            device=str(self._device),
            prefetch_ram=self._prefetch_ram,
            prefetch_gpu=self._prefetch_gpu,
        )

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        self._stop_event.set()
        while True:
            try:
                self._ram_queue.get_nowait()
            except queue.Empty:
                break
        try:
            self._ram_queue.put_nowait(("done", _SENTINEL))
        except queue.Full:
            pass
        if self._producer is not None and self._producer.is_alive():
            self._producer.join(timeout=1.0)
        self._gpu_queue.clear()

    def __iter__(self) -> Iterator[Any]:
        if self._closed:
            raise RuntimeError("PreTensorPrefetcher has already been closed.")
        self._start_producer()
        return self

    def __next__(self) -> Any:
        if self._closed:
            raise StopIteration
        self._start_producer()
        self._fill_gpu_lookahead()
        if not self._gpu_queue:
            err = self._pending_error
            self._pending_error = None
            self.close()
            if err is not None:
                raise err
            raise StopIteration

        batch, ev = self._gpu_queue.popleft()
        if self._is_cuda and ev is not None:
            cur_stream = self._torch.cuda.current_stream(device=self._device)
            cur_stream.wait_event(ev)
            _record_stream(batch, cur_stream, self._torch)

        # Immediately refill lookahead slot while consumer computes on `batch`.
        if self._prefetch_gpu > 0 and not self._exhausted:
            self._fill_gpu_lookahead()

        self._batches_yielded += 1
        return batch

    def __enter__(self) -> PreTensorPrefetcher:
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()


__all__ = ["PrefetchStats", "PreTensorPrefetcher"]
