from __future__ import annotations

from collections.abc import Iterable, Iterator
import threading
from typing import Any

from ._ring_codec import (
    cast_tokens_for_ring,
    encode_text_batch,
    encode_text_to_tokens,
    extract_tokens_from_item,
    finalize_ring_batch_numpy,
    finalize_ring_batch_torch,
    is_1d_token_array,
    prepare_1d_token_chunk,
    resolve_ring_dtype,
    to_torch_compatible_ring_array,
    transfer_ring_block_torch,
    try_extract_raw_text,
)


class TokenRingBuffer:
    """Contiguous token ring buffer with background prefill for streaming LM training.

    Maintains a circular reservoir of token IDs in host RAM (`int64`, `int32`, or `uint16`
    for vocab sizes up to 65,536) with batched background tokenization or local array
    streaming, optional double-buffered pinned host memory for CUDA transfers, optional EOD
    label masking (`ignore_index`) and per-document `doc_ids`, and an initial
    `auto_prefill_tokens` warmup barrier.
    """

    def __init__(
        self,
        source: Iterable[Any] | None = None,
        *,
        capacity_tokens: int = 1_000_000,
        auto_prefill_tokens: int = 500_000,
        batch_size: int = 4,
        seq_len: int = 2048,
        tokenizer: Any | None = None,
        text_key: str = "text",
        eos_token_id: int | None = None,
        pin_memory: bool = True,
        device: Any | None = None,
        producer_chunk_tokens: int = 16_384,
        tokenizer_batch_size: int = 256,
        token_dtype: Any = "int64",
        prefill_timeout: float | None = 30.0,
        mask_eod_labels: bool = False,
        return_doc_ids: bool = False,
        ignore_index: int = -100,
        append_eos: bool = True,
    ) -> None:
        if capacity_tokens <= 0:
            raise ValueError(f"capacity_tokens must be > 0, got {capacity_tokens}.")
        if auto_prefill_tokens < 0:
            raise ValueError(f"auto_prefill_tokens must be >= 0, got {auto_prefill_tokens}.")
        if batch_size <= 0 or seq_len <= 0:
            raise ValueError(f"batch_size ({batch_size}) and seq_len ({seq_len}) must be > 0.")
        if tokenizer_batch_size <= 0:
            raise ValueError(f"tokenizer_batch_size must be > 0, got {tokenizer_batch_size}.")
        if (mask_eod_labels or return_doc_ids) and eos_token_id is None:
            raise ValueError(
                "eos_token_id must be set when mask_eod_labels=True or return_doc_ids=True."
            )

        try:
            import numpy as np
        except ImportError as exc:
            raise ImportError(
                'NumPy is required for TokenRingBuffer. Install it via `pip install "luminamoon[numpy]"` or `pip install numpy`.'
            ) from exc

        self._np = np
        self._torch: Any = None
        self._cuda_available = False
        try:
            import torch

            self._torch = torch
            self._cuda_available = bool(torch.cuda.is_available())
        except ImportError:
            pass

        resolved_np_dtype, self._torch_ring_dtype = resolve_ring_dtype(
            token_dtype,
            eos_token_id,
            np_mod=np,
            torch_mod=self._torch,
        )
        self._ring_dtype = resolved_np_dtype
        self.source = source
        self.capacity_tokens = int(capacity_tokens)
        self.auto_prefill_tokens = min(int(auto_prefill_tokens), self.capacity_tokens)
        self.batch_size = int(batch_size)
        self.seq_len = int(seq_len)
        self.tokenizer = tokenizer
        self.text_key = text_key
        self.eos_token_id = eos_token_id
        self.pin_memory = bool(pin_memory)
        self.device = device
        self.producer_chunk_tokens = max(1, min(int(producer_chunk_tokens), self.capacity_tokens))
        self.tokenizer_batch_size = int(tokenizer_batch_size)
        self.token_dtype = resolved_np_dtype.name
        self.prefill_timeout = prefill_timeout
        self.mask_eod_labels = bool(mask_eod_labels)
        self.return_doc_ids = bool(return_doc_ids)
        self.ignore_index = int(ignore_index)
        self.append_eos = bool(append_eos)
        self._append_eos_id = int(eos_token_id) if (self.append_eos and eos_token_id is not None) else None
        self._batch_tok_mode: str | None = None

        self._ring = np.empty((self.capacity_tokens,), dtype=self._ring_dtype)
        self._pinned_slots: list[tuple[Any, Any]] = [(None, None), (None, None)]
        self._pinned_slot_idx: list[int] = [0]
        self._dma_lock = threading.Lock()
        self._write_lock = threading.Lock()
        self._read_pos = 0
        self._write_pos = 0
        self._size = 0
        self._total_written = 0
        self._total_read = 0
        self._eof = False
        self._error: Exception | None = None

        self._cond = threading.Condition()
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None

        if source is not None:
            self._start_producer()
            if self.auto_prefill_tokens > 0:
                try:
                    self.wait_for_prefill(
                        target_tokens=self.auto_prefill_tokens,
                        timeout=self.prefill_timeout,
                    )
                except BaseException:
                    self.close()
                    raise

    @property
    def available_tokens(self) -> int:
        """Return the number of unread tokens currently stored in the ring buffer."""
        with self._cond:
            return self._size

    @property
    def total_read_tokens(self) -> int:
        """Return cumulative tokens popped by consumers."""
        with self._cond:
            return self._total_read

    @property
    def is_eof(self) -> bool:
        """Return True if the source stream has been completely ingested."""
        with self._cond:
            return self._eof

    def _encode_text_to_tokens(self, text: str) -> list[int]:
        return encode_text_to_tokens(self.tokenizer, self._append_eos_id, text)

    def _encode_text_batch(self, texts: list[str]) -> list[int]:
        toks, self._batch_tok_mode = encode_text_batch(
            self.tokenizer, self._append_eos_id, self._batch_tok_mode, texts
        )
        return toks

    def _try_extract_raw_text(self, item: Any) -> str | None:
        return try_extract_raw_text(item, self.text_key)

    def _extract_tokens_from_item(self, item: Any) -> list[int]:
        return extract_tokens_from_item(
            item,
            tokenizer=self.tokenizer,
            text_key=self.text_key,
            eos_token_id=self._append_eos_id,
            torch_mod=self._torch,
            np_mod=self._np,
        )

    def push(self, tokens: Any) -> int:
        """Write a sequence or 1D array/tensor of token IDs into the ring buffer."""
        arr = cast_tokens_for_ring(
            tokens,
            np_mod=self._np,
            torch_mod=self._torch,
            ring_dtype=self._ring_dtype,
        )

        total = int(arr.size)
        offset = 0
        with self._write_lock:
            while offset < total and not self._stop_event.is_set():
                with self._cond:
                    while self._size >= self.capacity_tokens and not self._stop_event.is_set():
                        self._cond.wait(timeout=0.05)
                    if self._stop_event.is_set():
                        break

                    free_space = self.capacity_tokens - self._size
                    n_write = min(total - offset, free_space)
                    first_part = min(n_write, self.capacity_tokens - self._write_pos)
                    self._ring[self._write_pos : self._write_pos + first_part] = arr[
                        offset : offset + first_part
                    ]
                    second_part = n_write - first_part
                    if second_part > 0:
                        self._ring[:second_part] = arr[offset + first_part : offset + n_write]

                    self._write_pos = (self._write_pos + n_write) % self.capacity_tokens
                    self._size += n_write
                    self._total_written += n_write
                    offset += n_write
                    self._cond.notify_all()
        return offset

    def mark_eof(self) -> None:
        """Mark the manual producer stream as finished so waiting consumers exit."""
        with self._cond:
            self._eof = True
            self._cond.notify_all()

    def _start_producer(self) -> None:
        def _producer_loop() -> None:
            staging: list[int] = []
            text_batch: list[str] = []
            prefill_flush = min(
                self.producer_chunk_tokens,
                max(1024, self.auto_prefill_tokens // 4) if self.auto_prefill_tokens > 0 else self.producer_chunk_tokens,
            )

            def _flush_texts() -> None:
                if not text_batch:
                    return
                toks = self._encode_text_batch(text_batch)
                text_batch.clear()
                if toks:
                    staging.extend(toks)

            try:
                assert self.source is not None
                for item in self.source:
                    if self._stop_event.is_set():
                        break
                    raw_text = self._try_extract_raw_text(item)
                    if raw_text is not None:
                        text_batch.append(raw_text)
                        if len(text_batch) < self.tokenizer_batch_size:
                            continue
                        _flush_texts()
                    else:
                        _flush_texts()
                        if is_1d_token_array(item, np_mod=self._np, torch_mod=self._torch):
                            if staging:
                                self.push(staging)
                                staging.clear()
                            arr_1d = prepare_1d_token_chunk(
                                item,
                                np_mod=self._np,
                                torch_mod=self._torch,
                                ring_dtype=self._ring_dtype,
                                append_eos_id=self._append_eos_id,
                            )
                            if arr_1d.size > 0:
                                self.push(arr_1d)
                            continue
                        toks = self._extract_tokens_from_item(item)
                        if toks:
                            staging.extend(toks)

                    flush_limit = (
                        prefill_flush
                        if self.available_tokens < self.auto_prefill_tokens
                        else self.producer_chunk_tokens
                    )
                    if len(staging) >= flush_limit:
                        self.push(staging)
                        staging.clear()
                _flush_texts()
                if staging and not self._stop_event.is_set():
                    self.push(staging)
                    staging.clear()
            except Exception as exc:
                with self._cond:
                    self._error = exc
                    self._cond.notify_all()
            finally:
                with self._cond:
                    self._eof = True
                    self._cond.notify_all()

        self._thread = threading.Thread(target=_producer_loop, daemon=True)
        self._thread.start()

    def wait_for_prefill(
        self,
        target_tokens: int | None = None,
        timeout: float | None = 30.0,
    ) -> int:
        """Block until the buffer reaches `target_tokens` or the source hits EOF."""
        import time

        goal = (
            min(int(target_tokens), self.capacity_tokens)
            if target_tokens is not None
            else self.auto_prefill_tokens
        )
        if goal <= 0:
            return self.available_tokens

        deadline = (time.monotonic() + float(timeout)) if timeout is not None else None
        with self._cond:
            while (
                self._size < goal
                and not self._eof
                and self._error is None
                and not self._stop_event.is_set()
            ):
                remaining = (deadline - time.monotonic()) if deadline is not None else 0.05
                if deadline is not None and remaining <= 0.0:
                    break
                self._cond.wait(timeout=min(0.05, max(0.001, remaining)))

            if self._error is not None:
                raise self._error
            return self._size

    def _pop_tokens_numpy(self, num_tokens: int, *, timeout: float | None = None) -> Any:
        import time

        n_req = int(num_tokens)
        if n_req <= 0:
            raise ValueError(f"num_tokens must be > 0, got {num_tokens}.")
        if n_req > self.capacity_tokens:
            raise ValueError(
                f"Requested num_tokens ({n_req}) exceeds ring capacity ({self.capacity_tokens})."
            )

        deadline = (time.monotonic() + float(timeout)) if timeout is not None else None
        with self._cond:
            while (
                self._size < n_req
                and not self._eof
                and self._error is None
                and not self._stop_event.is_set()
            ):
                remaining = (deadline - time.monotonic()) if deadline is not None else 0.05
                if deadline is not None and remaining <= 0.0:
                    raise TimeoutError(
                        f"Timed out waiting for {n_req} tokens in TokenRingBuffer (available={self._size})."
                    )
                self._cond.wait(timeout=min(0.05, max(0.001, remaining)))

            if self._error is not None:
                raise self._error
            if self._size < n_req:
                raise StopIteration

            out = self._np.empty((n_req,), dtype=self._ring_dtype)
            first_part = min(n_req, self.capacity_tokens - self._read_pos)
            out[:first_part] = self._ring[self._read_pos : self._read_pos + first_part]
            second_part = n_req - first_part
            if second_part > 0:
                out[first_part:] = self._ring[:second_part]

            self._read_pos = (self._read_pos + n_req) % self.capacity_tokens
            self._size -= n_req
            self._total_read += n_req
            self._cond.notify_all()
        return out

    def pop_tokens(self, num_tokens: int, *, timeout: float | None = None) -> Any:
        """Pop a contiguous 1D block of `num_tokens` token IDs from the ring buffer."""
        out = self._pop_tokens_numpy(num_tokens, timeout=timeout)
        if self._torch is not None:
            src_np = to_torch_compatible_ring_array(
                out, np_mod=self._np, torch_mod=self._torch,
                ring_dtype=self._ring_dtype, torch_ring_dtype=self._torch_ring_dtype,
            )
            t = self._torch.from_numpy(src_np)
            if t.dtype != self._torch.int64:
                t = t.to(dtype=self._torch.int64)
            return t.pin_memory() if (self.pin_memory and self._cuda_available) else t
        return out

    def next_batch(
        self, batch_size: int | None = None, seq_len: int | None = None,
        *, device: Any | None = None, non_blocking: bool = True,
    ) -> tuple[Any, Any] | tuple[Any, Any, Any]:
        """Fetch the next `(x, y)` or `(x, y, doc_ids)` causal LM batch of shape `(batch_size, seq_len)`."""
        B = int(batch_size) if batch_size is not None else self.batch_size
        T = int(seq_len) if seq_len is not None else self.seq_len
        if B <= 0 or T <= 0:
            raise ValueError(f"batch_size ({B}) and seq_len ({T}) must be > 0.")
        target_dev = device if device is not None else self.device

        raw_np = self._pop_tokens_numpy(B * (T + 1))
        block_np = raw_np.reshape(B, T + 1)
        if self._torch is not None:
            block_t, pin_cpu = transfer_ring_block_torch(
                block_np, np_mod=self._np, torch_mod=self._torch, ring_dtype=self._ring_dtype,
                torch_ring_dtype=self._torch_ring_dtype, target_dev=target_dev,
                pin_memory=self.pin_memory, cuda_available=self._cuda_available,
                non_blocking=non_blocking, dma_lock=self._dma_lock,
                pinned_slots=self._pinned_slots, slot_idx_box=self._pinned_slot_idx,
            )
            return finalize_ring_batch_torch(
                block_t, torch_mod=self._torch, eos_token_id=self.eos_token_id,
                mask_eod_labels=self.mask_eod_labels, return_doc_ids=self.return_doc_ids,
                ignore_index=self.ignore_index, pin_cpu=pin_cpu,
            )

        return finalize_ring_batch_numpy(
            block_np, np_mod=self._np, eos_token_id=self.eos_token_id,
            mask_eod_labels=self.mask_eod_labels, return_doc_ids=self.return_doc_ids,
            ignore_index=self.ignore_index,
        )

    pop_batch = next_batch

    def __iter__(self) -> Iterator[tuple[Any, Any] | tuple[Any, Any, Any]]:
        while not self._stop_event.is_set():
            try:
                yield self.next_batch()
            except StopIteration:
                break

    def close(self) -> None:
        """Stop the background producer thread and wake waiting consumers."""
        self._stop_event.set()
        with self._cond:
            self._cond.notify_all()
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=2.0)

    def __enter__(self) -> TokenRingBuffer:
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self.close()


__all__ = ["TokenRingBuffer"]
