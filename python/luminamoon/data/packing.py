from __future__ import annotations

from collections.abc import Iterator, Sequence
from dataclasses import dataclass, field
from typing import Any

from ._packing_ops import (
    ContinueLaneScheduler,
    _PackedRow,
    _PackedSegment,
    import_numpy,
    pack_best_fit_rows,
    pack_pad_rows,
    row_from_state,
    row_to_state,
    segment_from_state,
    segment_to_state,
    try_import_torch,
    validate_packing_options,
)


@dataclass
class TokenBatch:
    """Packed causal-LM training batch with document-boundary and continuation metadata.

    Attributes:
        input_ids: `(B, T)` int64 input token IDs.
        labels: `(B, T)` int64 next-token targets (`ignore_index` on pad, masked tokens, and doc ends).
        doc_ids: `(B, T)` int32 document IDs per row (`0` = padding, `1..K` = distinct documents).
        position_ids: `(B, T)` int64 per-document position indices.
        cu_seqlens: list of per-row cumulative document segment lengths (`[0, l1, l1+l2, ...]`).
        attention_mask: `(B, T)` bool mask (`True` for real tokens, `False` for padding).
        source_refs: list of `(source_name, source_row_idx)` records represented in this batch.
        is_continuation: optional `(B,)` bool mask indicating lane-locked continuation rows (`mode="continue"`).
    """

    input_ids: Any
    labels: Any
    doc_ids: Any
    position_ids: Any
    cu_seqlens: list[list[int]]
    attention_mask: Any
    source_refs: list[tuple[str, int]] = field(default_factory=list)
    is_continuation: Any | None = None

    def as_xy(self) -> tuple[Any, Any]:
        """Return classic `(input_ids, labels)` pair."""
        return self.input_ids, self.labels

    def to(self, device: Any, *, non_blocking: bool = True) -> TokenBatch:
        """Move all PyTorch tensors in this batch to `device`."""
        if not hasattr(self.input_ids, "to"):
            return self
        is_cont = (
            self.is_continuation.to(device=device, non_blocking=non_blocking)
            if self.is_continuation is not None and hasattr(self.is_continuation, "to")
            else self.is_continuation
        )
        return TokenBatch(
            input_ids=self.input_ids.to(device=device, non_blocking=non_blocking),
            labels=self.labels.to(device=device, non_blocking=non_blocking),
            doc_ids=self.doc_ids.to(device=device, non_blocking=non_blocking),
            position_ids=self.position_ids.to(device=device, non_blocking=non_blocking),
            cu_seqlens=self.cu_seqlens,
            attention_mask=self.attention_mask.to(device=device, non_blocking=non_blocking),
            source_refs=self.source_refs,
            is_continuation=is_cont,
        )

    def causal_doc_mask(self, *, as_bool: bool = True, dtype: Any | None = None) -> Any:
        """Build `(B, 1, T, T)` block-diagonal causal mask isolating packed documents.

        Token `i` attends to token `j` iff `j <= i`, `doc_ids[i] == doc_ids[j]`, and `doc_ids[i] > 0`.
        Directly compatible with `luminamoon.nn.RaAttention(..., attn_mask=batch.causal_doc_mask())`.
        For O(N) SRAM-fused execution on CUDA without materializing an `(B, 1, T, T)` mask, pass
        `doc_ids=batch.doc_ids` directly to `RaAttention` or `ra_attention`.
        """
        torch_mod = try_import_torch()
        if torch_mod is not None and isinstance(self.doc_ids, torch_mod.Tensor):
            d = self.doc_ids
            B, T = d.shape
            same_doc = (d.unsqueeze(2) == d.unsqueeze(1)) & (d.unsqueeze(2) > 0)
            causal = torch_mod.tril(torch_mod.ones((T, T), dtype=torch_mod.bool, device=d.device))
            mask = (same_doc & causal.unsqueeze(0)).unsqueeze(1)
            if as_bool:
                return mask
            out_dtype = dtype if dtype is not None else torch_mod.float32
            additive = torch_mod.zeros((B, 1, T, T), dtype=out_dtype, device=d.device)
            return additive.masked_fill(~mask, float("-inf"))

        np = import_numpy()
        d_np = np.asarray(self.doc_ids)
        B, T = d_np.shape
        same_doc = (d_np[:, :, None] == d_np[:, None, :]) & (d_np[:, :, None] > 0)
        causal = np.tril(np.ones((T, T), dtype=bool))[None, :, :]
        mask_np = (same_doc & causal)[:, None, :, :]
        if as_bool:
            return mask_np
        out = np.zeros((B, 1, T, T), dtype=np.float32)
        out[~mask_np] = -np.inf
        return out


def _materialize_token_batch(
    rows: Sequence[_PackedRow],
    *,
    seq_len: int,
    pad_token_id: int = 0,
    ignore_index: int = -100,
    position_mode: str = "global",
    include_continuation: bool = False,
    device: Any | None = None,
    non_blocking: bool = True,
) -> TokenBatch:
    """Materialize a sequence of `_PackedRow` into a `TokenBatch` with document boundaries."""
    np = import_numpy()
    B = len(rows)
    T = int(seq_len)
    ign = int(ignore_index)
    chunk_local = position_mode == "chunk_local"

    input_ids = np.full((B, T), int(pad_token_id), dtype=np.int64)
    labels = np.full((B, T), ign, dtype=np.int64)
    doc_ids = np.zeros((B, T), dtype=np.int32)
    position_ids = np.zeros((B, T), dtype=np.int64)
    attention_mask = np.zeros((B, T), dtype=bool)
    is_cont_arr = np.zeros((B,), dtype=bool) if include_continuation else None
    cu_seqlens: list[list[int]] = []
    source_refs: list[tuple[str, int]] = []

    for b, row in enumerate(rows):
        if is_cont_arr is not None:
            is_cont_arr[b] = bool(row.is_continuation)
        cursor = 0
        row_cu = [0]
        for doc_idx, seg in enumerate(row.segments, start=1):
            toks = seg.tokens
            seg_len = min(len(toks), T - cursor)
            if seg_len <= 0:
                break
            end = cursor + seg_len
            arr = np.asarray(toks[:seg_len], dtype=np.int64)
            input_ids[b, cursor:end] = arr

            # Shift causal targets within this segment; mask targets by loss_mask[t + 1].
            if seg_len > 1:
                tgt = arr[1:].copy()
                if seg.loss_mask is not None:
                    lm_next = np.asarray(seg.loss_mask[1:seg_len], dtype=bool)
                    tgt[~lm_next] = ign
                labels[b, cursor : end - 1] = tgt
            if seg.next_token is not None and seg.next_loss_mask and seg_len == len(toks):
                labels[b, end - 1] = int(seg.next_token)
            if seg.prefix_mask_len > 0:
                mask_end = cursor + min(seg.prefix_mask_len, seg_len)
                labels[b, cursor:mask_end] = ign

            doc_ids[b, cursor:end] = doc_idx
            pos_start = 0 if chunk_local else seg.pos_offset
            position_ids[b, cursor:end] = np.arange(pos_start, pos_start + seg_len, dtype=np.int64)
            attention_mask[b, cursor:end] = True
            if seg.is_final:
                source_refs.append((seg.source_name, seg.row_idx))
            cursor = end
            row_cu.append(cursor)
        cu_seqlens.append(row_cu)

    torch_mod = try_import_torch()
    if torch_mod is not None:
        batch = TokenBatch(
            input_ids=torch_mod.from_numpy(input_ids),
            labels=torch_mod.from_numpy(labels),
            doc_ids=torch_mod.from_numpy(doc_ids),
            position_ids=torch_mod.from_numpy(position_ids),
            cu_seqlens=cu_seqlens,
            attention_mask=torch_mod.from_numpy(attention_mask),
            source_refs=source_refs,
            is_continuation=torch_mod.from_numpy(is_cont_arr) if is_cont_arr is not None else None,
        )
        return batch.to(device, non_blocking=non_blocking) if device is not None else batch

    return TokenBatch(
        input_ids=input_ids,
        labels=labels,
        doc_ids=doc_ids,
        position_ids=position_ids,
        cu_seqlens=cu_seqlens,
        attention_mask=attention_mask,
        source_refs=source_refs,
        is_continuation=is_cont_arr,
    )


class SequencePacker:
    """Streaming sequence packer supporting `'best_fit'`, `'concat'`, `'pad'`, and `'continue'` modes."""

    VALID_MODES = ("best_fit", "concat", "pad", "continue")
    VALID_POSITION_MODES = ("global", "chunk_local")

    def __init__(
        self,
        *,
        batch_size: int = 4,
        seq_len: int = 2048,
        mode: str = "best_fit",
        pack_window: int = 64,
        pad_token_id: int = 0,
        ignore_index: int = -100,
        drop_last: bool = False,
        device: Any | None = None,
        non_blocking: bool = True,
        overlap: int = 0,
        position_mode: str = "global",
        cont_token_id: int | None = None,
        carry_boundary_label: bool | None = None,
    ) -> None:
        validate_packing_options(
            mode=mode, valid_modes=self.VALID_MODES,
            position_mode=position_mode, valid_position_modes=self.VALID_POSITION_MODES,
            batch_size=batch_size, seq_len=seq_len, overlap=overlap, cont_token_id=cont_token_id,
        )

        self.batch_size = int(batch_size)
        self.seq_len = int(seq_len)
        self.mode = mode
        self.pack_window = max(self.batch_size, int(pack_window))
        self.pad_token_id = int(pad_token_id)
        self.ignore_index = int(ignore_index)
        self.drop_last = bool(drop_last)
        self.device = device
        self.non_blocking = bool(non_blocking)
        self.overlap = int(overlap)
        self.position_mode = position_mode
        self.cont_token_id = cont_token_id
        self.carry_boundary_label = (
            (mode == "continue") if carry_boundary_label is None else bool(carry_boundary_label)
        )

        self._window: list[_PackedSegment] = []
        self._ready_rows: list[_PackedRow] = []
        self._open_concat_row: _PackedRow = _PackedRow()
        self._continue_ready: list[list[_PackedRow]] = []
        self._continue_sched: ContinueLaneScheduler | None = (
            ContinueLaneScheduler(
                batch_size=self.batch_size,
                seq_len=self.seq_len,
                overlap=self.overlap,
                cont_token_id=self.cont_token_id,
                carry_boundary_label=self.carry_boundary_label,
            )
            if mode == "continue"
            else None
        )

    def _append_concat_segment(self, seg: _PackedSegment) -> None:
        offset = 0
        toks = seg.tokens
        lm = seg.loss_mask
        n = len(toks)
        while offset < n:
            rem = self.seq_len - self._open_concat_row.used_len
            if rem == 0:
                self._ready_rows.append(self._open_concat_row)
                self._open_concat_row = _PackedRow()
                rem = self.seq_len
            take = min(rem, n - offset)
            end = offset + take
            has_next = end < n
            next_tok = toks[end] if (self.carry_boundary_label and has_next) else (seg.next_token if not has_next else None)
            if self.carry_boundary_label and has_next:
                next_lm = True if lm is None else bool(lm[end])
            else:
                next_lm = seg.next_loss_mask if not has_next else True
            self._open_concat_row.segments.append(
                _PackedSegment(
                    tokens=toks[offset:end],
                    source_name=seg.source_name,
                    row_idx=seg.row_idx,
                    pos_offset=seg.pos_offset + offset,
                    is_final=seg.is_final and not has_next,
                    loss_mask=lm[offset:end] if lm is not None else None,
                    next_token=next_tok,
                    next_loss_mask=next_lm,
                )
            )
            self._open_concat_row.used_len += take
            offset = end
            if self._open_concat_row.used_len == self.seq_len:
                self._ready_rows.append(self._open_concat_row)
                self._open_concat_row = _PackedRow()

    @staticmethod
    def _chunk_straddle(chunk: Sequence[_PackedRow]) -> tuple[str, int, int] | None:
        if not chunk or not chunk[-1].segments:
            return None
        last_seg = chunk[-1].segments[-1]
        if not last_seg.is_final:
            return (last_seg.source_name, last_seg.row_idx, last_seg.pos_offset + len(last_seg.tokens))
        return None

    def add_document(
        self,
        tokens: Sequence[int],
        source_name: str = "default",
        row_idx: int = 0,
        *,
        pos_offset: int = 0,
        loss_mask: Sequence[bool] | None = None,
    ) -> None:
        tok_list = [int(t) for t in tokens]
        if not tok_list:
            return
        lm_list: list[bool] | None = None
        if loss_mask is not None:
            lm_list = [bool(m) for m in loss_mask]
            if len(lm_list) != len(tok_list):
                raise ValueError(
                    f"loss_mask length ({len(lm_list)}) must match tokens length ({len(tok_list)})."
                )
        seg = _PackedSegment(
            tokens=tok_list,
            source_name=source_name,
            row_idx=row_idx,
            pos_offset=int(pos_offset),
            loss_mask=lm_list,
        )
        if self._continue_sched is not None:
            self._continue_sched.enqueue(seg)
            self._continue_ready.extend(self._continue_sched.pop_full_batches())
            return
        if self.mode == "concat":
            self._append_concat_segment(seg)
            return
        self._window.append(seg)
        if len(self._window) >= self.pack_window:
            self._pack_window()

    def _pack_window(self) -> None:
        if not self._window:
            return
        if self.mode == "best_fit":
            self._ready_rows.extend(
                pack_best_fit_rows(
                    self._window,
                    self.seq_len,
                    carry_boundary_label=self.carry_boundary_label,
                )
            )
        elif self.mode == "concat":
            for seg in self._window:
                self._append_concat_segment(seg)
        else:
            self._ready_rows.extend(pack_pad_rows(self._window, self.seq_len))
        self._window.clear()

    def _materialize(self, chunk: Sequence[_PackedRow]) -> TokenBatch:
        return _materialize_token_batch(
            chunk,
            seq_len=self.seq_len,
            pad_token_id=self.pad_token_id,
            ignore_index=self.ignore_index,
            position_mode=self.position_mode,
            include_continuation=(self.mode == "continue"),
            device=self.device,
            non_blocking=self.non_blocking,
        )

    def snapshot_state(self) -> dict[str, Any] | None:
        has_cont = self._continue_sched is not None and (
            bool(self._continue_ready)
            or bool(self._continue_sched._pending)
            or any(lane is not None for lane in self._continue_sched._lanes)
        )
        if not self._window and not self._ready_rows and self._open_concat_row.used_len == 0 and not has_cont:
            return None
        return {
            "mode": self.mode,
            "window": [segment_to_state(s) for s in self._window],
            "ready_rows": [row_to_state(r) for r in self._ready_rows],
            "open_concat_row": row_to_state(self._open_concat_row) if self._open_concat_row.used_len > 0 else None,
            "continue_ready": [[row_to_state(r) for r in ch] for ch in self._continue_ready],
            "continue_sched": self._continue_sched.snapshot_state() if self._continue_sched is not None else None,
        }

    def load_state(self, state: dict[str, Any]) -> None:
        self._window = [segment_from_state(s) for s in state.get("window", ())]
        self._ready_rows = [row_from_state(r) for r in state.get("ready_rows", ())]
        raw_open = state.get("open_concat_row")
        self._open_concat_row = row_from_state(raw_open) if isinstance(raw_open, dict) else _PackedRow()
        self._continue_ready = [[row_from_state(r) for r in ch] for ch in state.get("continue_ready", ())]
        if self._continue_sched is not None and isinstance(state.get("continue_sched"), dict):
            self._continue_sched.load_state(state["continue_sched"])

    def iter_ready_batches_with_state(
        self,
    ) -> Iterator[tuple[TokenBatch, tuple[str, int, int] | None, dict[str, Any] | None]]:
        if self._continue_sched is not None:
            while True:
                chunk = self._continue_ready.pop(0) if self._continue_ready else self._continue_sched.pop_one_full_batch()
                if chunk is None:
                    break
                yield self._materialize(chunk), None, self.snapshot_state()
            return
        while len(self._ready_rows) >= self.batch_size:
            chunk = self._ready_rows[: self.batch_size]
            del self._ready_rows[: self.batch_size]
            yield self._materialize(chunk), self._chunk_straddle(chunk), self.snapshot_state()

    def iter_flush_batches_with_state(
        self,
    ) -> Iterator[tuple[TokenBatch, tuple[str, int, int] | None, dict[str, Any] | None]]:
        if self._continue_sched is not None:
            while True:
                if self._continue_ready:
                    chunk = self._continue_ready.pop(0)
                else:
                    chunk = self._continue_sched.drain_one_batch(drop_last=self.drop_last)
                if chunk is None:
                    break
                yield self._materialize(chunk), None, self.snapshot_state()
            return
        self._pack_window()
        if self.mode == "concat" and self._open_concat_row.used_len > 0:
            self._ready_rows.append(self._open_concat_row)
            self._open_concat_row = _PackedRow()
        yield from self.iter_ready_batches_with_state()
        if self._ready_rows and not self.drop_last:
            chunk = list(self._ready_rows)
            self._ready_rows.clear()
            yield self._materialize(chunk), self._chunk_straddle(chunk), self.snapshot_state()
        else:
            self._ready_rows.clear()

    def pop_ready_batches_with_meta(self) -> list[tuple[TokenBatch, tuple[str, int, int] | None]]:
        return [(batch, straddle) for batch, straddle, _ in self.iter_ready_batches_with_state()]

    def pop_ready_batches(self) -> list[TokenBatch]:
        return [batch for batch, _ in self.pop_ready_batches_with_meta()]

    def flush_with_meta(self) -> list[tuple[TokenBatch, tuple[str, int, int] | None]]:
        return [(batch, straddle) for batch, straddle, _ in self.iter_flush_batches_with_state()]

    def flush(self) -> list[TokenBatch]:
        return [batch for batch, _ in self.flush_with_meta()]


__all__ = ["SequencePacker", "TokenBatch"]
