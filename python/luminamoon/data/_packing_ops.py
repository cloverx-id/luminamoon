"""Internal row-packing, continuation-lane, and option-validation helpers."""

from __future__ import annotations

from collections import deque
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any


_NUMPY_MOD: Any = None
_TORCH_SENTINEL: Any = object()
_TORCH_MOD: Any = _TORCH_SENTINEL


def import_numpy() -> Any:
    global _NUMPY_MOD
    if _NUMPY_MOD is not None:
        return _NUMPY_MOD
    try:
        import numpy as np
    except ImportError as exc:
        raise ImportError(
            'NumPy is required for sequence packing. Install it via `pip install "luminamoon[numpy]"` or `pip install numpy`.'
        ) from exc
    _NUMPY_MOD = np
    return np


def try_import_torch() -> Any | None:
    global _TORCH_MOD
    if _TORCH_MOD is not _TORCH_SENTINEL:
        return _TORCH_MOD
    try:
        import torch

        _TORCH_MOD = torch
    except ImportError:
        _TORCH_MOD = None
    return _TORCH_MOD


def _to_1d_array(values: Any, dtype: Any) -> Any:
    np = import_numpy()
    raw = values.detach().cpu().numpy() if hasattr(values, "detach") else values
    # Always copy so caller-owned mutable arrays cannot mutate buffered segments in place.
    arr = np.array(raw, dtype=dtype, copy=True)
    return arr if arr.ndim == 1 else arr.ravel()


def to_int64_array(tokens: Any) -> Any:
    return _to_1d_array(tokens, import_numpy().int64)


def to_bool_array(mask: Any) -> Any:
    return _to_1d_array(mask, import_numpy().bool_)


@dataclass
class _PackedSegment:
    tokens: Any
    source_name: str
    row_idx: int
    pos_offset: int = 0
    is_final: bool = True
    loss_mask: Any | None = None
    next_token: int | None = None
    next_loss_mask: bool = True
    prefix_mask_len: int = 0
    is_continuation: bool = False


@dataclass
class _PackedRow:
    segments: list[_PackedSegment] = field(default_factory=list)
    used_len: int = 0
    is_continuation: bool = False


@dataclass
class _ContinueLane:
    seg: _PackedSegment
    offset: int = 0
    chunk_index: int = 0


def segment_to_state(seg: _PackedSegment) -> dict[str, Any]:
    toks = seg.tokens.tolist() if hasattr(seg.tokens, "tolist") else [int(t) for t in seg.tokens]
    lm = None if seg.loss_mask is None else (
        seg.loss_mask.tolist() if hasattr(seg.loss_mask, "tolist") else list(seg.loss_mask)
    )
    return {
        "tokens": toks, "source_name": seg.source_name, "row_idx": int(seg.row_idx),
        "pos_offset": int(seg.pos_offset), "is_final": bool(seg.is_final), "loss_mask": lm,
        "next_token": int(seg.next_token) if seg.next_token is not None else None,
        "next_loss_mask": bool(seg.next_loss_mask), "prefix_mask_len": int(seg.prefix_mask_len),
        "is_continuation": bool(seg.is_continuation),
    }


def segment_from_state(data: dict[str, Any]) -> _PackedSegment:
    lm = data.get("loss_mask")
    nt = data.get("next_token")
    return _PackedSegment(
        tokens=to_int64_array(data["tokens"]),
        source_name=str(data["source_name"]),
        row_idx=int(data["row_idx"]),
        pos_offset=int(data.get("pos_offset", 0)),
        is_final=bool(data.get("is_final", True)),
        loss_mask=to_bool_array(lm) if lm is not None else None,
        next_token=int(nt) if nt is not None else None,
        next_loss_mask=bool(data.get("next_loss_mask", True)),
        prefix_mask_len=int(data.get("prefix_mask_len", 0)),
        is_continuation=bool(data.get("is_continuation", False)),
    )


def row_to_state(row: _PackedRow) -> dict[str, Any]:
    return {
        "segments": [segment_to_state(s) for s in row.segments],
        "used_len": int(row.used_len),
        "is_continuation": bool(row.is_continuation),
    }


def row_from_state(data: dict[str, Any]) -> _PackedRow:
    return _PackedRow(
        segments=[segment_from_state(s) for s in data.get("segments", ())],
        used_len=int(data.get("used_len", 0)),
        is_continuation=bool(data.get("is_continuation", False)),
    )


def split_long_segment(
    seg: _PackedSegment,
    max_len: int,
    *,
    carry_boundary_label: bool = False,
) -> list[_PackedSegment]:
    if len(seg.tokens) <= max_len:
        return [seg]
    chunks: list[_PackedSegment] = []
    start = 0
    total = len(seg.tokens)
    lm = seg.loss_mask
    while start < total:
        end = min(start + max_len, total)
        has_next = end < total
        next_tok = int(seg.tokens[end]) if (carry_boundary_label and has_next) else (seg.next_token if not has_next else None)
        if carry_boundary_label and has_next:
            next_lm = True if lm is None else bool(lm[end])
        else:
            next_lm = seg.next_loss_mask if not has_next else True
        chunks.append(
            _PackedSegment(
                tokens=seg.tokens[start:end],
                source_name=seg.source_name,
                row_idx=seg.row_idx,
                pos_offset=seg.pos_offset + start,
                is_final=seg.is_final and not has_next,
                loss_mask=lm[start:end] if lm is not None else None,
                next_token=next_tok,
                next_loss_mask=next_lm,
            )
        )
        start = end
    return chunks


def pack_best_fit_rows(
    segments: Sequence[_PackedSegment],
    seq_len: int,
    *,
    carry_boundary_label: bool = False,
) -> list[_PackedRow]:
    """Best-Fit Decreasing bin packing: avoids intra-window splits for docs <= seq_len."""
    expanded: list[_PackedSegment] = []
    for seg in segments:
        if len(seg.tokens) > 0:
            expanded.extend(split_long_segment(seg, seq_len, carry_boundary_label=carry_boundary_label))

    # Stable sort descending by length so longer documents anchor bins first.
    ordered = sorted(expanded, key=lambda s: len(s.tokens), reverse=True)
    rows: list[_PackedRow] = []
    rem_caps: list[int] = []

    for seg in ordered:
        seg_len = len(seg.tokens)
        best_idx = -1
        best_rem = seq_len + 1
        for idx, rem in enumerate(rem_caps):
            if seg_len <= rem < best_rem:
                best_rem = rem
                best_idx = idx
        if best_idx >= 0:
            rows[best_idx].segments.append(seg)
            rows[best_idx].used_len += seg_len
            rem_caps[best_idx] -= seg_len
        else:
            rows.append(_PackedRow(segments=[seg], used_len=seg_len))
            rem_caps.append(seq_len - seg_len)
    return rows


def pack_pad_rows(segments: Sequence[_PackedSegment], seq_len: int) -> list[_PackedRow]:
    rows: list[_PackedRow] = []
    for seg in segments:
        if len(seg.tokens) == 0:
            continue
        clipped = seg.tokens[:seq_len]
        lm = seg.loss_mask[:seq_len] if seg.loss_mask is not None else None
        rows.append(
            _PackedRow(
                segments=[
                    _PackedSegment(
                        tokens=clipped,
                        source_name=seg.source_name,
                        row_idx=seg.row_idx,
                        pos_offset=seg.pos_offset,
                        loss_mask=lm,
                    )
                ],
                used_len=len(clipped),
            )
        )
    return rows


class ContinueLaneScheduler:
    """Lane-locked FIFO scheduler keeping long-document chunks on the same batch row."""

    def __init__(
        self,
        *,
        batch_size: int,
        seq_len: int,
        overlap: int = 0,
        cont_token_id: int | None = None,
        carry_boundary_label: bool = True,
    ) -> None:
        self.batch_size = int(batch_size)
        self.seq_len = int(seq_len)
        self.overlap = int(overlap)
        self.cont_token_id = None if cont_token_id is None else int(cont_token_id)
        self.carry_boundary_label = bool(carry_boundary_label)
        self._pending: deque[_PackedSegment] = deque()
        self._lanes: list[_ContinueLane | None] = [None] * self.batch_size

    def enqueue(self, seg: _PackedSegment) -> None:
        self._pending.append(seg)

    def _fill_empty_lanes(self) -> None:
        for i in range(self.batch_size):
            if self._lanes[i] is None and self._pending:
                self._lanes[i] = _ContinueLane(seg=self._pending.popleft(), offset=0, chunk_index=0)

    def _step_lane(self, idx: int) -> _PackedRow:
        lane = self._lanes[idx]
        if lane is None:
            return _PackedRow(segments=[], used_len=0, is_continuation=False)

        seg = lane.seg
        toks = seg.tokens
        lm = seg.loss_mask
        total = len(toks)
        is_cont = lane.chunk_index > 0

        if is_cont:
            ov = min(self.overlap, lane.offset)
            cont_tok = self.cont_token_id
            has_cont = cont_tok is not None
            max_new = self.seq_len - ov - (1 if has_cont else 0)
            take_new = min(max_new, total - lane.offset)
            start = lane.offset - ov
            end = lane.offset + take_new
            if cont_tok is not None:
                np = import_numpy()
                chunk_toks = np.concatenate((np.array([cont_tok], dtype=np.int64), toks[start:end]))
                chunk_lm = (
                    None
                    if lm is None
                    else np.concatenate((np.array([False], dtype=np.bool_), lm[start:end]))
                )
            else:
                chunk_toks = toks[start:end]
                chunk_lm = None if lm is None else lm[start:end]
            # Mask prefix targets already supervised in the prior chunk (and the cont_token_id slot).
            prefix_mask = (1 if has_cont else 0) + (ov if self.carry_boundary_label else max(ov - 1, 0))
            # Align real document tokens to their true document offsets when a continuation token is prepended.
            pos_off = max(0, seg.pos_offset + start - (1 if has_cont else 0))
        else:
            take_new = min(self.seq_len, total - lane.offset)
            start = lane.offset
            end = lane.offset + take_new
            chunk_toks = toks[start:end]
            chunk_lm = None if lm is None else lm[start:end]
            prefix_mask = 0
            pos_off = seg.pos_offset + start

        has_next = end < total
        next_tok = int(toks[end]) if (self.carry_boundary_label and has_next) else (seg.next_token if not has_next else None)
        if self.carry_boundary_label and has_next:
            next_lm = True if lm is None else bool(lm[end])
        else:
            next_lm = seg.next_loss_mask if not has_next else True

        chunk_seg = _PackedSegment(
            tokens=chunk_toks,
            source_name=seg.source_name,
            row_idx=seg.row_idx,
            pos_offset=pos_off,
            is_final=seg.is_final and not has_next,
            loss_mask=chunk_lm,
            next_token=next_tok,
            next_loss_mask=next_lm,
            prefix_mask_len=prefix_mask,
            is_continuation=is_cont,
        )
        lane.offset = end
        lane.chunk_index += 1
        if not has_next:
            self._lanes[idx] = None
        return _PackedRow(segments=[chunk_seg], used_len=len(chunk_toks), is_continuation=is_cont)

    def pop_one_full_batch(self) -> list[_PackedRow] | None:
        self._fill_empty_lanes()
        if not all(lane is not None for lane in self._lanes):
            return None
        return [self._step_lane(i) for i in range(self.batch_size)]

    def pop_full_batches(self) -> list[list[_PackedRow]]:
        batches: list[list[_PackedRow]] = []
        while True:
            batch = self.pop_one_full_batch()
            if batch is None:
                break
            batches.append(batch)
        return batches

    def drain_one_batch(self, *, drop_last: bool) -> list[_PackedRow] | None:
        full = self.pop_one_full_batch()
        if full is not None:
            return full
        if drop_last:
            self._pending.clear()
            self._lanes = [None] * self.batch_size
            return None
        self._fill_empty_lanes()
        if not any(lane is not None for lane in self._lanes):
            return None
        # Preserve lane indices during flush so stateful models do not mix state across lanes.
        return [self._step_lane(i) for i in range(self.batch_size)]

    def drain(self, *, drop_last: bool) -> list[list[_PackedRow]]:
        batches: list[list[_PackedRow]] = []
        while True:
            batch = self.drain_one_batch(drop_last=drop_last)
            if batch is None:
                break
            batches.append(batch)
        return batches

    def snapshot_state(self) -> dict[str, Any]:
        return {
            "pending": [segment_to_state(s) for s in self._pending],
            "lanes": [
                None
                if lane is None
                else {
                    "seg": segment_to_state(lane.seg),
                    "offset": int(lane.offset),
                    "chunk_index": int(lane.chunk_index),
                }
                for lane in self._lanes
            ],
        }

    def load_state(self, state: dict[str, Any]) -> None:
        self._pending = deque(segment_from_state(s) for s in state.get("pending", ()))
        raw_lanes = state.get("lanes") or []
        if any(item is not None for item in raw_lanes[self.batch_size :]):
            raise ValueError(f"Active continue-lane state exceeds batch_size={self.batch_size}.")
        lanes: list[_ContinueLane | None] = [None] * self.batch_size
        for idx, item in enumerate(raw_lanes[: self.batch_size]):
            if item is not None:
                seg = segment_from_state(item["seg"])
                offset = int(item.get("offset", 0))
                chunk_index = int(item.get("chunk_index", 0))
                if offset < 0 or offset >= len(seg.tokens):
                    raise ValueError(f"Invalid continue-lane offset {offset} for length {len(seg.tokens)}.")
                if chunk_index < 0 or (chunk_index > 0 and offset == 0):
                    raise ValueError(f"Invalid continue-lane state: chunk_index={chunk_index}, offset={offset}.")
                lanes[idx] = _ContinueLane(seg=seg, offset=offset, chunk_index=chunk_index)
        self._lanes = lanes


def validate_packing_options(
    *,
    mode: str,
    valid_modes: Sequence[str],
    position_mode: str,
    valid_position_modes: Sequence[str],
    batch_size: int,
    seq_len: int,
    overlap: int,
    cont_token_id: int | None,
) -> None:
    if mode not in valid_modes:
        raise ValueError(f"Unsupported packing mode '{mode}'. Expected one of {tuple(valid_modes)}.")
    if position_mode not in valid_position_modes:
        raise ValueError(
            f"Unsupported position_mode '{position_mode}'. Expected one of {tuple(valid_position_modes)}."
        )
    if isinstance(batch_size, bool) or isinstance(seq_len, bool) or batch_size <= 0 or seq_len <= 0:
        raise ValueError(f"batch_size ({batch_size}) and seq_len ({seq_len}) must be > 0.")
    if isinstance(overlap, bool) or not isinstance(overlap, int) or overlap < 0:
        raise ValueError(f"overlap must be a non-negative integer, got {overlap!r}.")
    if cont_token_id is not None and (
        isinstance(cont_token_id, bool) or not isinstance(cont_token_id, int) or cont_token_id < 0
    ):
        raise ValueError(f"cont_token_id must be a non-negative integer or None, got {cont_token_id!r}.")
    prefix_slots = overlap + (1 if cont_token_id is not None else 0)
    if mode == "continue" and prefix_slots >= seq_len:
        raise ValueError(f"overlap ({overlap}) plus optional cont_token_id slot must be < seq_len ({seq_len}).")
    if mode != "continue" and (overlap > 0 or cont_token_id is not None):
        raise ValueError("overlap and cont_token_id are only supported with mode='continue'.")


__all__ = [
    "ContinueLaneScheduler",
    "_PackedRow",
    "_PackedSegment",
    "import_numpy",
    "pack_best_fit_rows",
    "pack_pad_rows",
    "row_from_state",
    "row_to_state",
    "segment_from_state",
    "segment_to_state",
    "split_long_segment",
    "to_bool_array",
    "to_int64_array",
    "try_import_torch",
    "validate_packing_options",
]
