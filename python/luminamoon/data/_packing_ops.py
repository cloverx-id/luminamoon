"""Internal row-packing, continuation-lane, and option-validation helpers."""

from __future__ import annotations

from collections import deque
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any


def import_numpy() -> Any:
    try:
        import numpy as np
    except ImportError as exc:
        raise ImportError(
            'NumPy is required for sequence packing. Install it via `pip install "luminamoon[numpy]"` or `pip install numpy`.'
        ) from exc
    return np


def try_import_torch() -> Any | None:
    try:
        import torch

        return torch
    except ImportError:
        return None


@dataclass
class _PackedSegment:
    tokens: list[int]
    source_name: str
    row_idx: int
    pos_offset: int = 0
    is_final: bool = True
    loss_mask: list[bool] | None = None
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
        next_tok = seg.tokens[end] if (carry_boundary_label and has_next) else (seg.next_token if not has_next else None)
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
        if seg.tokens:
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
        if not seg.tokens:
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
            chunk_toks = ([cont_tok] + toks[start:end]) if cont_tok is not None else toks[start:end]
            chunk_lm = None if lm is None else (([False] + lm[start:end]) if has_cont else lm[start:end])
            # Mask prefix targets already supervised in the prior chunk (and the cont_token_id slot).
            prefix_mask = (1 if has_cont else 0) + (ov if self.carry_boundary_label else max(ov - 1, 0))
            # Align real document tokens to their true document offsets when a continuation token is prepended.
            pos_off = seg.pos_offset + start - (1 if has_cont else 0)
        else:
            take_new = min(self.seq_len, total - lane.offset)
            start = lane.offset
            end = lane.offset + take_new
            chunk_toks = toks[start:end]
            chunk_lm = None if lm is None else lm[start:end]
            prefix_mask = 0
            pos_off = seg.pos_offset + start

        has_next = end < total
        next_tok = toks[end] if (self.carry_boundary_label and has_next) else (seg.next_token if not has_next else None)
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

    def pop_full_batches(self) -> list[list[_PackedRow]]:
        batches: list[list[_PackedRow]] = []
        while True:
            self._fill_empty_lanes()
            if not all(lane is not None for lane in self._lanes):
                break
            batches.append([self._step_lane(i) for i in range(self.batch_size)])
        return batches

    def drain(self, *, drop_last: bool) -> list[list[_PackedRow]]:
        batches = self.pop_full_batches()
        if drop_last:
            self._pending.clear()
            self._lanes = [None] * self.batch_size
            return batches
        while True:
            self._fill_empty_lanes()
            if not any(lane is not None for lane in self._lanes):
                break
            # Preserve lane indices during flush so stateful models do not mix state across lanes.
            batches.append([self._step_lane(i) for i in range(self.batch_size)])
        return batches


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
    "split_long_segment",
    "try_import_torch",
    "validate_packing_options",
]
