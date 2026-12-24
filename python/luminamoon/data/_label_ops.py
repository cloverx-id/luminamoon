"""Causal label alignment verification and batch materialization helpers."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from ._packing_ops import _PackedRow, import_numpy, try_import_torch


def verify_causal_label_alignment(
    input_ids: Any,
    labels: Any,
    *,
    ignore_index: int = -100,
    min_match_ratio: float = 0.95,
) -> str:
    """Detect whether `(input_ids, labels)` are `'shifted'` (+1), `'unshifted'` (+0), or `'double_shifted'` (+2).

    Useful as a step-0 check on `(batch.input_ids, batch.labels)` (returns `'shifted'` vs
    `'unshifted'`) or inside a loss wrapper on sliced `(input_ids[:, :-1], labels[:, 1:])` to
    catch accidental double-shifting. Returns `'empty'` if all targets equal `ignore_index`,
    `'ambiguous'` if multiple alignments tie at or above `min_match_ratio` (for example on
    constant/repeating-token sequences), or `'unknown'` if none reach `min_match_ratio`.
    """
    np = import_numpy()
    inp = input_ids.detach().cpu().numpy() if hasattr(input_ids, "detach") else np.asarray(input_ids)
    lbl = labels.detach().cpu().numpy() if hasattr(labels, "detach") else np.asarray(labels)
    if inp.ndim == 0 or lbl.ndim == 0:
        raise ValueError("input_ids and labels must be at least 1D sequences, got 0D scalar.")
    if inp.shape != lbl.shape:
        raise ValueError(f"input_ids shape {inp.shape} must match labels shape {lbl.shape}.")
    if inp.ndim == 1:
        inp = inp[None, :]
        lbl = lbl[None, :]
    elif inp.ndim > 2:
        inp = inp.reshape(-1, inp.shape[-1])
        lbl = lbl.reshape(-1, lbl.shape[-1])

    ign = int(ignore_index)
    valid_all = lbl != ign
    if not bool(valid_all.any()):
        return "empty"

    seq_len = int(inp.shape[-1])
    scores: list[tuple[float, int, str]] = []
    # Offset 0: unshifted (Hugging Face AutoModelForCausalLM convention)
    r0 = float(np.mean(lbl[valid_all] == inp[valid_all]))
    scores.append((r0, int(valid_all.sum()), "unshifted"))

    # Offset 1: pre-shifted +1 (DataPipeline default / LinearCrossEntropy direct convention)
    if seq_len > 1:
        v1 = lbl[:, :-1] != ign
        if bool(v1.any()):
            r1 = float(np.mean(lbl[:, :-1][v1] == inp[:, 1:][v1]))
            scores.append((r1, int(v1.sum()), "shifted"))

    # Offset 2: double-shifted +2 (common silent bug when slicing already-shifted labels)
    if seq_len > 2:
        v2 = lbl[:, :-2] != ign
        if bool(v2.any()):
            r2 = float(np.mean(lbl[:, :-2][v2] == inp[:, 2:][v2]))
            scores.append((r2, int(v2.sum()), "double_shifted"))

    threshold = float(min_match_ratio)
    best_ratio = max(item[0] for item in scores)
    if best_ratio < threshold:
        return "unknown"
    # If multiple offsets tie at the top match ratio (e.g. constant/repeating tokens), report
    # 'ambiguous' instead of silently biasing toward the first offset in the list.
    top_matches = [item for item in scores if abs(item[0] - best_ratio) <= 1e-9]
    if len(top_matches) > 1:
        return "ambiguous"
    return top_matches[0][2]


def build_hf_inputs(batch: Any) -> dict[str, Any]:
    """Build a Hugging Face `AutoModelForCausalLM`-compatible dict with unshifted `labels`."""
    if not batch.labels_shifted:
        return {
            "input_ids": batch.input_ids,
            "attention_mask": batch.attention_mask,
            "labels": batch.labels,
            "position_ids": batch.position_ids,
        }

    ign = int(batch.ignore_index)
    torch_mod = try_import_torch()
    if torch_mod is not None and isinstance(batch.input_ids, torch_mod.Tensor):
        unshifted = batch.input_ids.clone()
        unshifted = unshifted.masked_fill(~batch.attention_mask.bool(), ign)
        if unshifted.shape[-1] > 1:
            unshifted[:, 1:] = batch.labels[:, :-1]
    else:
        np = import_numpy()
        unshifted = np.array(batch.input_ids, copy=True)
        unshifted[~np.asarray(batch.attention_mask, dtype=bool)] = ign
        if unshifted.shape[-1] > 1:
            unshifted[:, 1:] = batch.labels[:, :-1]

    return {
        "input_ids": batch.input_ids,
        "attention_mask": batch.attention_mask,
        "labels": unshifted,
        "position_ids": batch.position_ids,
    }


def materialize_token_batch(
    batch_cls: type[Any],
    rows: Sequence[_PackedRow],
    *,
    seq_len: int,
    pad_token_id: int = 0,
    ignore_index: int = -100,
    position_mode: str = "global",
    include_continuation: bool = False,
    shift_labels: bool = True,
    device: Any | None = None,
    non_blocking: bool = True,
) -> Any:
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
    base_arange = np.arange(T, dtype=np.int64)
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
            arr = toks[:seg_len] if isinstance(toks, np.ndarray) else np.asarray(toks[:seg_len], dtype=np.int64)
            input_ids[b, cursor:end] = arr

            if shift_labels:
                # Shift causal targets within this segment; mask targets by loss_mask[t + 1].
                if seg_len > 1:
                    if seg.loss_mask is None:
                        labels[b, cursor : end - 1] = arr[1:]
                    else:
                        lm = seg.loss_mask
                        lm_next = lm[1:seg_len] if isinstance(lm, np.ndarray) else np.asarray(lm[1:seg_len], dtype=bool)
                        dst = labels[b, cursor : end - 1]
                        dst[:] = arr[1:]
                        dst[~lm_next] = ign
                if seg.next_token is not None and seg.next_loss_mask and seg_len == len(toks):
                    labels[b, end - 1] = int(seg.next_token)
                if seg.prefix_mask_len > 0:
                    mask_end = cursor + min(seg.prefix_mask_len, seg_len)
                    labels[b, cursor:mask_end] = ign
            else:
                # Keep unshifted targets for models that shift labels[:, 1:] internally, while
                # masking the start of subsequent packed segments to prevent cross-document leakage.
                dst = labels[b, cursor:end]
                dst[:] = arr
                if seg.loss_mask is not None:
                    lm = seg.loss_mask
                    lm_cur = lm[:seg_len] if isinstance(lm, np.ndarray) else np.asarray(lm[:seg_len], dtype=bool)
                    dst[~lm_cur] = ign
                if doc_idx > 1:
                    dst[0] = ign
                if seg.prefix_mask_len > 0:
                    mask_start = cursor + 1
                    mask_end = cursor + min(seg.prefix_mask_len + 1, seg_len)
                    if mask_start < mask_end:
                        labels[b, mask_start:mask_end] = ign

            doc_ids[b, cursor:end] = doc_idx
            pos_start = 0 if chunk_local else seg.pos_offset
            if pos_start == 0:
                position_ids[b, cursor:end] = base_arange[:seg_len]
            else:
                position_ids[b, cursor:end] = base_arange[:seg_len] + pos_start
            attention_mask[b, cursor:end] = True
            if seg.is_final:
                source_refs.append((seg.source_name, seg.row_idx))
            cursor = end
            row_cu.append(cursor)
        cu_seqlens.append(row_cu)

    torch_mod = try_import_torch()
    if torch_mod is not None:
        batch = batch_cls(
            input_ids=torch_mod.from_numpy(input_ids),
            labels=torch_mod.from_numpy(labels),
            doc_ids=torch_mod.from_numpy(doc_ids),
            position_ids=torch_mod.from_numpy(position_ids),
            cu_seqlens=cu_seqlens,
            attention_mask=torch_mod.from_numpy(attention_mask),
            source_refs=source_refs,
            is_continuation=torch_mod.from_numpy(is_cont_arr) if is_cont_arr is not None else None,
            labels_shifted=bool(shift_labels),
            ignore_index=ign,
        )
        return batch.to(device, non_blocking=non_blocking) if device is not None else batch

    return batch_cls(
        input_ids=input_ids,
        labels=labels,
        doc_ids=doc_ids,
        position_ids=position_ids,
        cu_seqlens=cu_seqlens,
        attention_mask=attention_mask,
        source_refs=source_refs,
        is_continuation=is_cont_arr,
        labels_shifted=bool(shift_labels),
        ignore_index=ign,
    )


__all__ = ["build_hf_inputs", "materialize_token_batch", "verify_causal_label_alignment"]
