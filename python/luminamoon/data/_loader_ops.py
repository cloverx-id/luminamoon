"""Background prefetching and staged batch helpers for DataPipeline."""

from __future__ import annotations

from collections.abc import Callable, Iterator, Mapping
import queue
import threading
from typing import Any

from .collate import _extract_text
from .packing import SequencePacker, TokenBatch
from .lune_string import LuneString


def curate_text(
    pipeline: Any,
    raw_text: str,
    *,
    batch_id: int,
    defer_dedup_stage: bool = False,
    window_seen: set[int] | None = None,
    defer_pin_commit: bool = False,
    pin_window_counts: dict[int, int] | None = None,
    pin_pending_count: int = 0,
) -> tuple[str, str | None, int | None, int | None] | None:
    """Apply clean -> quality -> read-only dedup check -> mask -> filter_fn -> dedup/minhash."""
    text: str | None = pipeline.cleaner.clean_single(raw_text) if pipeline.cleaner else raw_text
    if text is None:
        return None
    if pipeline.quality_filter is not None and not pipeline.quality_filter.is_high_quality(text):
        return None

    # Perform read-only exact-dedup lookup before filter_fn so rejected docs never pollute
    # deduplicator or MinHash state.
    dedup_text: str | None = None
    dedup_hash: int | None = None
    pre_mask_text = text
    if pipeline.deduplicator is not None:
        if pipeline.deduplicator.is_seen(pre_mask_text):
            return None
        h = pipeline.deduplicator.compute_hash_128(pre_mask_text)
        if window_seen is not None and h in window_seen:
            return None
        dedup_text = pre_mask_text
        dedup_hash = h

    out_text: str = str(pipeline.masker.mask(text)) if pipeline.masker is not None else text

    pin_hash: int | None = None
    is_pin_filter = (
        pipeline.filter_fn is not None
        and hasattr(pipeline.filter_fn, "_peek_accept")
        and hasattr(pipeline.filter_fn, "_commit_hash")
    )
    if pipeline.filter_fn is not None:
        if is_pin_filter:
            accepted, h_pin = pipeline.filter_fn._peek_accept(
                out_text,
                pending_hashes=pin_window_counts if defer_pin_commit else None,
                pending_count=pin_pending_count if defer_pin_commit else 0,
            )
            if not accepted:
                return None
            pin_hash = h_pin
        elif not pipeline.filter_fn(out_text):
            return None

    if pipeline.minhash is not None and not pipeline.minhash.is_unique(pre_mask_text):
        return None
    if pipeline.deduplicator is not None and not defer_dedup_stage:
        if not pipeline.deduplicator.is_unique(pre_mask_text, batch_id=batch_id):
            return None
        dedup_text = None
        dedup_hash = None
    if is_pin_filter and not defer_pin_commit and pin_hash is not None:
        pipeline.filter_fn._commit_hash(pin_hash)
        pin_hash = None
    return out_text, dedup_text, dedup_hash, pin_hash


def encode_text_with_eos_flag(tokenizer: Any | None, text: str, eos_token_id: int | None) -> tuple[list[int], bool]:
    """Encode `text` into token IDs and report whether `eos_token_id` was appended automatically."""
    if tokenizer is None:
        return list(text.encode("utf-8", errors="replace")), False
    ids: Any
    if hasattr(tokenizer, "encode"):
        ids = tokenizer.encode(text)
    elif callable(tokenizer):
        out = tokenizer(text)
        ids = out["input_ids"] if isinstance(out, Mapping) and "input_ids" in out else out
    else:
        raise TypeError(f"Unsupported tokenizer object: {type(tokenizer)}")
    if hasattr(ids, "ids") and not isinstance(ids, (list, tuple)):
        ids = ids.ids
    if isinstance(ids, (list, tuple)) and ids and isinstance(ids[0], (list, tuple)):
        ids = ids[0]
    result = [int(t) for t in ids]
    appended_eos = False
    if eos_token_id is not None and (not result or result[-1] != int(eos_token_id)):
        result.append(int(eos_token_id))
        appended_eos = True
    return result, appended_eos


def iter_staged_batches(
    pipeline: Any,
    mixed: Iterator[tuple[str, int, Any]],
    stop_event: threading.Event | None = None,
    window_seen: set[int] | None = None,
    pin_window_counts: dict[int, int] | None = None,
) -> Iterator[
    tuple[
        TokenBatch | list[str] | LuneString,
        list[tuple[str, int]],
        int,
        list[tuple[str, int]],
        list[tuple[str, int]],
        list[int],
        tuple[str, int, int] | None,
        dict[str, Any] | None,
        dict[str, Any] | None,
    ]
]:
    """Yield staged batches along with source refs, skipped refs, dedup/pin items, and resume snapshots."""
    seen_hashes: set[int] = window_seen if window_seen is not None else set()
    pin_seen_counts: dict[int, int] = pin_window_counts if pin_window_counts is not None else {}

    def _source_snap() -> dict[str, Any] | None:
        snap_fn = getattr(mixed, "snapshot", None)
        res = snap_fn() if callable(snap_fn) else None
        return res if isinstance(res, dict) else None

    if pipeline.tokenizer is None:
        text_buf: list[tuple[str, int, str, str | None, int | None, int | None]] = []
        skipped_refs: list[tuple[str, int]] = []
        defer_dedup = pipeline.prefetch_batches > 0
        defer_pin = True
        for name, idx, item in mixed:
            if pipeline._closed or (stop_event is not None and stop_event.is_set()):
                break
            raw = _extract_text(item, text_key=pipeline.text_key)
            with pipeline._lock:
                curated_res = (
                    pipeline._curate_text(
                        raw,
                        batch_id=pipeline._emitted_batches + 1,
                        defer_dedup_stage=defer_dedup,
                        window_seen=seen_hashes if defer_dedup else None,
                        defer_pin_commit=defer_pin,
                        pin_window_counts=pin_seen_counts if defer_pin else None,
                        pin_pending_count=sum(pin_seen_counts.values()) if defer_pin else 0,
                    )
                    if raw is not None
                    else None
                )
                if curated_res is not None:
                    if defer_dedup and curated_res[2] is not None:
                        seen_hashes.add(curated_res[2])
                    if defer_pin and curated_res[3] is not None:
                        pin_seen_counts[curated_res[3]] = pin_seen_counts.get(curated_res[3], 0) + 1
            if curated_res is None:
                skipped_refs.append((name, idx))
                continue
            curated, dedup_txt, dedup_h, pin_h = curated_res
            text_buf.append((name, idx, curated, dedup_txt, dedup_h, pin_h))
            if len(text_buf) >= pipeline.batch_size:
                refs = [(n, i) for n, i, _, _, _, _ in text_buf]
                texts = [t for _, _, t, _, _, _ in text_buf]
                dedup_items = (
                    [(dt, dh) for _, _, _, dt, dh, _ in text_buf if dt is not None and dh is not None]
                    if (defer_dedup and pipeline.deduplicator is not None)
                    else []
                )
                pin_items = [ph for _, _, _, _, _, ph in text_buf if ph is not None] if defer_pin else []
                text_buf.clear()
                use_lune = getattr(pipeline, "return_lune_string", getattr(pipeline, "return_string_tensor", False))
                payload: list[str] | LuneString = LuneString(texts) if use_lune else texts
                yield payload, refs, 0, skipped_refs, dedup_items, pin_items, None, _source_snap(), None
                skipped_refs = []
        if text_buf and not pipeline.drop_last and not pipeline._closed and (stop_event is None or not stop_event.is_set()):
            refs = [(n, i) for n, i, _, _, _, _ in text_buf]
            texts = [t for _, _, t, _, _, _ in text_buf]
            dedup_items = (
                [(dt, dh) for _, _, _, dt, dh, _ in text_buf if dt is not None and dh is not None]
                if (defer_dedup and pipeline.deduplicator is not None)
                else []
            )
            pin_items = [ph for _, _, _, _, _, ph in text_buf if ph is not None] if defer_pin else []
            text_buf.clear()
            use_lune = getattr(pipeline, "return_lune_string", getattr(pipeline, "return_string_tensor", False))
            payload = LuneString(texts) if use_lune else texts
            yield payload, refs, 0, skipped_refs, dedup_items, pin_items, None, _source_snap(), None
        return

    packer = SequencePacker(
        batch_size=pipeline.batch_size,
        seq_len=pipeline.seq_len,
        mode=pipeline.packing,
        pack_window=pipeline.pack_window,
        pad_token_id=pipeline.pad_token_id,
        ignore_index=pipeline.ignore_index,
        drop_last=pipeline.drop_last,
        device=pipeline.device,
        non_blocking=pipeline.non_blocking,
        overlap=getattr(pipeline, "overlap", 0),
        position_mode=getattr(pipeline, "position_mode", "global"),
        cont_token_id=getattr(pipeline, "cont_token_id", None),
        carry_boundary_label=getattr(pipeline, "carry_boundary_label", None),
        shift_labels=bool(getattr(pipeline, "shift_labels", True)),
    )
    pending_dedup: dict[tuple[str, int], tuple[str, int]] = {}
    pending_pins: dict[tuple[str, int], int] = {}
    skipped_refs = []
    pulled_refs: list[tuple[str, int]] = []
    saved_packer = getattr(pipeline, "_committed_packer_state", None)
    pending_straddle: tuple[str, int, int] | None = (
        pipeline._committed_concat_straddle if (pipeline.packing == "concat" and saved_packer is None) else None
    )

    def _extract_batch_dedup(batch: TokenBatch) -> list[tuple[str, int]]:
        if pipeline.deduplicator is None:
            return []
        items: list[tuple[str, int]] = []
        for ref in batch.source_refs:
            item_dedup = pending_dedup.pop(ref, None)
            if item_dedup is not None:
                items.append(item_dedup)
        return items

    def _extract_batch_pins(batch: TokenBatch) -> list[int]:
        if not pending_pins:
            return []
        items: list[int] = []
        for ref in batch.source_refs:
            h_pin = pending_pins.pop(ref, None)
            if h_pin is not None:
                items.append(h_pin)
        return items

    def _pack_state_with_dedup(p_state: dict[str, Any] | None) -> dict[str, Any] | None:
        if p_state is None and not pending_dedup and not pending_pins:
            return None
        out: dict[str, Any] = dict(p_state) if p_state is not None else {"mode": packer.mode}
        if pending_dedup:
            out["pending_dedup"] = [
                [n, int(i), txt, int(h)] for (n, i), (txt, h) in pending_dedup.items()
            ]
        if pending_pins:
            out["pending_pins"] = [
                [n, int(i), int(h)] for (n, i), h in pending_pins.items()
            ]
        return out

    if isinstance(saved_packer, Mapping):
        packer.load_state(dict(saved_packer))
        for entry in saved_packer.get("pending_dedup") or ():
            if isinstance(entry, (list, tuple)) and len(entry) == 4:
                ref_key = (str(entry[0]), int(entry[1]))
                d_txt, d_h = str(entry[2]), int(entry[3])
                pending_dedup[ref_key] = (d_txt, d_h)
                with pipeline._lock:
                    seen_hashes.add(d_h)
        for entry in saved_packer.get("pending_pins") or ():
            if isinstance(entry, (list, tuple)) and len(entry) == 3:
                ref_key = (str(entry[0]), int(entry[1]))
                p_h = int(entry[2])
                pending_pins[ref_key] = p_h
                with pipeline._lock:
                    pin_seen_counts[p_h] = pin_seen_counts.get(p_h, 0) + 1
        for batch, straddle, p_state in packer.iter_ready_batches_with_state():
            if pipeline._closed or (stop_event is not None and stop_event.is_set()):
                return
            n_toks = int(batch.attention_mask.sum().item()) if hasattr(batch.attention_mask, "sum") else 0
            dedup_items = _extract_batch_dedup(batch)
            pin_items = _extract_batch_pins(batch)
            yield batch, list(batch.source_refs), n_toks, [], dedup_items, pin_items, straddle, _source_snap(), _pack_state_with_dedup(p_state)

    for name, idx, item in mixed:
        if pipeline._closed or (stop_event is not None and stop_event.is_set()):
            break
        raw = _extract_text(item, text_key=pipeline.text_key)
        with pipeline._lock:
            curated_res = (
                pipeline._curate_text(
                    raw,
                    batch_id=pipeline._emitted_batches + 1,
                    defer_dedup_stage=True,
                    window_seen=seen_hashes,
                    defer_pin_commit=True,
                    pin_window_counts=pin_seen_counts,
                    pin_pending_count=sum(pin_seen_counts.values()),
                )
                if raw is not None
                else None
            )
        if curated_res is None:
            skipped_refs.append((name, idx))
            continue
        curated, dedup_txt, dedup_h, pin_h = curated_res
        toks, appended_eos = encode_text_with_eos_flag(pipeline.tokenizer, curated, pipeline.eos_token_id)
        if not toks:
            skipped_refs.append((name, idx))
            continue
        loss_mask = item.get("loss_mask") if isinstance(item, Mapping) else None
        if loss_mask is not None:
            loss_mask = [bool(m) for m in loss_mask]
            # Extend loss_mask across the auto-appended EOS token using the final token's supervision state.
            if appended_eos and len(loss_mask) == len(toks) - 1:
                loss_mask.append(loss_mask[-1] if loss_mask else True)
        pos_offset = 0
        if pending_straddle is not None and pending_straddle[0] == name and pending_straddle[1] == idx:
            tok_off = pending_straddle[2]
            pending_straddle = None
            if tok_off >= len(toks):
                skipped_refs.append((name, idx))
                continue
            toks = toks[tok_off:]
            if loss_mask is not None:
                loss_mask = loss_mask[tok_off:]
            pos_offset = tok_off
        if pipeline.deduplicator is not None and dedup_txt is not None and dedup_h is not None:
            with pipeline._lock:
                seen_hashes.add(dedup_h)
            pending_dedup[(name, idx)] = (dedup_txt, dedup_h)
        if pin_h is not None:
            with pipeline._lock:
                pin_seen_counts[pin_h] = pin_seen_counts.get(pin_h, 0) + 1
            pending_pins[(name, idx)] = pin_h
        pulled_refs.append((name, idx))
        packer.add_document(toks, source_name=name, row_idx=idx, pos_offset=pos_offset, loss_mask=loss_mask)
        for batch, straddle, p_state in packer.iter_ready_batches_with_state():
            n_toks = int(batch.attention_mask.sum().item()) if hasattr(batch.attention_mask, "sum") else 0
            dedup_items = _extract_batch_dedup(batch)
            consumed_refs = list(dict.fromkeys([*batch.source_refs, *pulled_refs]))
            pin_items = _extract_batch_pins(batch)
            yield (
                batch,
                consumed_refs,
                n_toks,
                skipped_refs,
                dedup_items,
                pin_items,
                straddle,
                _source_snap(),
                _pack_state_with_dedup(p_state),
            )
            skipped_refs = []
            pulled_refs = []

    if not pipeline._closed and (stop_event is None or not stop_event.is_set()):
        for batch, straddle, p_state in packer.iter_flush_batches_with_state():
            n_toks = int(batch.attention_mask.sum().item()) if hasattr(batch.attention_mask, "sum") else 0
            dedup_items = _extract_batch_dedup(batch)
            consumed_refs = list(dict.fromkeys([*batch.source_refs, *pulled_refs]))
            pin_items = _extract_batch_pins(batch)
            yield (
                batch,
                consumed_refs,
                n_toks,
                skipped_refs,
                dedup_items,
                pin_items,
                straddle,
                _source_snap(),
                _pack_state_with_dedup(p_state),
            )
            skipped_refs = []
            pulled_refs = []


def run_prefetched_batches(
    pipeline: Any,
    produce_fn: Callable[[threading.Event], Iterator[Any]],
    window_seen: set[int],
    pin_window_counts: dict[int, int] | None = None,
) -> Iterator[TokenBatch | list[str] | LuneString]:
    """Run a background producer queue while finalizing cursor, dedup, and pin state on consumer yield."""
    buf: queue.Queue[Any] = queue.Queue(maxsize=pipeline.prefetch_batches)
    stop_event = threading.Event()
    sentinel = object()
    error_holder: list[BaseException] = []

    def _producer() -> None:
        try:
            for record in produce_fn(stop_event):
                while not stop_event.is_set() and not pipeline._closed:
                    try:
                        buf.put(record, timeout=0.05)
                        break
                    except queue.Full:
                        continue
                if stop_event.is_set() or pipeline._closed:
                    break
        except BaseException as exc:
            error_holder.append(exc)
        finally:
            while True:
                try:
                    buf.put(sentinel, timeout=0.05)
                    break
                except queue.Full:
                    if stop_event.is_set() or pipeline._closed:
                        try:
                            buf.get_nowait()
                        except queue.Empty:
                            pass

    worker = threading.Thread(target=_producer, daemon=True)
    worker.start()
    try:
        while not pipeline._closed:
            try:
                item = buf.get(timeout=0.05)
            except queue.Empty:
                continue
            if item is sentinel:
                if error_holder:
                    raise error_holder[0]
                break
            payload, refs, n_toks, skipped, dedup_items, pin_items, straddle, src_state, pack_state = item
            pipeline._finalize_yielded_batch(
                refs,
                n_toks,
                skipped,
                dedup_items,
                window_seen=window_seen,
                concat_straddle=straddle,
                source_state=src_state,
                packer_state=pack_state,
                pin_items=pin_items,
                pin_window_counts=pin_window_counts,
            )
            yield payload
    finally:
        stop_event.set()
        while True:
            try:
                buf.get_nowait()
            except queue.Empty:
                break
        worker.join(timeout=2.0)


__all__ = ["curate_text", "encode_text_with_eos_flag", "iter_staged_batches", "run_prefetched_batches"]
