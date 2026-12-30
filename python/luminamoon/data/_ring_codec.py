"""Tokenization, array casting, and batch-construction helpers for TokenRingBuffer."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from .collate import _extract_text
from .lune_string import LuneString


def resolve_ring_dtype(
    token_dtype: Any,
    eos_token_id: int | None,
    *,
    np_mod: Any,
    torch_mod: Any,
) -> tuple[Any, Any]:
    """Validate and resolve `(numpy_dtype, torch_dtype)` for TokenRingBuffer."""
    resolved = np_mod.dtype(token_dtype)
    if resolved not in (np_mod.dtype(np_mod.int64), np_mod.dtype(np_mod.int32), np_mod.dtype(np_mod.uint16)):
        raise ValueError(
            f"token_dtype must be 'int64', 'int32', or 'uint16', got {token_dtype!r}."
        )
    if (
        resolved == np_mod.dtype(np_mod.uint16)
        and eos_token_id is not None
        and not (0 <= int(eos_token_id) <= 65_535)
    ):
        raise ValueError(f"eos_token_id ({eos_token_id}) out of uint16 range [0, 65535].")

    torch_dtype: Any = None
    if torch_mod is not None:
        if resolved == np_mod.dtype(np_mod.uint16):
            torch_dtype = getattr(torch_mod, "uint16", torch_mod.int32)
        elif resolved == np_mod.dtype(np_mod.int32):
            torch_dtype = torch_mod.int32
        else:
            torch_dtype = torch_mod.int64
    return resolved, torch_dtype


def cast_tokens_for_ring(
    tokens: Any,
    *,
    np_mod: Any,
    torch_mod: Any,
    ring_dtype: Any,
) -> Any:
    """Convert a token Tensor/ndarray/sequence into a 1D array of `ring_dtype` with uint16 bounds checks."""
    if torch_mod is not None and isinstance(tokens, torch_mod.Tensor):
        raw = tokens.detach().cpu().contiguous().numpy().reshape(-1)
    elif isinstance(tokens, np_mod.ndarray):
        raw = tokens.reshape(-1)
    else:
        raw = np_mod.asarray(tokens).reshape(-1)

    if raw.size > 0 and raw.dtype.kind not in ("u", "i"):
        raise ValueError(f"TokenRingBuffer requires integer token IDs, got dtype {raw.dtype}.")

    if ring_dtype == np_mod.dtype(np_mod.uint16) and raw.size > 0 and raw.dtype != ring_dtype:
        lo = int(raw.min())
        hi = int(raw.max())
        if lo < 0 or hi > 65_535:
            raise ValueError(
                f"Token IDs [{lo}, {hi}] out of uint16 range [0, 65535]; use token_dtype='int32' or 'int64'."
            )
    elif ring_dtype == np_mod.dtype(np_mod.int32) and raw.size > 0 and raw.dtype != ring_dtype:
        lo = int(raw.min())
        hi = int(raw.max())
        if lo < -(1 << 31) or hi > (1 << 31) - 1:
            raise ValueError(
                f"Token IDs [{lo}, {hi}] out of int32 range [-2147483648, 2147483647]; use token_dtype='int64'."
            )
    return raw.astype(ring_dtype, copy=False)


def finalize_ring_batch_torch(
    block_t: Any,
    *,
    torch_mod: Any,
    eos_token_id: int | None,
    mask_eod_labels: bool,
    return_doc_ids: bool,
    ignore_index: int,
    pin_cpu: bool = False,
) -> tuple[Any, Any] | tuple[Any, Any, Any]:
    """Slice `(B, T+1)` into causal `(x, y)` or `(x, y, doc_ids)` with optional EOD label masking."""
    if block_t.dtype != torch_mod.int64:
        block_t = block_t.to(dtype=torch_mod.int64)
    x = block_t[:, :-1].contiguous()
    y = block_t[:, 1:].contiguous()
    if mask_eod_labels and eos_token_id is not None:
        y = y.masked_fill(x == int(eos_token_id), int(ignore_index))

    if return_doc_ids:
        assert eos_token_id is not None
        doc_ids = torch_mod.ones(x.shape, dtype=torch_mod.int32, device=x.device)
        if x.shape[1] > 1:
            doc_ids[:, 1:] = (
                (x[:, :-1] == int(eos_token_id)).to(torch_mod.int32).cumsum(dim=-1) + 1
            )
        if pin_cpu:
            x = x.pin_memory()
            y = y.pin_memory()
            doc_ids = doc_ids.pin_memory()
        return x, y, doc_ids

    if pin_cpu:
        x = x.pin_memory()
        y = y.pin_memory()
    return x, y


def prepare_1d_token_chunk(
    item: Any,
    *,
    np_mod: Any,
    torch_mod: Any,
    ring_dtype: Any,
    append_eos_id: int | None,
) -> Any:
    """Convert a 1D array/tensor into `ring_dtype`, optionally appending `append_eos_id`."""
    arr_1d = cast_tokens_for_ring(item, np_mod=np_mod, torch_mod=torch_mod, ring_dtype=ring_dtype)
    if arr_1d.size == 0 or append_eos_id is None or int(arr_1d[-1]) == int(append_eos_id):
        return arr_1d
    return np_mod.concatenate([arr_1d, np_mod.array([int(append_eos_id)], dtype=ring_dtype)])


def is_1d_token_array(item: Any, *, np_mod: Any, torch_mod: Any) -> bool:
    """Return True when `item` is a 1D NumPy ndarray or PyTorch Tensor eligible for zero-list push."""
    return (isinstance(item, np_mod.ndarray) and item.ndim == 1) or (
        torch_mod is not None and isinstance(item, torch_mod.Tensor) and item.ndim == 1
    )


def to_torch_compatible_ring_array(
    arr_np: Any,
    *,
    np_mod: Any,
    torch_mod: Any,
    ring_dtype: Any,
    torch_ring_dtype: Any,
) -> Any:
    """Cast uint16 ring arrays to int32 when the installed PyTorch build lacks torch.uint16."""
    if ring_dtype == np_mod.dtype(np_mod.uint16) and torch_ring_dtype != getattr(
        torch_mod, "uint16", None
    ):
        return arr_np.astype(np_mod.int32, copy=False)
    return arr_np


def transfer_ring_block_torch(
    block_np: Any,
    *,
    np_mod: Any,
    torch_mod: Any,
    ring_dtype: Any,
    torch_ring_dtype: Any,
    target_dev: Any | None,
    pin_memory: bool,
    cuda_available: bool,
    non_blocking: bool,
    dma_lock: Any,
    pinned_slots: list[tuple[Any, Any]],
    slot_idx_box: list[int],
) -> tuple[Any, bool]:
    """Transfer `(B, T+1)` NumPy block to a PyTorch tensor (using double-buffered pinned DMA for CUDA)."""
    B, T1 = block_np.shape
    is_cuda_target = target_dev is not None and (
        (isinstance(target_dev, str) and target_dev.startswith("cuda"))
        or (getattr(target_dev, "type", None) == "cuda")
    )
    src_np = to_torch_compatible_ring_array(
        block_np,
        np_mod=np_mod,
        torch_mod=torch_mod,
        ring_dtype=ring_dtype,
        torch_ring_dtype=torch_ring_dtype,
    )
    if is_cuda_target and pin_memory and cuda_available:
        with dma_lock:
            slot_idx = slot_idx_box[0] & 1
            slot_idx_box[0] ^= 1
            pinned_buf, last_ev = pinned_slots[slot_idx]
            if last_ev is not None:
                last_ev.synchronize()
            if (
                pinned_buf is None
                or tuple(pinned_buf.shape) != (B, T1)
                or pinned_buf.dtype != torch_ring_dtype
            ):
                pinned_buf = torch_mod.empty((B, T1), dtype=torch_ring_dtype, pin_memory=True)
            pinned_buf.copy_(torch_mod.from_numpy(src_np))
            with torch_mod.cuda.device(target_dev):
                dev_block = pinned_buf.to(device=target_dev, non_blocking=bool(non_blocking))
                ev = torch_mod.cuda.Event()
                ev.record()
            pinned_slots[slot_idx] = (pinned_buf, ev)
        return dev_block, False

    block_t = torch_mod.from_numpy(src_np)
    if target_dev is not None:
        block_t = block_t.to(device=target_dev, non_blocking=bool(non_blocking))
    return block_t, (target_dev is None and pin_memory and cuda_available)


def finalize_ring_batch_numpy(
    block_np: Any,
    *,
    np_mod: Any,
    eos_token_id: int | None,
    mask_eod_labels: bool,
    return_doc_ids: bool,
    ignore_index: int,
) -> tuple[Any, Any] | tuple[Any, Any, Any]:
    """NumPy-only causal `(x, y)` or `(x, y, doc_ids)` batch finalizer."""
    x = block_np[:, :-1].copy()
    if mask_eod_labels and eos_token_id is not None:
        y = block_np[:, 1:].astype(np_mod.int64, copy=True)
        y[x == int(eos_token_id)] = int(ignore_index)
    else:
        y = block_np[:, 1:].copy()

    if return_doc_ids:
        assert eos_token_id is not None
        doc_ids = np_mod.ones(x.shape, dtype=np_mod.int32)
        if x.shape[1] > 1:
            doc_ids[:, 1:] = (
                np_mod.cumsum((x[:, :-1] == int(eos_token_id)).astype(np_mod.int32), axis=-1) + 1
            )
        return x, y, doc_ids
    return x, y


def encode_text_to_tokens(tokenizer: Any, eos_token_id: int | None, text: str) -> list[int]:
    if not text:
        return []
    if tokenizer is not None:
        if hasattr(tokenizer, "encode"):
            try:
                encoded: Any = tokenizer.encode(text, add_special_tokens=False)
            except TypeError:
                encoded = tokenizer.encode(text)
        elif callable(tokenizer):
            try:
                res: Any = tokenizer(text, add_special_tokens=False)
            except TypeError:
                res = tokenizer(text)
            encoded = res["input_ids"] if isinstance(res, Mapping) and "input_ids" in res else res
        else:
            raise TypeError(f"Unsupported tokenizer object: {type(tokenizer)}")
        if hasattr(encoded, "ids") and not isinstance(encoded, (list, tuple)):
            encoded = encoded.ids
        toks = [int(t) for t in encoded]
    else:
        toks = list(text.encode("utf-8", errors="replace"))
    if eos_token_id is not None and toks and toks[-1] != int(eos_token_id):
        toks.append(int(eos_token_id))
    return toks


def encode_text_batch(
    tokenizer: Any,
    eos_token_id: int | None,
    batch_tok_mode: str | None,
    texts: list[str],
) -> tuple[list[int], str | None]:
    non_empty = [t for t in texts if t]
    if not non_empty:
        return [], batch_tok_mode
    eos = int(eos_token_id) if eos_token_id is not None else None
    if tokenizer is None:
        out: list[int] = []
        for t in non_empty:
            toks = list(t.encode("utf-8", errors="replace"))
            if toks:
                out.extend(toks)
                if eos is not None and out[-1] != eos:
                    out.append(eos)
        return out, batch_tok_mode

    mode = batch_tok_mode
    if callable(tokenizer) and len(non_empty) > 1 and mode != "single":
        res: Any = None
        if mode in (None, "batch_no_special"):
            try:
                res = tokenizer(non_empty, add_special_tokens=False)
                mode = "batch_no_special"
            except TypeError:
                res = None
        if res is None and mode in (None, "batch_plain"):
            try:
                res = tokenizer(non_empty)
                mode = "batch_plain"
            except TypeError:
                mode = "single"
                res = None

        if res is not None:
            ids_batch = res["input_ids"] if isinstance(res, Mapping) and "input_ids" in res else res
            if (
                isinstance(ids_batch, (list, tuple))
                and len(ids_batch) == len(non_empty)
                and (not ids_batch or isinstance(ids_batch[0], (list, tuple)))
            ):
                out = []
                for row in ids_batch:
                    if row:
                        out.extend(int(t) for t in row)
                        if eos is not None and out[-1] != eos:
                            out.append(eos)
                return out, mode
            mode = "single"

    out = []
    for t in non_empty:
        out.extend(encode_text_to_tokens(tokenizer, eos_token_id, t))
    return out, mode


def try_extract_raw_text(item: Any, text_key: str) -> str | None:
    if isinstance(item, str):
        return item
    if isinstance(item, Mapping) and "input_ids" not in item:
        val = item.get(text_key)
        if isinstance(val, str):
            return val
    return None


def extract_tokens_from_item(
    item: Any,
    *,
    tokenizer: Any,
    text_key: str,
    eos_token_id: int | None,
    torch_mod: Any,
    np_mod: Any,
    _depth: int = 0,
) -> list[int]:
    if _depth > 32:
        raise ValueError("Maximum container nesting depth exceeded in extract_tokens_from_item (possible cyclic reference).")
    if isinstance(item, bool):
        raise TypeError("Boolean values are not valid token IDs or text items.")
    if isinstance(item, int):
        return [item]
    if isinstance(item, LuneString):
        out: list[int] = []
        for text in item.to_list():
            out.extend(encode_text_to_tokens(tokenizer, eos_token_id, text))
        return out
    if torch_mod is not None and isinstance(item, torch_mod.Tensor):
        t_item: Any = item
        if t_item.ndim == 2:
            out = []
            for row in t_item.detach().cpu().tolist():
                if row:
                    out.extend(int(t) for t in row)
                    if eos_token_id is not None and out[-1] != int(eos_token_id):
                        out.append(int(eos_token_id))
            return out
        toks = [int(t) for t in t_item.detach().cpu().reshape(-1).tolist()]
        if eos_token_id is not None and toks and toks[-1] != int(eos_token_id):
            toks.append(int(eos_token_id))
        return toks
    if isinstance(item, np_mod.ndarray):
        arr: Any = item
        if arr.ndim == 2:
            out = []
            for row in arr.tolist():
                if row:
                    out.extend(int(t) for t in row)
                    if eos_token_id is not None and out[-1] != int(eos_token_id):
                        out.append(int(eos_token_id))
            return out
        toks = [int(t) for t in arr.reshape(-1).tolist()]
        if eos_token_id is not None and toks and toks[-1] != int(eos_token_id):
            toks.append(int(eos_token_id))
        return toks
    if isinstance(item, Mapping) and "input_ids" in item:
        raw_ids = item["input_ids"]
        if (torch_mod is not None and isinstance(raw_ids, torch_mod.Tensor)) or isinstance(raw_ids, np_mod.ndarray):
            return extract_tokens_from_item(
                raw_ids,
                tokenizer=tokenizer,
                text_key=text_key,
                eos_token_id=eos_token_id,
                torch_mod=torch_mod,
                np_mod=np_mod,
                _depth=_depth + 1,
            )
        return extract_tokens_from_item(
            list(raw_ids),
            tokenizer=tokenizer,
            text_key=text_key,
            eos_token_id=eos_token_id,
            torch_mod=torch_mod,
            np_mod=np_mod,
            _depth=_depth + 1,
        )
    if isinstance(item, (list, tuple)):
        if not item:
            return []
        if all(isinstance(t, int) and not isinstance(t, bool) for t in item):
            toks = [int(t) for t in item]
            if eos_token_id is not None and toks and toks[-1] != int(eos_token_id):
                toks.append(int(eos_token_id))
            return toks
        out = []
        for elem in item:
            out.extend(
                extract_tokens_from_item(
                    elem,
                    tokenizer=tokenizer,
                    text_key=text_key,
                    eos_token_id=eos_token_id,
                    torch_mod=torch_mod,
                    np_mod=np_mod,
                    _depth=_depth + 1,
                )
            )
        return out

    text = _extract_text(item, text_key=text_key)
    return encode_text_to_tokens(tokenizer, eos_token_id, text) if text else []


__all__ = [
    "cast_tokens_for_ring",
    "encode_text_batch",
    "encode_text_to_tokens",
    "extract_tokens_from_item",
    "finalize_ring_batch_numpy",
    "finalize_ring_batch_torch",
    "is_1d_token_array",
    "prepare_1d_token_chunk",
    "resolve_ring_dtype",
    "to_torch_compatible_ring_array",
    "transfer_ring_block_torch",
    "try_extract_raw_text",
]
