"""Causal leakage verification utilities for luminamoon.nn modules."""

from __future__ import annotations

import math
from typing import Any, Callable
import warnings

from ._compat import _HAS_TORCH, nn, torch
from ._moe_ops import _batch_invariant_moe


def _extract_first_tensor(out: Any) -> Any:
    if isinstance(out, torch.Tensor):
        return out
    if isinstance(out, (tuple, list)):
        for item in out:
            if isinstance(item, torch.Tensor):
                return item
    raise TypeError(
        f"Expected callable output to be a torch.Tensor or tuple/list containing one, got {type(out).__name__}."
    )


def assert_causal_no_leak(
    fn: Callable[[Any], Any],
    sample_input: Any,
    *,
    atol: float = 0.0,
    token_dim: int = 1,
    raise_on_leak: bool = True,
) -> float:
    """Detect causal future-token leakage by perturbing the last position of `sample_input`.

    Perturbs only the final index along `token_dim`, runs `fn` twice under `torch.no_grad()`,
    and measures the maximum absolute difference across all earlier positions `0 .. S-2`.
    Raises `RuntimeError` (or emits `RuntimeWarning` when `raise_on_leak=False`) if `max_diff > atol`.
    """
    if not _HAS_TORCH or not isinstance(sample_input, torch.Tensor):
        raise TypeError("assert_causal_no_leak requires a torch.Tensor sample_input.")
    dim = token_dim if token_dim >= 0 else sample_input.ndim + token_dim
    if dim < 0 or dim >= sample_input.ndim:
        raise ValueError(f"token_dim {token_dim} out of range for input with ndim={sample_input.ndim}.")
    seq_len = int(sample_input.shape[dim])
    if seq_len < 2:
        raise ValueError(f"assert_causal_no_leak requires seq_len >= 2 along token_dim={token_dim}, got {seq_len}.")

    perturbed = sample_input.clone()
    last_slice: list[Any] = [slice(None)] * sample_input.ndim
    last_slice[dim] = -1
    last_idx = tuple(last_slice)
    if perturbed.is_floating_point():
        perturbed[last_idx] = perturbed[last_idx] + 1.0
    else:
        perturbed[last_idx] = perturbed[last_idx] ^ 1

    fn_mod: Any = fn if isinstance(fn, nn.Module) else None
    prev_training = bool(fn_mod.training) if fn_mod is not None else None
    try:
        if fn_mod is not None:
            fn_mod.eval()
        with torch.no_grad(), _batch_invariant_moe():
            out1 = _extract_first_tensor(fn(sample_input))
            out2 = _extract_first_tensor(fn(perturbed))
    finally:
        if fn_mod is not None and prev_training is not None:
            fn_mod.train(prev_training)

    prefix_slice: list[Any] = [slice(None)] * out1.ndim
    prefix_slice[dim] = slice(0, seq_len - 1)
    p_idx = tuple(prefix_slice)
    diff = (out1[p_idx].to(torch.float32) - out2[p_idx].to(torch.float32)).abs()
    max_diff = float(diff.max().item()) if diff.numel() > 0 else 0.0

    if max_diff > float(atol) or math.isnan(max_diff):
        msg = (
            f"Causal future-token leakage detected (max_diff={max_diff:.3e} > atol={atol:.3e}). "
            "Perturbing the final token changed earlier hidden states. Ensure non-causal modules "
            "(such as DirectiveGate, TwoTierMemory, SlotCrossAttention, or sequence mean-pooling) "
            "only receive past or prefix tokens rather than the full target sequence."
        )
        if raise_on_leak:
            raise RuntimeError(msg)
        warnings.warn(msg, RuntimeWarning, stacklevel=2)
    return max_diff


__all__ = ["assert_causal_no_leak"]
