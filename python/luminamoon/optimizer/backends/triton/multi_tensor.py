from __future__ import annotations

import array
from collections import OrderedDict
import threading
from typing import Any, Dict, List, Optional, Tuple

import torch
from torch import Tensor

from ...config import StepOptions
from ..fsdp import fallback_post_step_ema
from .multi_tensor_kernels import (
    _lumina_multi_tensor_step_flat_kernel,
    _lumina_multi_tensor_step_kernel,
    _lumina_post_step_ema_multi_kernel,
)

_MULTI_TENSOR_BLOCK_SIZE: int = 512
_MULTI_TENSOR_NUM_WARPS: int = 4
_MAX_FLAT_GRID_BLOCKS: int = 0x7FFFFFFF
_META_CACHE_MAX_ENTRIES: int = 64

_META_CACHE_LOCK = threading.Lock()
_DEVICE_SM_COUNT_CACHE: Dict[Tuple[str, int], int] = {}
_MULTI_TENSOR_META_CACHE: OrderedDict[Any, Dict[str, Any]] = OrderedDict()
_POST_EMA_META_CACHE: OrderedDict[Any, Tuple[Tensor, Tensor]] = OrderedDict()


def _device_cache_key(device: torch.device) -> Tuple[str, int]:
    return (device.type, int(device.index or 0))


def _get_device_sm_count(device: torch.device) -> int:
    key = _device_cache_key(device)
    with _META_CACHE_LOCK:
        cached = _DEVICE_SM_COUNT_CACHE.get(key)
    if cached is not None:
        return cached
    num_sms = 64
    if device.type == "cuda" and torch.cuda.is_available():
        num_sms = int(torch.cuda.get_device_properties(device).multi_processor_count)
    elif device.type == "xpu" and hasattr(torch, "xpu") and torch.xpu.is_available():
        props = torch.xpu.get_device_properties(device)
        num_sms = int(getattr(props, "max_compute_units", getattr(props, "gpu_subslice_count", 64)))
    with _META_CACHE_LOCK:
        _DEVICE_SM_COUNT_CACHE[key] = num_sms
    return num_sms


def _is_stream_capturing(device: torch.device) -> bool:
    if device.type == "cuda" and hasattr(torch.cuda, "is_current_stream_capturing"):
        return bool(torch.cuda.is_current_stream_capturing())
    return False


def _i64_tensor_from_ints(vals: Tuple[int, ...] | List[int]) -> Tensor:
    # Why: unsigned 'Q' accepts full 64-bit device pointers without signed overflow,
    # while torch.frombuffer reinterprets the raw 8-byte words as int64 for Triton.
    return torch.frombuffer(array.array("Q", vals), dtype=torch.int64)


def _i32_tensor_from_ints(vals: Tuple[int, ...] | List[int]) -> Tensor:
    return torch.frombuffer(array.array("i", vals), dtype=torch.int32)


def _mode_code(opts: StepOptions) -> int:
    if opts.buffer == "t1":
        return 0
    if opts.buffer == 1:
        return 1
    if opts.buffer == "t2":
        return 2
    return 3


def launch_multi_tensor_post_step_ema(
    device: torch.device,
    opts: StepOptions,
    sc_list: List[Tensor],
    total_elements_list: List[int],
) -> bool:
    """Batched post-step EMA update for multiple scratch buffers in a single Triton launch."""
    num_tensors = len(sc_list)
    if num_tensors == 0:
        return True
    sc_ptrs = tuple(int(sc.data_ptr()) for sc in sc_list)
    totals_t = tuple(int(t) for t in total_elements_list)
    cache_key = (_device_cache_key(device), sc_ptrs, totals_t)
    capturing = _is_stream_capturing(device)
    with _META_CACHE_LOCK:
        cached = _POST_EMA_META_CACHE.get(cache_key)
        if cached is not None:
            _POST_EMA_META_CACHE.move_to_end(cache_key)
    if cached is not None:
        sc_arr, numels_arr = cached
    else:
        if capturing:
            return False
        meta_i64 = _i64_tensor_from_ints(sc_ptrs + totals_t).to(device=device)
        sc_arr, numels_arr = meta_i64[:num_tensors], meta_i64[num_tensors : 2 * num_tensors]
        with _META_CACHE_LOCK:
            _POST_EMA_META_CACHE[cache_key] = (sc_arr, numels_arr)
            _POST_EMA_META_CACHE.move_to_end(cache_key)
            while len(_POST_EMA_META_CACHE) > _META_CACHE_MAX_ENTRIES:
                _POST_EMA_META_CACHE.popitem(last=False)
    _lumina_post_step_ema_multi_kernel[(num_tensors,)](
        sc_arr, numels_arr, opts.lr, opts.clamp_min, opts.ema_decay,
        opts.bound_mode, opts.bound_ratio, opts.cautious,
        is_triangle=opts.is_triangle, num_warps=1, enable_fp_fusion=True,
    )
    return True


def launch_multi_tensor_step(
    device: torch.device,
    opts: StepOptions,
    p_list: List[Tensor],
    mp_list: List[Tensor],
    g_list: List[Tensor],
    m_list: List[Tensor],
    v_list: List[Optional[Tensor]],
    sc_list: List[Tensor],
    global_indices: List[int],
    step: int,
    dt_mode: int,
    s_dt_mode: int,
    has_master: bool,
    *,
    fused_ema: bool,
    defer_ema: bool = False,
    shard_offsets: Optional[List[int]] = None,
    on_step_committed: Optional[Any] = None,
) -> bool:
    """Launch a multi-tensor Triton step via the flat one-block-per-CTA path (when no EMA reductions are needed) or the persistent path (with optional batched EMA)."""
    num_tensors = len(p_list)
    if num_tensors == 0:
        return True

    b_size = _MULTI_TENSOR_BLOCK_SIZE
    is_dual = opts.is_dual
    base_seed = opts.seed
    p_ptrs = tuple(p.data_ptr() for p in p_list)
    mp_ptrs = tuple(mp.data_ptr() for mp in mp_list) if has_master else p_ptrs
    g_ptrs = tuple(g.data_ptr() for g in g_list)
    m_ptrs = tuple(m.data_ptr() for m in m_list)
    if is_dual:
        v_ptrs = tuple(v.data_ptr() if v is not None else p_ptrs[i] for i, v in enumerate(v_list))
    else:
        v_ptrs = p_ptrs
    sc_ptrs = tuple(sc.data_ptr() for sc in sc_list)
    numels = tuple(p.numel() for p in p_list)
    shard_offs = tuple(int(o) for o in shard_offsets) if shard_offsets is not None else (0,) * num_tensors
    seeds = tuple((base_seed + idx * 10007) & 0x7FFFFFFF for idx in global_indices)

    dev_key = _device_cache_key(device)
    static_key = (dev_key, p_ptrs, mp_ptrs, m_ptrs, v_ptrs, sc_ptrs, numels, shard_offs, seeds)
    capturing = _is_stream_capturing(device)
    with _META_CACHE_LOCK:
        entry = _MULTI_TENSOR_META_CACHE.get(static_key)
        if entry is not None:
            _MULTI_TENSOR_META_CACHE.move_to_end(static_key)
            cached_g_arr = entry["g_arr"] if g_ptrs == entry["last_g_ptrs"] else None
        else:
            cached_g_arr = None

    if entry is not None:
        running_blocks = entry["running_blocks"]
        if running_blocks == 0:
            return True
        p_arr, mp_arr, m_arr = entry["p_arr"], entry["mp_arr"], entry["m_arr"]
        v_arr, sc_arr, numels_arr = entry["v_arr"], entry["sc_arr"], entry["numels_arr"]
        block_offs_arr, shard_offs_arr = entry["block_offs_arr"], entry["shard_offs_arr"]
        seeds_t, num_progs = entry["seeds_t"], entry["num_progs"]
        if cached_g_arr is not None:
            g_arr = cached_g_arr
        elif capturing:
            return False
        else:
            # Allocate a fresh buffer instead of mutating a shared cached tensor across concurrent threads.
            g_arr = _i64_tensor_from_ints(g_ptrs).to(device=device)
            with _META_CACHE_LOCK:
                entry["g_arr"], entry["last_g_ptrs"] = g_arr, g_ptrs
    else:
        if capturing:
            return False
        block_offs: List[int] = [0]
        running_blocks = 0
        for n in numels:
            running_blocks += (n + b_size - 1) // b_size
            block_offs.append(running_blocks)
        if running_blocks == 0:
            return True

        static_i64 = _i64_tensor_from_ints(
            p_ptrs + mp_ptrs + m_ptrs + v_ptrs + sc_ptrs + numels + tuple(block_offs) + shard_offs
        ).to(device=device)
        seeds_t = _i32_tensor_from_ints(seeds).to(device=device)
        g_arr = _i64_tensor_from_ints(g_ptrs).to(device=device)

        p_arr, mp_arr = static_i64[0:num_tensors], static_i64[num_tensors : 2 * num_tensors]
        m_arr, v_arr = static_i64[2 * num_tensors : 3 * num_tensors], static_i64[3 * num_tensors : 4 * num_tensors]
        sc_arr, numels_arr = static_i64[4 * num_tensors : 5 * num_tensors], static_i64[5 * num_tensors : 6 * num_tensors]
        block_offs_arr = static_i64[6 * num_tensors : 7 * num_tensors + 1]
        shard_offs_arr = static_i64[7 * num_tensors + 1 : 8 * num_tensors + 1]
        num_progs = min(running_blocks, max(1, _get_device_sm_count(device) * 8))

        new_entry = {
            "static_i64": static_i64, "p_arr": p_arr, "mp_arr": mp_arr, "m_arr": m_arr, "v_arr": v_arr,
            "sc_arr": sc_arr, "numels_arr": numels_arr, "block_offs_arr": block_offs_arr,
            "shard_offs_arr": shard_offs_arr, "seeds_t": seeds_t, "g_arr": g_arr, "last_g_ptrs": g_ptrs,
            "running_blocks": running_blocks, "num_progs": num_progs,
        }
        with _META_CACHE_LOCK:
            _MULTI_TENSOR_META_CACHE[static_key] = new_entry
            _MULTI_TENSOR_META_CACHE.move_to_end(static_key)
            while len(_MULTI_TENSOR_META_CACHE) > _META_CACHE_MAX_ENTRIES:
                _MULTI_TENSOR_META_CACHE.popitem(last=False)

    c1, c2 = opts.dual_coefficients(step) if is_dual else (0.0, 0.0)
    use_rtv = opts.use_rtv(step)
    inv_sqrt_bc2_prev = opts.inv_sqrt_bc2_prev(step)
    step_u32 = step & 0xFFFFFFFF
    step_i32 = step_u32 - 0x100000000 if step_u32 >= 0x80000000 else step_u32
    eff_use_sr = False if (s_dt_mode == 0 and (has_master or dt_mode == 0)) else opts.use_sr
    mode = _mode_code(opts)

    if not fused_ema and not opts.needs_ema_sync and running_blocks <= _MAX_FLAT_GRID_BLOCKS:
        _lumina_multi_tensor_step_flat_kernel[(running_blocks,)](
            p_arr, mp_arr, g_arr, m_arr, v_arr, numels_arr, block_offs_arr, shard_offs_arr, seeds_t,
            num_tensors,
            opts.beta1, opts.beta2, c1, c2, opts.lr, opts.weight_decay, opts.eps, opts.lam,
            opts.bound_ratio, opts.bound_floor, opts.variance_temper, inv_sqrt_bc2_prev, step_i32,
            MODE=mode,
            bound_mode=opts.bound_mode,
            dtype_mode=dt_mode,
            state_dtype_mode=s_dt_mode,
            use_sr=eff_use_sr,
            has_master=has_master,
            use_rtv=use_rtv,
            use_rpm=opts.use_rpm,
            cautious_wd=opts.cautious_weight_decay,
            BLOCK_SIZE=b_size,
            num_warps=_MULTI_TENSOR_NUM_WARPS,
            enable_fp_fusion=True,
        )
    else:
        _lumina_multi_tensor_step_kernel[(num_progs,)](
            p_arr, mp_arr, g_arr, m_arr, v_arr, sc_arr, numels_arr, block_offs_arr, shard_offs_arr, seeds_t,
            num_tensors, running_blocks,
            opts.beta1, opts.beta2, c1, c2, opts.lr, opts.weight_decay, opts.eps, opts.lam,
            opts.bound_ratio, opts.bound_floor, opts.variance_temper, inv_sqrt_bc2_prev, step_i32,
            MODE=mode,
            bound_mode=opts.bound_mode,
            dtype_mode=dt_mode,
            state_dtype_mode=s_dt_mode,
            use_sr=eff_use_sr,
            cautious=opts.cautious,
            has_master=has_master,
            use_rtv=use_rtv,
            use_rpm=opts.use_rpm,
            cautious_wd=opts.cautious_weight_decay,
            NEED_STATS=fused_ema,
            BLOCK_SIZE=b_size,
            num_warps=_MULTI_TENSOR_NUM_WARPS,
            enable_fp_fusion=True,
        )
    if on_step_committed is not None:
        on_step_committed()

    if fused_ema and not defer_ema:
        try:
            _lumina_post_step_ema_multi_kernel[(num_tensors,)](
                sc_arr, numels_arr, opts.lr, opts.clamp_min, opts.ema_decay,
                opts.bound_mode, opts.bound_ratio, opts.cautious,
                is_triangle=opts.is_triangle, num_warps=1, enable_fp_fusion=True,
            )
        except Exception:
            for sc_t, n_t in zip(sc_list, numels):
                fallback_post_step_ema(sc_t, n_t, opts, scratch_synced=False)
    return True
