"""Step execution helpers for LuminaVL1Experimental quantized states."""

from __future__ import annotations

from typing import Any, Callable, Dict, Optional, Tuple

import torch

from .._quant_common import (
    _dequantize_e8m0,
    _dequantize_fp4_tile_mean,
    _get_grid,
    _quantize_e8m0,
    _quantize_fp4_tile_mean,
    pack_2x8_into_int16,
    unpack_int16_to_2x8,
)
from .kernels import (
    is_triton_fp8_packed16_available,
    launch_triton_fp4_packed8_step,
    launch_triton_fp8_packed16_step,
    launch_triton_mix_fp8_fp4_step,
)


def _step_triton_tensor(
    w: torch.Tensor,
    g: torch.Tensor,
    st: Dict[str, Any],
    *,
    mode: str,
    bsize: int,
    lr: float,
    beta1: float,
    beta2: float,
    eps: float,
    wd: float,
    var_type: str,
    var_temper: float,
    step_num: int,
    s_step: int,
    use_bound: bool,
    use_cautious: bool,
    use_cwd: bool,
    use_sr: bool,
    sr_seed: int,
) -> None:
    n_elems = int(w.numel())
    n_blks = (n_elems + bsize - 1) // bsize
    padded = n_blks * bsize
    dev = w.device
    bf16_sr = bool(use_sr and w.dtype == torch.bfloat16)
    fp16_sr = bool(use_sr and w.dtype == torch.float16)
    common: Dict[str, Any] = dict(
        lr=lr,
        beta1=beta1,
        beta2=beta2,
        eps=eps,
        wd=wd,
        var_temper=var_temper,
        step_num=step_num,
        block_size=bsize,
        use_rtv=(var_type == "rtv"),
        use_bound=use_bound,
        use_cautious=use_cautious,
        use_cwd=use_cwd,
        use_bf16_sr=bf16_sr,
        use_fp16_sr=fp16_sr,
        sr_seed=sr_seed,
        s_step=s_step,
    )
    if mode == "fp8_packed16":
        if "ms_i16" not in st:
            st["ms_i16"] = torch.zeros(padded, dtype=torch.int16, device=dev)
            st["m_exp"] = torch.zeros(n_blks, dtype=torch.int8, device=dev)
            st["s_exp"] = torch.zeros(n_blks, dtype=torch.int8, device=dev)
        launch_triton_fp8_packed16_step(w, g, st["ms_i16"], st["m_exp"], st["s_exp"], **common)
    elif mode == "mix_fp8_fp4":
        if "m_u8" not in st:
            st["m_u8"] = torch.zeros(padded, dtype=torch.uint8, device=dev)
            st["s_pack"] = torch.zeros(padded // 2, dtype=torch.uint8, device=dev)
            st["m_exp"] = torch.zeros(n_blks, dtype=torch.int8, device=dev)
            st["s_exp"] = torch.zeros(n_blks, dtype=torch.int8, device=dev)
            st["s_tm"] = torch.zeros(n_blks, dtype=torch.float32, device=dev)
        launch_triton_mix_fp8_fp4_step(
            w, g, st["m_u8"], st["s_pack"], st["m_exp"], st["s_exp"], st["s_tm"], **common
        )
    else:
        if "ms_u8" not in st:
            st["ms_u8"] = torch.zeros(padded, dtype=torch.uint8, device=dev)
            st["m_exp"] = torch.zeros(n_blks, dtype=torch.int8, device=dev)
            st["s_exp"] = torch.zeros(n_blks, dtype=torch.int8, device=dev)
        launch_triton_fp4_packed8_step(w, g, st["ms_u8"], st["m_exp"], st["s_exp"], **common)


def _step_fused_buckets(
    buckets: Optional[list[Dict[str, Any]]],
    g_idx: int,
    advance_s_step_fn: Callable[[int, int, str, Optional[int]], Tuple[int, bool]],
    *,
    mode: str,
    bsize: int,
    lr: float,
    beta1: float,
    beta2: float,
    eps: float,
    wd: float,
    var_type: str,
    var_temper: float,
    use_bound: bool,
    use_cautious: bool,
    use_cwd: bool,
    use_sr: bool,
    v_reset: Optional[int],
) -> set[int]:
    handled_ids: set[int] = set()
    if not (
        buckets
        and bsize in (16, 32)
        and mode in ("fp8_packed16", "mix_fp8_fp4", "fp4_packed8")
        and is_triton_fp8_packed16_available()
    ):
        return handled_ids

    foreach_copy = getattr(torch, "_foreach_copy_", None)
    for blk_idx, blk in enumerate(buckets):
        plist = blk["params"]
        flat_w = blk["flat_w"]
        flat_g = blk["flat_g"]
        views_g = blk["views_g"]
        grads_present: list[torch.Tensor] = []
        dst_present: list[torch.Tensor] = []
        has_missing = False
        for p, vg in zip(plist, views_g):
            if p.grad is None:
                has_missing = True
            else:
                grads_present.append(p.grad.detach())
                dst_present.append(vg)
        if not grads_present or has_missing:
            # Fall back to per-parameter stepping when any parameter in the bucket has grad=None.
            continue
        if callable(foreach_copy):
            foreach_copy(dst_present, grads_present)
        else:
            for dst_g, src_g in zip(dst_present, grads_present):
                dst_g.copy_(src_g)

        blk["step"] += 1
        step_num = int(blk["step"])
        prev_s_step = int(blk.get("s_step", max(step_num - 1, 0)))
        s_step, _ = advance_s_step_fn(prev_s_step, step_num, mode, v_reset)
        blk["s_step"] = s_step
        sr_seed = 1337 + g_idx * 1009 + blk_idx * 101
        _step_triton_tensor(
            flat_w,
            flat_g,
            blk["state"],
            mode=mode,
            bsize=bsize,
            lr=lr,
            beta1=beta1,
            beta2=beta2,
            eps=eps,
            wd=wd,
            var_type=var_type,
            var_temper=var_temper,
            step_num=step_num,
            s_step=s_step,
            use_bound=use_bound,
            use_cautious=use_cautious,
            use_cwd=use_cwd,
            use_sr=use_sr,
            sr_seed=sr_seed,
        )
        for p in plist:
            handled_ids.add(id(p))
    return handled_ids


def _try_rust_cpu_fp8_step(
    rust_fn: Optional[Callable[..., Any]],
    p: torch.Tensor,
    st: Dict[str, Any],
    *,
    mode: str,
    bsize: int,
    lr: float,
    beta1: float,
    beta2: float,
    eps: float,
    wd: float,
    var_type: str,
    var_temper: float,
    step_num: int,
    use_bound: bool,
    use_cautious: bool,
    use_cwd: bool,
    use_sr: bool,
    v_reset: Optional[int],
) -> bool:
    if not (
        rust_fn is not None
        and mode == "fp8_packed16"
        and bsize == 16
        and p.device.type == "cpu"
        and p.dtype == torch.bfloat16
        and p.grad is not None
        and p.grad.dtype == torch.bfloat16
        and not use_sr
        and v_reset is None
    ):
        return False
    n_elems = int(p.numel())
    n_blks = (n_elems + 15) // 16
    if "ms_i16" not in st:
        st["ms_i16"] = torch.zeros(n_elems, dtype=torch.int16)
        st["m_exp"] = torch.zeros(n_blks, dtype=torch.int8)
        st["s_exp"] = torch.zeros(n_blks, dtype=torch.int8)
    w_u16 = p.detach().contiguous().view(torch.uint16).reshape(-1).tolist()
    g_clean = torch.nan_to_num(p.grad.detach(), nan=0.0, posinf=0.0, neginf=0.0)
    g_u16 = g_clean.contiguous().view(torch.uint16).reshape(-1).tolist()
    ms_view = st["ms_i16"].reshape(-1)[:n_elems]
    ms_u16 = ms_view.view(torch.uint16).tolist()
    w_out, ms_out, em_out, es_out = rust_fn(
        w_u16,
        g_u16,
        ms_u16,
        st["m_exp"].tolist(),
        st["s_exp"].tolist(),
        float(lr),
        float(beta1),
        float(beta2),
        float(eps),
        float(wd),
        float(var_temper),
        int(step_num),
        var_type == "rtv",
        use_bound,
        use_cautious,
        use_cwd,
    )
    p.copy_(torch.tensor(w_out, dtype=torch.uint16).view(torch.bfloat16).reshape(p.shape))
    ms_view.copy_(torch.tensor(ms_out, dtype=torch.uint16).view(torch.int16))
    st["m_exp"].copy_(torch.tensor(em_out, dtype=torch.int8))
    st["s_exp"].copy_(torch.tensor(es_out, dtype=torch.int8))
    return True


def _reconstruct_prev_state(
    st: Dict[str, Any],
    p: torch.Tensor,
    g: torch.Tensor,
    *,
    mode: str,
    step_num: int,
    bsize: int,
    tsize: int,
) -> Tuple[torch.Tensor, torch.Tensor]:
    device = p.device
    if step_num == 1:
        return torch.zeros_like(g), torch.zeros_like(g)
    if mode == "fp32":
        return st["m"], st["s"]
    if mode == "fp8_packed16":
        fp8_g = _get_grid("fp8", device)
        ms_raw = st["ms_i16"].reshape(-1)
        n_elems = int(p.numel())
        padded_n = ((n_elems + bsize - 1) // bsize) * bsize
        if ms_raw.numel() < padded_n:
            ms_raw = torch.nn.functional.pad(ms_raw, (0, padded_n - ms_raw.numel()))
        m_code, s_code = unpack_int16_to_2x8(ms_raw)
        m_prev = _dequantize_e8m0(m_code, st["m_exp"], n_elems, fp8_g, bsize, pack_nibbles=False).reshape(g.shape)
        s_prev = _dequantize_e8m0(s_code, st["s_exp"], n_elems, fp8_g, bsize, pack_nibbles=False).clamp(min=0.0).reshape(g.shape)
        return m_prev, s_prev
    if mode == "factored2d":
        m_prev = st["m"].to(torch.float32)
        if "s_row" in st:
            r, c = st["s_row"], st["s_col"]
            s_prev = ((r.unsqueeze(-1) * c.unsqueeze(-2)) / r.mean().clamp(min=1e-12)).reshape(g.shape)
        else:
            s_prev = st["s"]
        return m_prev, s_prev
    if mode == "mix_fp8_fp4":
        fp8_g, fp4_g = _get_grid("fp8", device), _get_grid("fp4", device)
        m_key = "m_u8" if "m_u8" in st else "m_code"
        s_key = "s_pack" if "s_pack" in st else "s_code"
        m_prev = _dequantize_e8m0(st[m_key], st["m_exp"], int(p.numel()), fp8_g, bsize, pack_nibbles=False).reshape(g.shape)
        s_prev = _dequantize_fp4_tile_mean(
            st[s_key], st["s_exp"], st["s_tm"], int(p.numel()), fp4_g, bsize, bsize, non_negative=True
        ).reshape(g.shape)
        return m_prev, s_prev
    if mode == "fp4_packed8":
        fp4_g = _get_grid("fp4", device)
        ms_u8 = st["ms_u8"]
        m_lo = (ms_u8 & 0x0F).to(torch.uint8)
        s_hi = ((ms_u8 >> 4) & 0x07).to(torch.uint8)
        n_elems = int(p.numel())
        padded = ((n_elems + bsize - 1) // bsize) * bsize
        m_neg = (m_lo[:padded] & 0x08) != 0
        m_mags = fp4_g[(m_lo[:padded] & 0x07).to(torch.long)].reshape(-1, bsize)
        m_prev = (
            torch.where(m_neg.reshape(-1, bsize), -1.0, 1.0)
            * m_mags
            * torch.pow(2.0, st["m_exp"].to(torch.float32)).unsqueeze(-1)
        ).reshape(-1)[:n_elems].reshape(g.shape)
        s_mags = fp4_g[s_hi[:padded].to(torch.long)].reshape(-1, bsize)
        s_prev = (
            s_mags * torch.pow(2.0, st["s_exp"].to(torch.float32)).unsqueeze(-1)
        ).reshape(-1)[:n_elems].reshape(g.shape)
        return m_prev, s_prev
    fp4_g = _get_grid("fp4", device)
    m_prev = _dequantize_fp4_tile_mean(
        st["m_code"], st["m_exp"], st["m_tm"], int(p.numel()), fp4_g, bsize, tsize, non_negative=False
    ).reshape(g.shape)
    s_prev = _dequantize_fp4_tile_mean(
        st["s_code"], st["s_exp"], st["s_tm"], int(p.numel()), fp4_g, bsize, tsize, non_negative=True
    ).reshape(g.shape)
    return m_prev, s_prev


def _persist_quantized_state(
    st: Dict[str, Any],
    m_new: torch.Tensor,
    s_new: torch.Tensor,
    g: torch.Tensor,
    *,
    mode: str,
    device: torch.device,
    bsize: int,
    tsize: int,
    use_sr: bool,
) -> Tuple[torch.Tensor, torch.Tensor]:
    if mode == "fp32":
        st["m"], st["s"] = m_new, s_new
        return m_new, s_new
    if mode == "fp8_packed16":
        fp8_g = _get_grid("fp8", device)
        m_code, m_exp, _ = _quantize_e8m0(m_new, fp8_g, bsize, pack_nibbles=False, stochastic=use_sr)
        s_code, s_exp, _ = _quantize_e8m0(s_new, fp8_g, bsize, pack_nibbles=False, stochastic=use_sr)
        st["ms_i16"] = pack_2x8_into_int16(m_code, s_code)
        st["m_exp"], st["s_exp"] = m_exp, s_exp
        return m_new, s_new.clamp(min=0.0)
    if mode == "factored2d":
        st["m"] = m_new.to(torch.bfloat16)
        m_eff = st["m"].to(torch.float32)
        if g.ndim >= 2 and g.numel() > 0:
            s2d = s_new.reshape(g.shape[0], -1)
            r, c = s2d.mean(dim=1), s2d.mean(dim=0)
            st["s_row"], st["s_col"] = r, c
            s_eff = ((r.unsqueeze(-1) * c.unsqueeze(-2)) / r.mean().clamp(min=1e-12)).reshape(g.shape)
            return m_eff, s_eff
        st["s"] = s_new
        return m_eff, s_new
    if mode == "mix_fp8_fp4":
        fp8_g, fp4_g = _get_grid("fp8", device), _get_grid("fp4", device)
        m_code, m_exp, _ = _quantize_e8m0(m_new, fp8_g, bsize, pack_nibbles=False, stochastic=use_sr)
        s_code, s_exp, s_tm, _ = _quantize_fp4_tile_mean(
            s_new, fp4_g, bsize, bsize, non_negative=True, stochastic=use_sr
        )
        st["m_u8"], st["m_exp"] = m_code, m_exp
        st["s_pack"], st["s_exp"], st["s_tm"] = s_code, s_exp, s_tm
        return m_new, s_new.clamp(min=0.0)
    if mode == "fp4_packed8":
        fp4_g = _get_grid("fp4", device)
        m_pack, m_exp, n = _quantize_e8m0(m_new, fp4_g, bsize, pack_nibbles=True, stochastic=use_sr)
        s_pack, s_exp, _ = _quantize_e8m0(s_new.clamp(min=0.0), fp4_g, bsize, pack_nibbles=True, stochastic=use_sr)
        padded = ((n + bsize - 1) // bsize) * bsize
        m_n = torch.stack((m_pack & 0x0F, (m_pack >> 4) & 0x0F), dim=-1).reshape(-1)[:padded]
        s_n = torch.stack((s_pack & 0x07, (s_pack >> 4) & 0x07), dim=-1).reshape(-1)[:padded]
        st["ms_u8"] = (m_n | (s_n << 4)).to(torch.uint8)
        st["m_exp"], st["s_exp"] = m_exp, s_exp
        return m_new, s_new.clamp(min=0.0)
    fp4_g = _get_grid("fp4", device)
    m_code, m_exp, m_tm, n = _quantize_fp4_tile_mean(m_new, fp4_g, bsize, tsize, non_negative=False, stochastic=use_sr)
    s_code, s_exp, s_tm, _ = _quantize_fp4_tile_mean(s_new, fp4_g, bsize, tsize, non_negative=True, stochastic=use_sr)
    st["m_code"], st["m_exp"], st["m_tm"] = m_code, m_exp, m_tm
    st["s_code"], st["s_exp"], st["s_tm"] = s_code, s_exp, s_tm
    m_eff = _dequantize_fp4_tile_mean(m_code, m_exp, m_tm, n, fp4_g, bsize, tsize, non_negative=False).reshape(g.shape)
    s_eff = _dequantize_fp4_tile_mean(s_code, s_exp, s_tm, n, fp4_g, bsize, tsize, non_negative=True).reshape(g.shape)
    return m_eff, s_eff


def _store_updated_param(p: torch.Tensor, w_next: torch.Tensor, *, use_sr: bool) -> None:
    device = p.device
    if p.dtype == torch.bfloat16 and use_sr:
        bits = w_next.view(torch.int32)
        abs_int = bits & 0x7FFFFFFF
        is_nan = abs_int > 0x7F800000
        rand16 = torch.randint(0, 65536, size=bits.shape, device=device, dtype=torch.int32)
        rounded_abs = torch.clamp((abs_int + rand16) & -65536, max=0x7F7F0000)
        sign_bit = bits & -2147483648
        out_int = torch.where(is_nan, (bits | 0x00400000) & -65536, sign_bit | rounded_abs)
        p.copy_(out_int.view(torch.float32).to(torch.bfloat16))
    elif p.dtype == torch.float16 and use_sr:
        bits = w_next.contiguous().view(torch.int32)
        abs_int = bits & 0x7FFFFFFF
        is_nan = abs_int > 0x7F800000
        exp_f32 = (abs_int >> 23) & 0xFF
        sub_shift = torch.clamp(113 - exp_f32, min=0, max=11)
        total_shift = (13 + sub_shift).to(torch.int32)
        mask_bits = ((torch.ones_like(total_shift) << total_shift) - 1).to(torch.int32)
        raw_rand = torch.randint(0, 1 << 24, size=bits.shape, device=device, dtype=torch.int32)
        noise = ((raw_rand >> (24 - total_shift)) & mask_bits).to(torch.int32)
        thresh = raw_rand.to(torch.float32) * 3.552713678800501e-15
        min_sub = torch.tensor(0x33800000, dtype=torch.int32, device=device)
        zero_i32 = torch.zeros((), dtype=torch.int32, device=device)
        sub_under = torch.where(abs_int.view(torch.float32) > thresh, min_sub, zero_i32)
        rounded_abs = torch.where(exp_f32 < 103, sub_under, (abs_int + noise) & (~mask_bits))
        rounded_abs = torch.clamp(rounded_abs, max=0x477FE000).to(torch.int32)
        sign_bit = (bits & -2147483648).to(torch.int32)
        out_int = torch.where(is_nan, (bits | 0x00400000).to(torch.int32), sign_bit | rounded_abs)
        p.copy_(out_int.view(torch.float32).to(torch.float16))
    elif p.dtype == torch.float16:
        p.copy_(torch.clamp(w_next, -65504.0, 65504.0).to(torch.float16))
    else:
        p.copy_(w_next.to(p.dtype))
