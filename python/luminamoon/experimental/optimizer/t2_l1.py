from __future__ import annotations

import threading
from typing import Any, Callable, Dict, Iterable, Literal, Optional, Tuple

import torch
from torch.optim import Optimizer

from .._capabilities import resolve_auto_optimizer_mode
from .._warnings import warn_experimental
from .kernels import (
    is_triton_fp8_packed16_available,
    launch_triton_fp4_packed8_step,
    launch_triton_fp8_packed16_step,
    launch_triton_mix_fp8_fp4_step,
)

StateMode = Literal["auto", "fp8_packed16", "mix_fp8_fp4", "fp4_packed8", "fp4_tm", "factored2d", "fp32"]
VarianceMode = Literal["standard", "rtv"]
_VALID_STATE_MODES = frozenset({"auto", "fp8_packed16", "mix_fp8_fp4", "fp4_packed8", "fp4_tm", "factored2d", "fp32"})
_VALID_VARIANCE_MODES = frozenset({"standard", "rtv"})


def _get_rust_exp_fp8_step() -> Optional[Callable[..., Any]]:
    try:
        from luminamoon.optimizer import _luminamoon_optimizer_rs as rs  # type: ignore[attr-defined]

        avail = getattr(rs, "is_experimental_rust_available_pyo3", None)
        if callable(avail) and bool(avail()):
            return getattr(rs, "exp_t2_l1_fp8_packed16_bf16_step_pyo3", None)
    except Exception:
        pass
    return None


def native_fp8_supported(device: Optional[torch.device | str] = None) -> bool:
    """Return True if target device has native FP8 E4M3 compute support (CUDA sm_89+)."""
    if not hasattr(torch, "float8_e4m3fn"):
        return False
    if isinstance(device, str):
        dev = torch.device(device)
    elif device is not None:
        dev = device
    else:
        dev = torch.device("cpu")
    if dev.type != "cuda" or not torch.cuda.is_available():
        return False
    major, minor = torch.cuda.get_device_capability(dev)
    return (major > 8) or (major == 8 and minor >= 9)


def pack_2x8_into_int16(lo_u8: torch.Tensor, hi_u8: torch.Tensor) -> torch.Tensor:
    """Slice-pack two 8-bit code tensors into one coalesced 16-bit (int16) buffer.

    Works on all CPUs and GPUs without native FP8 hardware support.
    """
    packed_i32 = (lo_u8.to(torch.int32) & 0xFF) | ((hi_u8.to(torch.int32) & 0xFF) << 8)
    return packed_i32.to(torch.int16)


def unpack_int16_to_2x8(packed_i16: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """Unpack one 16-bit buffer back into two 8-bit code tensors ``(lo_u8, hi_u8)``."""
    u16 = packed_i16.to(torch.int32) & 0xFFFF
    lo = (u16 & 0xFF).to(torch.uint8)
    hi = ((u16 >> 8) & 0xFF).to(torch.uint8)
    return lo, hi

# Exact FP4 E2M1 non-negative magnitudes (signed: 4-bit = 1 sign + 3 mag index).
_FP4_POS_LIST = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0]


def _build_fp8_e4m3_pos_list() -> list[float]:
    vals = [0.0]
    for m in range(1, 8):
        vals.append((2.0 ** -6) * (m / 8.0))
    for e in range(1, 16):
        for m in range(8):
            if e == 15 and m == 7:
                continue
            vals.append((2.0 ** (e - 7)) * (1.0 + m / 8.0))
    vals.sort()
    return vals


_FP8_POS_LIST = _build_fp8_e4m3_pos_list()
_GRID_CACHE_LOCK = threading.Lock()
_GRID_CACHE: Dict[Tuple[str, str], torch.Tensor] = {}


def _get_grid(kind: str, device: torch.device) -> torch.Tensor:
    key = (kind, str(device))
    with _GRID_CACHE_LOCK:
        grid = _GRID_CACHE.get(key)
    if grid is None:
        src = _FP8_POS_LIST if kind == "fp8" else _FP4_POS_LIST
        grid = torch.tensor(src, dtype=torch.float32, device=device)
        with _GRID_CACHE_LOCK:
            _GRID_CACHE[key] = grid
    return grid


def _quantize_e8m0(
    x: torch.Tensor,
    grid: torch.Tensor,
    block_size: int,
    *,
    pack_nibbles: bool,
    stochastic: bool,
) -> Tuple[torch.Tensor, torch.Tensor, int]:
    """Quantize a flat fp32 tensor into E8M0 block exponents + packed codes."""
    flat = x.reshape(-1)
    numel = int(flat.numel())
    pad = (-numel) % block_size
    if pad:
        flat = torch.nn.functional.pad(flat, (0, pad))
    blocks = flat.reshape(-1, block_size)

    max_abs = blocks.abs().amax(dim=-1, keepdim=True)
    max_grid = float(grid[-1].item())
    safe_max = torch.clamp(max_abs, min=1e-38)
    exp = torch.ceil(torch.log2(safe_max / max_grid)).clamp(-126.0, 127.0)
    exp_i8 = torch.where(max_abs > 0.0, exp, torch.zeros_like(exp)).to(torch.int8)
    scale = torch.where(max_abs > 0.0, torch.pow(2.0, exp_i8.to(torch.float32)), torch.ones_like(max_abs))

    scaled = blocks / scale
    neg = scaled < 0.0
    mag = scaled.abs().clamp(0.0, max_grid)

    idx_hi = torch.searchsorted(grid, mag, right=True).clamp(1, int(grid.numel()) - 1)
    idx_lo = idx_hi - 1
    lo = grid[idx_lo]
    hi = grid[idx_hi]
    frac = ((mag - lo) / (hi - lo).clamp(min=1e-38)).clamp(0.0, 1.0)

    if stochastic:
        u = torch.rand_like(frac)
        mag_idx = torch.where(u < frac, idx_hi, idx_lo)
    else:
        mag_idx = torch.where(frac >= 0.5, idx_hi, idx_lo)

    if pack_nibbles:
        # 4-bit code: bit 3 = sign, bits 0..2 = mag_idx (0..7), packed 2 codes per uint8.
        codes4 = (neg.to(torch.uint8) << 3) | mag_idx.to(torch.uint8)
        flat4 = codes4.reshape(-1)
        if flat4.numel() % 2 != 0:
            flat4 = torch.nn.functional.pad(flat4, (0, 1))
        packed = (flat4[0::2] & 0x0F) | ((flat4[1::2] & 0x0F) << 4)
        return packed, exp_i8.squeeze(-1), numel

    # 8-bit code: bit 7 = sign, bits 0..6 = mag_idx (0..126).
    codes8 = (neg.to(torch.uint8) << 7) | mag_idx.to(torch.uint8)
    return codes8.reshape(-1), exp_i8.squeeze(-1), numel


def _dequantize_e8m0(
    codes: torch.Tensor,
    exp_i8: torch.Tensor,
    numel: int,
    grid: torch.Tensor,
    block_size: int,
    *,
    pack_nibbles: bool,
) -> torch.Tensor:
    padded = ((numel + block_size - 1) // block_size) * block_size
    if pack_nibbles:
        lo_n = codes & 0x0F
        hi_n = (codes >> 4) & 0x0F
        unpacked = torch.stack((lo_n, hi_n), dim=-1).reshape(-1)[:padded]
        neg = (unpacked & 0x08) != 0
        mag_idx = (unpacked & 0x07).to(torch.long)
    else:
        unpacked = codes[:padded]
        neg = (unpacked & 0x80) != 0
        mag_idx = (unpacked & 0x7F).to(torch.long)

    mags = grid[mag_idx].reshape(-1, block_size)
    signs = torch.where(neg.reshape(-1, block_size), -1.0, 1.0)
    scales = torch.pow(2.0, exp_i8.to(torch.float32)).unsqueeze(-1)
    return (signs * mags * scales).reshape(-1)[:numel]


def _quantize_fp4_tile_mean(
    x: torch.Tensor,
    grid: torch.Tensor,
    block_size: int,
    tile_size: int,
    *,
    non_negative: bool,
    stochastic: bool,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, int]:
    flat = x.reshape(-1)
    numel = int(flat.numel())
    pad = (-numel) % tile_size
    if pad:
        flat_pad = torch.nn.functional.pad(flat, (0, pad))
        valid = torch.nn.functional.pad(
            torch.ones(numel, dtype=torch.float32, device=flat.device), (0, pad)
        ).reshape(-1, tile_size)
    else:
        flat_pad = flat
        valid = None
    tiles = flat_pad.reshape(-1, tile_size)
    if valid is not None:
        denom = valid.sum(dim=-1, keepdim=True).clamp(min=1.0)
        means = (tiles / denom).sum(dim=-1)
    else:
        means = (tiles / float(tile_size)).sum(dim=-1)
    res = (tiles - means.unsqueeze(-1)).reshape(-1)[:numel]
    packed, exp_i8, _ = _quantize_e8m0(res, grid, block_size, pack_nibbles=True, stochastic=stochastic)
    return packed, exp_i8, means.to(torch.float32), numel


def _dequantize_fp4_tile_mean(
    packed: torch.Tensor,
    exp_i8: torch.Tensor,
    means: torch.Tensor,
    numel: int,
    grid: torch.Tensor,
    block_size: int,
    tile_size: int,
    *,
    non_negative: bool,
) -> torch.Tensor:
    res = _dequantize_e8m0(packed, exp_i8, numel, grid, block_size, pack_nibbles=True)
    pad = (-numel) % tile_size
    if pad:
        res_pad = torch.nn.functional.pad(res, (0, pad))
    else:
        res_pad = res
    out = (res_pad.reshape(-1, tile_size) + means.unsqueeze(-1)).reshape(-1)[:numel]
    if non_negative:
        out = out.clamp(min=0.0)
    return out


class LuminaVL1Experimental(Optimizer):
    """Experimental zero-sqrt T2-L1 optimizer with low-bit quantized states.

    Modes (state footprint at default ``block_size=32``):
      - ``"auto"``: Automatically selects ``"mix_fp8_fp4"`` (~1.69 B/param).
      - ``"fp8_packed16"``: Two 8-bit FP8 E4M3 states (m, s) packed into a single 16-bit buffer
        with E8M0 block scaling (~2.06 B/param; ~2.125 B/param at ``block_size=16``).
      - ``"mix_fp8_fp4"``: FP8 E4M3 momentum + signed FP4 E2M1 + block Tile-Mean L1 scale (~1.69 B/param).
      - ``"fp4_packed8"``: Signed FP4 momentum + unsigned FP4 L1 scale packed into 1 byte/param (~1.06 B/param).
      - ``"fp4_tm"``: FP4 E2M1 + Tile-Mean for both states (~1.16 B/param).
      - ``"factored2d"``: BF16 momentum + row/col factored L1 scale for 2D+ tensors (~2.0 B/param).
      - ``"fp32"``: Uncompressed FP32 reference (8.0 B/param).
    """

    def __init__(
        self,
        params: Iterable[Any],
        lr: float = 1e-3,
        betas: Tuple[float, float] = (0.9, 0.99),
        eps: float = 1e-8,
        weight_decay: float = 0.0,
        *,
        state_mode: StateMode = "auto",
        variance_type: VarianceMode = "rtv",
        variance_temper: float = 3.0,
        block_size: int = 32,
        tile_size: int = 256,
        bound: bool = True,
        cautious: bool = True,
        cautious_weight_decay: bool = False,
        stochastic_rounding: bool = True,
        fuse_tensors: bool = False,
        v_reset_interval: Optional[int] = None,
        warn: bool = True,
    ) -> None:
        if state_mode not in _VALID_STATE_MODES:
            raise ValueError(f"Unsupported state_mode={state_mode!r}; expected one of {sorted(_VALID_STATE_MODES)}.")
        resolved_mode = resolve_auto_optimizer_mode() if state_mode == "auto" else state_mode
        warn_experimental(
            "luminamoon.experimental.optimizer.LuminaVL1Experimental",
            f"Running in state_mode={resolved_mode!r} (requested={state_mode!r}), variance_type={variance_type!r}.",
            warn=warn,
            stacklevel=3,
        )
        if variance_type not in _VALID_VARIANCE_MODES:
            raise ValueError(
                f"Unsupported variance_type={variance_type!r}; expected one of {sorted(_VALID_VARIANCE_MODES)}."
            )
        if variance_temper <= 0.0:
            raise ValueError(f"variance_temper must be positive, got {variance_temper}.")
        if lr < 0.0:
            raise ValueError(f"lr must be non-negative, got {lr}.")
        if not (0.0 <= betas[0] < 1.0 and 0.0 <= betas[1] < 1.0):
            raise ValueError(f"betas must lie in [0, 1), got {betas}.")
        if eps <= 0.0:
            raise ValueError(f"eps must be positive, got {eps}.")
        if block_size <= 0 or tile_size < block_size or tile_size % block_size != 0:
            raise ValueError("tile_size must be a positive multiple of block_size.")
        if v_reset_interval is not None and (
            isinstance(v_reset_interval, bool) or not isinstance(v_reset_interval, int) or v_reset_interval <= 0
        ):
            raise ValueError(f"v_reset_interval must be a positive integer or None, got {v_reset_interval!r}.")

        self.requested_state_mode: StateMode = state_mode
        self.resolved_state_mode: str = resolved_mode
        defaults = dict(
            lr=float(lr),
            betas=(float(betas[0]), float(betas[1])),
            eps=float(eps),
            weight_decay=float(weight_decay),
            state_mode=resolved_mode,
            variance_type=variance_type,
            variance_temper=float(variance_temper),
            block_size=int(block_size),
            tile_size=int(tile_size),
            bound=bool(bound),
            cautious=bool(cautious),
            cautious_weight_decay=bool(cautious_weight_decay),
            stochastic_rounding=bool(stochastic_rounding),
            fuse_tensors=bool(fuse_tensors),
            v_reset_interval=v_reset_interval,
        )
        super().__init__(params, defaults)
        self._rust_fp8_step = _get_rust_exp_fp8_step()
        self._fused_buckets: Dict[int, list[Dict[str, Any]]] = {}
        if fuse_tensors:
            self._build_fused_buckets()

    def _build_fused_buckets(self) -> None:
        """Pack CUDA parameters of identical (device, dtype) into 1 flat contiguous buffer for 1-launch Triton stepping."""
        self._fused_buckets.clear()
        for g_idx, group in enumerate(self.param_groups):
            if not bool(group.get("fuse_tensors", False)):
                continue
            by_key: Dict[Tuple[str, torch.dtype], list[torch.Tensor]] = {}
            for p in group["params"]:
                if isinstance(p, torch.Tensor) and p.is_cuda and p.dtype in (torch.float32, torch.bfloat16, torch.float16):
                    by_key.setdefault((str(p.device), p.dtype), []).append(p)
            buckets: list[Dict[str, Any]] = []
            for (_dev_str, dt), plist in by_key.items():
                if not plist:
                    continue
                total = sum(int(p.numel()) for p in plist)
                dev = plist[0].device
                flat_w = torch.empty(total, device=dev, dtype=dt)
                flat_g = torch.empty(total, device=dev, dtype=dt)
                views_g: list[torch.Tensor] = []
                offset = 0
                with torch.no_grad():
                    for p in plist:
                        n = int(p.numel())
                        sl_w = flat_w[offset : offset + n].view(p.shape)
                        sl_w.copy_(p.data)
                        p.data = sl_w
                        views_g.append(flat_g[offset : offset + n].view(p.shape))
                        offset += n
                buckets.append({
                    "params": plist,
                    "flat_w": flat_w,
                    "flat_g": flat_g,
                    "views_g": views_g,
                    "step": 0,
                    "s_step": 0,
                    "state": {},
                })
            if buckets:
                self._fused_buckets[g_idx] = buckets

    @staticmethod
    def _advance_s_step(
        prev_s_step: int,
        step_num: int,
        mode: str,
        v_reset_interval: Optional[int],
    ) -> Tuple[int, bool]:
        """Compute local variance bias-correction step and whether to reset second-moment state."""
        if v_reset_interval is None or mode == "fp32":
            return step_num, False
        if step_num <= 1:
            return 1, False
        if prev_s_step >= v_reset_interval:
            return 1, True
        return prev_s_step + 1, False

    def state_bytes(self) -> int:
        """Return resident bytes held by all optimizer state tensors."""
        total = 0
        for st in self.state.values():
            for val in st.values():
                if isinstance(val, torch.Tensor):
                    total += int(val.numel() * val.element_size())
        for buckets in self._fused_buckets.values():
            for blk in buckets:
                for val in blk["state"].values():
                    if isinstance(val, torch.Tensor):
                        total += int(val.numel() * val.element_size())
        return total

    def state_dict(self) -> Dict[str, Any]:
        """Export optimizer state including fused bucket tensors when fuse_tensors=True."""
        sd = super().state_dict()
        if self._fused_buckets:
            fused_export: Dict[int, list[Dict[str, Any]]] = {}
            for g_idx, buckets in self._fused_buckets.items():
                fused_export[g_idx] = [
                    {
                        "step": int(blk["step"]),
                        "s_step": int(blk.get("s_step", blk["step"])),
                        "state": {
                            sk: (sv.detach().clone() if isinstance(sv, torch.Tensor) else sv)
                            for sk, sv in blk["state"].items()
                        },
                    }
                    for blk in buckets
                ]
            sd["_fused_buckets_state"] = fused_export
        return sd

    def load_state_dict(self, state_dict: Dict[str, Any]) -> None:
        """Reload state while preserving integer/packed quantized dtypes and float32 metadata."""
        preserved_keys = {
            "ms_i16", "m_u8", "s_pack", "ms_u8", "m_code", "s_code",
            "m_exp", "s_exp", "s_tm", "m_tm", "s_row", "s_col", "m", "s",
        }
        fused_saved = state_dict.get("_fused_buckets_state")
        sd_clean = {k: v for k, v in state_dict.items() if k != "_fused_buckets_state"}
        raw_states = sd_clean.get("state", {})
        saved_raw: Dict[Any, Dict[str, torch.Tensor]] = {}
        for k_id, st_dict in raw_states.items():
            if not isinstance(st_dict, dict):
                continue
            kept = {
                sk: sv.detach().clone()
                for sk, sv in st_dict.items()
                if sk in preserved_keys and isinstance(sv, torch.Tensor)
            }
            if kept:
                saved_raw[k_id] = kept

        super().load_state_dict(sd_clean)
        for grp in self.param_groups:
            grp.setdefault("v_reset_interval", self.defaults.get("v_reset_interval"))

        param_ids = [
            p_id for grp in sd_clean.get("param_groups", []) for p_id in grp.get("params", [])
        ]
        params_flat = [p for grp in self.param_groups for p in grp.get("params", [])]
        for p_id, p in zip(param_ids, params_flat):
            st = self.state.get(p)
            if not isinstance(st, dict):
                continue
            if isinstance(st.get("step"), torch.Tensor):
                st["step"] = int(st["step"].item())
            if isinstance(st.get("s_step"), torch.Tensor):
                st["s_step"] = int(st["s_step"].item())
            raw_for_p = saved_raw.get(p_id)
            if raw_for_p:
                for sk, sv in raw_for_p.items():
                    st[sk] = sv.to(device=p.device, dtype=sv.dtype, copy=True).contiguous()
        for g_idx, buckets in self._fused_buckets.items():
            saved_blks = fused_saved.get(g_idx) if isinstance(fused_saved, dict) else None
            for blk_idx, blk in enumerate(buckets):
                blk["state"].clear()
                blk["step"] = 0
                blk["s_step"] = 0
                if isinstance(saved_blks, list) and blk_idx < len(saved_blks):
                    entry = saved_blks[blk_idx]
                    blk["step"] = int(entry.get("step", 0))
                    blk["s_step"] = int(entry.get("s_step", blk["step"]))
                    dev = blk["flat_w"].device
                    for sk, sv in entry.get("state", {}).items():
                        blk["state"][sk] = (
                            sv.to(device=dev, dtype=sv.dtype, copy=True).contiguous()
                            if isinstance(sv, torch.Tensor) else sv
                        )

    @torch.no_grad()
    def step(self, closure: Optional[Callable[[], float]] = None) -> Optional[float]:  # type: ignore[override]
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        for g_idx, group in enumerate(self.param_groups):
            lr = float(group["lr"])
            beta1, beta2 = group["betas"]
            eps = float(group["eps"])
            wd = float(group["weight_decay"])
            mode = str(group["state_mode"])
            var_type = str(group["variance_type"])
            var_temper = float(group["variance_temper"])
            bsize = int(group["block_size"])
            tsize = int(group["tile_size"])
            use_bound = bool(group["bound"])
            use_cautious = bool(group["cautious"])
            use_cwd = bool(group["cautious_weight_decay"])
            use_sr = bool(group["stochastic_rounding"])
            v_reset = group.get("v_reset_interval", self.defaults.get("v_reset_interval"))
            if v_reset is not None and (isinstance(v_reset, bool) or not isinstance(v_reset, int) or v_reset <= 0):
                raise ValueError(f"v_reset_interval must be a positive integer or None, got {v_reset!r}.")

            # Single-launch flat bucket path on CUDA (reduces per-tensor Python/Triton launch overhead).
            buckets = self._fused_buckets.get(g_idx)
            if (
                buckets
                and bsize in (16, 32)
                and mode in ("fp8_packed16", "mix_fp8_fp4", "fp4_packed8")
                and is_triton_fp8_packed16_available()
            ):
                handled_ids: set[int] = set()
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
                        # Fall back to per-parameter stepping when any parameter in the bucket has grad=None
                        # so frozen/unused parameters never receive spurious momentum decay or weight decay.
                        continue
                    foreach_copy = getattr(torch, "_foreach_copy_", None)
                    if callable(foreach_copy):
                        foreach_copy(dst_present, grads_present)
                    else:
                        for dst_g, src_g in zip(dst_present, grads_present):
                            dst_g.copy_(src_g)

                    blk["step"] += 1
                    step_num = int(blk["step"])
                    prev_s_step = int(blk.get("s_step", max(step_num - 1, 0)))
                    s_step, _ = self._advance_s_step(prev_s_step, step_num, mode, v_reset)
                    blk["s_step"] = s_step
                    st_b = blk["state"]
                    n_elems = int(flat_w.numel())
                    n_blks = (n_elems + bsize - 1) // bsize
                    padded = n_blks * bsize
                    dev = flat_w.device
                    bf16_sr = bool(use_sr and flat_w.dtype == torch.bfloat16)
                    fp16_sr = bool(use_sr and flat_w.dtype == torch.float16)
                    sr_seed = 1337 + g_idx * 1009 + blk_idx * 101

                    if mode == "fp8_packed16":
                        if "ms_i16" not in st_b:
                            st_b["ms_i16"] = torch.zeros(padded, dtype=torch.int16, device=dev)
                            st_b["m_exp"] = torch.zeros(n_blks, dtype=torch.int8, device=dev)
                            st_b["s_exp"] = torch.zeros(n_blks, dtype=torch.int8, device=dev)
                        launch_triton_fp8_packed16_step(
                            flat_w, flat_g, st_b["ms_i16"], st_b["m_exp"], st_b["s_exp"],
                            lr=lr, beta1=beta1, beta2=beta2, eps=eps, wd=wd, var_temper=var_temper,
                            step_num=step_num, block_size=bsize,
                            use_rtv=(var_type == "rtv"), use_bound=use_bound,
                            use_cautious=use_cautious, use_cwd=use_cwd,
                            use_bf16_sr=bf16_sr, use_fp16_sr=fp16_sr, sr_seed=sr_seed, s_step=s_step,
                        )
                    elif mode == "mix_fp8_fp4":
                        if "m_u8" not in st_b:
                            st_b["m_u8"] = torch.zeros(padded, dtype=torch.uint8, device=dev)
                            st_b["s_pack"] = torch.zeros(padded // 2, dtype=torch.uint8, device=dev)
                            st_b["m_exp"] = torch.zeros(n_blks, dtype=torch.int8, device=dev)
                            st_b["s_exp"] = torch.zeros(n_blks, dtype=torch.int8, device=dev)
                            st_b["s_tm"] = torch.zeros(n_blks, dtype=torch.float32, device=dev)
                        launch_triton_mix_fp8_fp4_step(
                            flat_w, flat_g, st_b["m_u8"], st_b["s_pack"], st_b["m_exp"], st_b["s_exp"],
                            st_b["s_tm"],
                            lr=lr, beta1=beta1, beta2=beta2, eps=eps, wd=wd, var_temper=var_temper,
                            step_num=step_num, block_size=bsize,
                            use_rtv=(var_type == "rtv"), use_bound=use_bound,
                            use_cautious=use_cautious, use_cwd=use_cwd,
                            use_bf16_sr=bf16_sr, use_fp16_sr=fp16_sr, sr_seed=sr_seed, s_step=s_step,
                        )
                    else:
                        if "ms_u8" not in st_b:
                            st_b["ms_u8"] = torch.zeros(padded, dtype=torch.uint8, device=dev)
                            st_b["m_exp"] = torch.zeros(n_blks, dtype=torch.int8, device=dev)
                            st_b["s_exp"] = torch.zeros(n_blks, dtype=torch.int8, device=dev)
                        launch_triton_fp4_packed8_step(
                            flat_w, flat_g, st_b["ms_u8"], st_b["m_exp"], st_b["s_exp"],
                            lr=lr, beta1=beta1, beta2=beta2, eps=eps, wd=wd, var_temper=var_temper,
                            step_num=step_num, block_size=bsize,
                            use_rtv=(var_type == "rtv"), use_bound=use_bound,
                            use_cautious=use_cautious, use_cwd=use_cwd,
                            use_bf16_sr=bf16_sr, use_fp16_sr=fp16_sr, sr_seed=sr_seed, s_step=s_step,
                        )
                    for p in plist:
                        handled_ids.add(id(p))
                if len(handled_ids) == len(group["params"]):
                    continue
            else:
                handled_ids = set()

            for p_idx, p in enumerate(group["params"]):
                if id(p) in handled_ids:
                    continue
                if p.grad is None:
                    continue
                if p.grad.is_sparse:
                    raise RuntimeError("LuminaVL1Experimental does not support sparse gradients.")

                st = self.state[p]
                step_num = int(st.get("step", 0)) + 1
                prev_s_step = int(st.get("s_step", max(step_num - 1, 0)))
                s_step, reset_s = self._advance_s_step(prev_s_step, step_num, mode, v_reset)
                st["step"] = step_num
                st["s_step"] = s_step
                device = p.device

                # Fast fused Triton GPU paths (fp8_packed16, mix_fp8_fp4, fp4_packed8), including BF16/FP16 SR.
                can_triton = (
                    bsize in (16, 32)
                    and p.is_cuda
                    and p.is_contiguous()
                    and p.dtype in (torch.float32, torch.bfloat16, torch.float16)
                    and is_triton_fp8_packed16_available()
                )
                bf16_sr = bool(use_sr and p.dtype == torch.bfloat16)
                fp16_sr = bool(use_sr and p.dtype == torch.float16)
                sr_seed = 1337 + g_idx * 1009 + p_idx * 10007
                if can_triton and mode == "fp8_packed16":
                    n_elems = int(p.numel())
                    n_blks = (n_elems + bsize - 1) // bsize
                    if "ms_i16" not in st:
                        st["ms_i16"] = torch.zeros(n_blks * bsize, dtype=torch.int16, device=device)
                        st["m_exp"] = torch.zeros(n_blks, dtype=torch.int8, device=device)
                        st["s_exp"] = torch.zeros(n_blks, dtype=torch.int8, device=device)
                    launch_triton_fp8_packed16_step(
                        p, p.grad.detach(), st["ms_i16"], st["m_exp"], st["s_exp"],
                        lr=lr, beta1=beta1, beta2=beta2, eps=eps, wd=wd, var_temper=var_temper,
                        step_num=step_num, block_size=bsize,
                        use_rtv=(var_type == "rtv"), use_bound=use_bound,
                        use_cautious=use_cautious, use_cwd=use_cwd,
                        use_bf16_sr=bf16_sr, use_fp16_sr=fp16_sr, sr_seed=sr_seed, s_step=s_step,
                    )
                    continue
                if can_triton and mode == "mix_fp8_fp4":
                    n_elems = int(p.numel())
                    n_blks = (n_elems + bsize - 1) // bsize
                    padded = n_blks * bsize
                    if "m_u8" not in st:
                        st["m_u8"] = torch.zeros(padded, dtype=torch.uint8, device=device)
                        st["s_pack"] = torch.zeros(padded // 2, dtype=torch.uint8, device=device)
                        st["m_exp"] = torch.zeros(n_blks, dtype=torch.int8, device=device)
                        st["s_exp"] = torch.zeros(n_blks, dtype=torch.int8, device=device)
                        st["s_tm"] = torch.zeros(n_blks, dtype=torch.float32, device=device)
                    launch_triton_mix_fp8_fp4_step(
                        p, p.grad.detach(), st["m_u8"], st["s_pack"], st["m_exp"], st["s_exp"],
                        st["s_tm"],
                        lr=lr, beta1=beta1, beta2=beta2, eps=eps, wd=wd, var_temper=var_temper,
                        step_num=step_num, block_size=bsize,
                        use_rtv=(var_type == "rtv"), use_bound=use_bound,
                        use_cautious=use_cautious, use_cwd=use_cwd,
                        use_bf16_sr=bf16_sr, use_fp16_sr=fp16_sr, sr_seed=sr_seed, s_step=s_step,
                    )
                    continue
                if can_triton and mode == "fp4_packed8":
                    n_elems = int(p.numel())
                    n_blks = (n_elems + bsize - 1) // bsize
                    if "ms_u8" not in st:
                        st["ms_u8"] = torch.zeros(n_blks * bsize, dtype=torch.uint8, device=device)
                        st["m_exp"] = torch.zeros(n_blks, dtype=torch.int8, device=device)
                        st["s_exp"] = torch.zeros(n_blks, dtype=torch.int8, device=device)
                    launch_triton_fp4_packed8_step(
                        p, p.grad.detach(), st["ms_u8"], st["m_exp"], st["s_exp"],
                        lr=lr, beta1=beta1, beta2=beta2, eps=eps, wd=wd, var_temper=var_temper,
                        step_num=step_num, block_size=bsize,
                        use_rtv=(var_type == "rtv"), use_bound=use_bound,
                        use_cautious=use_cautious, use_cwd=use_cwd,
                        use_bf16_sr=bf16_sr, use_fp16_sr=fp16_sr, sr_seed=sr_seed, s_step=s_step,
                    )
                    continue

                if (
                    self._rust_fp8_step is not None
                    and mode == "fp8_packed16"
                    and bsize == 16
                    and p.device.type == "cpu"
                    and p.dtype == torch.bfloat16
                    and p.grad.dtype == torch.bfloat16
                    and not use_sr
                    and v_reset is None
                ):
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
                    w_out, ms_out, em_out, es_out = self._rust_fp8_step(
                        w_u16, g_u16, ms_u16, st["m_exp"].tolist(), st["s_exp"].tolist(),
                        float(lr), float(beta1), float(beta2), float(eps), float(wd), float(var_temper),
                        int(step_num), var_type == "rtv", use_bound, use_cautious, use_cwd,
                    )
                    p.copy_(torch.tensor(w_out, dtype=torch.uint16).view(torch.bfloat16).reshape(p.shape))
                    ms_view.copy_(torch.tensor(ms_out, dtype=torch.uint16).view(torch.int16))
                    st["m_exp"].copy_(torch.tensor(em_out, dtype=torch.int8))
                    st["s_exp"].copy_(torch.tensor(es_out, dtype=torch.int8))
                    continue

                g = torch.nan_to_num(p.grad.detach().to(torch.float32), nan=0.0, posinf=0.0, neginf=0.0)
                w = p.detach().to(torch.float32)

                # Reconstruct prior m and s
                if step_num == 1:
                    m_prev = torch.zeros_like(g)
                    s_prev = torch.zeros_like(g)
                elif mode == "fp32":
                    m_prev = st["m"]
                    s_prev = st["s"]
                elif mode == "fp8_packed16":
                    fp8_g = _get_grid("fp8", device)
                    ms_raw = st["ms_i16"].reshape(-1)
                    n_elems = int(p.numel())
                    padded_n = ((n_elems + bsize - 1) // bsize) * bsize
                    if ms_raw.numel() < padded_n:
                        ms_raw = torch.nn.functional.pad(ms_raw, (0, padded_n - ms_raw.numel()))
                    m_code, s_code = unpack_int16_to_2x8(ms_raw)
                    m_prev = _dequantize_e8m0(
                        m_code, st["m_exp"], n_elems, fp8_g, bsize, pack_nibbles=False
                    ).reshape(g.shape)
                    s_prev = _dequantize_e8m0(
                        s_code, st["s_exp"], n_elems, fp8_g, bsize, pack_nibbles=False
                    ).clamp(min=0.0).reshape(g.shape)
                elif mode == "factored2d":
                    m_prev = st["m"].to(torch.float32)
                    if "s_row" in st:
                        r = st["s_row"]
                        c = st["s_col"]
                        mean_r = r.mean().clamp(min=1e-12)
                        s_prev = ((r.unsqueeze(-1) * c.unsqueeze(-2)) / mean_r).reshape(g.shape)
                    else:
                        s_prev = st["s"]
                elif mode == "mix_fp8_fp4":
                    fp8_g = _get_grid("fp8", device)
                    fp4_g = _get_grid("fp4", device)
                    m_key = "m_u8" if "m_u8" in st else "m_code"
                    s_key = "s_pack" if "s_pack" in st else "s_code"
                    m_prev = _dequantize_e8m0(
                        st[m_key], st["m_exp"], int(p.numel()), fp8_g, bsize, pack_nibbles=False
                    ).reshape(g.shape)
                    s_prev = _dequantize_fp4_tile_mean(
                        st[s_key], st["s_exp"], st["s_tm"], int(p.numel()), fp4_g, bsize, bsize, non_negative=True
                    ).reshape(g.shape)
                elif mode == "fp4_packed8":
                    fp4_g = _get_grid("fp4", device)
                    ms_u8 = st["ms_u8"]
                    m_lo = (ms_u8 & 0x0F).to(torch.uint8)
                    s_hi = ((ms_u8 >> 4) & 0x07).to(torch.uint8)
                    # Dequantize low (signed m) and high (unsigned s) 4-bit nibbles inline.
                    n_elems = int(p.numel())
                    padded = ((n_elems + bsize - 1) // bsize) * bsize
                    m_neg = (m_lo[:padded] & 0x08) != 0
                    m_mags = fp4_g[(m_lo[:padded] & 0x07).to(torch.long)].reshape(-1, bsize)
                    m_prev = (torch.where(m_neg.reshape(-1, bsize), -1.0, 1.0) * m_mags * torch.pow(2.0, st["m_exp"].to(torch.float32)).unsqueeze(-1)).reshape(-1)[:n_elems].reshape(g.shape)
                    s_mags = fp4_g[s_hi[:padded].to(torch.long)].reshape(-1, bsize)
                    s_prev = (s_mags * torch.pow(2.0, st["s_exp"].to(torch.float32)).unsqueeze(-1)).reshape(-1)[:n_elems].reshape(g.shape)
                else:  # fp4_tm
                    fp4_g = _get_grid("fp4", device)
                    m_prev = _dequantize_fp4_tile_mean(
                        st["m_code"], st["m_exp"], st["m_tm"], int(p.numel()), fp4_g, bsize, tsize, non_negative=False
                    ).reshape(g.shape)
                    s_prev = _dequantize_fp4_tile_mean(
                        st["s_code"], st["s_exp"], st["s_tm"], int(p.numel()), fp4_g, bsize, tsize, non_negative=True
                    ).reshape(g.shape)

                # Zero-sqrt T2-L1 belief update with optional RTV (Rational Tempered Variance)
                if reset_s:
                    # Periodic second-moment reset clears stale quantized s_prev while preserving m_prev.
                    s_prev = torch.zeros_like(g)
                m_new = beta1 * m_prev + (1.0 - beta1) * g
                abs_d = (g - m_prev).abs() if step_num > 1 else (g - m_new).abs()
                if var_type == "rtv" and s_step > 1:
                    bc2_prev = max(1.0 - (beta2 ** (s_step - 1)), 1e-15)
                    scale_ref = torch.maximum(s_prev / bc2_prev, m_prev.abs())
                    temper_bound = var_temper * scale_ref + eps
                    d_mem = abs_d / (1.0 + abs_d / temper_bound)
                else:
                    d_mem = abs_d
                s_new = beta2 * s_prev + (1.0 - beta2) * d_mem

                # Persist quantized state; blockwise modes step with in-register (m_new, s_new) to match fused kernels.
                if mode == "fp32":
                    st["m"] = m_new
                    st["s"] = s_new
                    m_eff, s_eff = m_new, s_new
                elif mode == "fp8_packed16":
                    fp8_g = _get_grid("fp8", device)
                    m_code, m_exp, _ = _quantize_e8m0(m_new, fp8_g, bsize, pack_nibbles=False, stochastic=use_sr)
                    s_code, s_exp, _ = _quantize_e8m0(s_new, fp8_g, bsize, pack_nibbles=False, stochastic=use_sr)
                    st["ms_i16"] = pack_2x8_into_int16(m_code, s_code)
                    st["m_exp"], st["s_exp"] = m_exp, s_exp
                    m_eff, s_eff = m_new, s_new.clamp(min=0.0)
                elif mode == "factored2d":
                    st["m"] = m_new.to(torch.bfloat16)
                    m_eff = st["m"].to(torch.float32)
                    if g.ndim >= 2:
                        s2d = s_new.reshape(g.shape[0], -1)
                        r = s2d.mean(dim=1)
                        c = s2d.mean(dim=0)
                        st["s_row"] = r
                        st["s_col"] = c
                        s_eff = ((r.unsqueeze(-1) * c.unsqueeze(-2)) / r.mean().clamp(min=1e-12)).reshape(g.shape)
                    else:
                        st["s"] = s_new
                        s_eff = s_new
                elif mode == "mix_fp8_fp4":
                    fp8_g = _get_grid("fp8", device)
                    fp4_g = _get_grid("fp4", device)
                    m_code, m_exp, _ = _quantize_e8m0(m_new, fp8_g, bsize, pack_nibbles=False, stochastic=use_sr)
                    s_code, s_exp, s_tm, _ = _quantize_fp4_tile_mean(
                        s_new, fp4_g, bsize, bsize, non_negative=True, stochastic=use_sr
                    )
                    st["m_u8"], st["m_exp"] = m_code, m_exp
                    st["s_pack"], st["s_exp"], st["s_tm"] = s_code, s_exp, s_tm
                    m_eff, s_eff = m_new, s_new.clamp(min=0.0)
                elif mode == "fp4_packed8":
                    fp4_g = _get_grid("fp4", device)
                    m_pack, m_exp, n = _quantize_e8m0(m_new, fp4_g, bsize, pack_nibbles=True, stochastic=use_sr)
                    s_pack, s_exp, _ = _quantize_e8m0(s_new.clamp(min=0.0), fp4_g, bsize, pack_nibbles=True, stochastic=use_sr)
                    padded = ((n + bsize - 1) // bsize) * bsize
                    m_n = torch.stack((m_pack & 0x0F, (m_pack >> 4) & 0x0F), dim=-1).reshape(-1)[:padded]
                    s_n = torch.stack((s_pack & 0x07, (s_pack >> 4) & 0x07), dim=-1).reshape(-1)[:padded]
                    st["ms_u8"] = (m_n | (s_n << 4)).to(torch.uint8)
                    st["m_exp"], st["s_exp"] = m_exp, s_exp
                    m_eff, s_eff = m_new, s_new.clamp(min=0.0)
                else:  # fp4_tm
                    fp4_g = _get_grid("fp4", device)
                    m_code, m_exp, m_tm, n = _quantize_fp4_tile_mean(
                        m_new, fp4_g, bsize, tsize, non_negative=False, stochastic=use_sr
                    )
                    s_code, s_exp, s_tm, _ = _quantize_fp4_tile_mean(
                        s_new, fp4_g, bsize, tsize, non_negative=True, stochastic=use_sr
                    )
                    st["m_code"], st["m_exp"], st["m_tm"] = m_code, m_exp, m_tm
                    st["s_code"], st["s_exp"], st["s_tm"] = s_code, s_exp, s_tm
                    m_eff = _dequantize_fp4_tile_mean(
                        m_code, m_exp, m_tm, n, fp4_g, bsize, tsize, non_negative=False
                    ).reshape(g.shape)
                    s_eff = _dequantize_fp4_tile_mean(
                        s_code, s_exp, s_tm, n, fp4_g, bsize, tsize, non_negative=True
                    ).reshape(g.shape)

                bc1 = max(1.0 - (beta1 ** step_num), 1e-15)
                bc2 = max(1.0 - (beta2 ** s_step), 1e-15)
                m_hat = m_eff / bc1
                s_hat = s_eff / bc2

                raw_u = m_hat / (s_hat + eps)
                u = torch.where(torch.isinf(raw_u), raw_u.sign(), raw_u / (1.0 + raw_u.abs())) if use_bound else raw_u

                if use_cautious:
                    if mode in ("fp8_packed16", "mix_fp8_fp4", "fp4_packed8"):
                        # Match single-pass blockwise cautious scaling in Triton/SIMD kernels.
                        u_flat = u.reshape(-1)
                        g_flat = g.reshape(-1)
                        numel = int(u_flat.numel())
                        pad = (-numel) % bsize
                        mask_flat = (u_flat * g_flat > 0.0).to(torch.float32)
                        if pad:
                            mask_blk = torch.nn.functional.pad(mask_flat, (0, pad)).reshape(-1, bsize)
                            valid_blk = torch.nn.functional.pad(
                                torch.ones(numel, dtype=torch.float32, device=device), (0, pad)
                            ).reshape(-1, bsize)
                            n_valid = valid_blk.sum(dim=-1, keepdim=True).clamp(min=1.0)
                        else:
                            mask_blk = mask_flat.reshape(-1, bsize)
                            n_valid = float(bsize)
                        phi_blk = (mask_blk.sum(dim=-1, keepdim=True) / n_valid).clamp(min=1e-3)
                        scale_flat = (mask_blk / phi_blk).reshape(-1)[:numel]
                        u = (u_flat * scale_flat).reshape(g.shape)
                    else:
                        mask = (u * g > 0.0).to(torch.float32)
                        phi = mask.mean().clamp(min=1e-3)
                        u = u * (mask / phi)

                if wd != 0.0:
                    if use_cwd:
                        wd_mask = (((u >= 0.0) & (w >= 0.0)) | ((u <= 0.0) & (w <= 0.0))).to(torch.float32)
                        w = w - lr * wd * w * wd_mask
                    else:
                        w = w - lr * wd * w

                w_next = w - lr * u
                if p.dtype == torch.bfloat16 and use_sr:
                    # Overflow- and NaN-safe sign-magnitude stochastic rounding into BF16.
                    bits = w_next.view(torch.int32)
                    abs_int = bits & 0x7FFFFFFF
                    is_nan = abs_int > 0x7F800000
                    rand16 = torch.randint(0, 65536, size=bits.shape, device=device, dtype=torch.int32)
                    rounded_abs = torch.clamp((abs_int + rand16) & -65536, max=0x7F7F0000)
                    sign_bit = bits & -2147483648
                    out_int = torch.where(is_nan, (bits | 0x00400000) & -65536, sign_bit | rounded_abs)
                    p.copy_(out_int.view(torch.float32).to(torch.bfloat16))
                elif p.dtype == torch.float16 and use_sr:
                    # Overflow-, NaN-, and subnormal-safe unbiased stochastic rounding into FP16.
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

        return loss


__all__ = [
    "LuminaVL1Experimental",
    "StateMode",
    "VarianceMode",
    "native_fp8_supported",
    "pack_2x8_into_int16",
    "unpack_int16_to_2x8",
]
