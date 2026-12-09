from __future__ import annotations

from typing import Any, Callable, Dict, Iterable, Literal, Optional, Tuple

import torch
from torch.optim import Optimizer

from .._capabilities import resolve_auto_optimizer_mode
from .._quant_common import pack_2x8_into_int16, unpack_int16_to_2x8
from .._warnings import warn_experimental
from ._t2_l1_step import (
    _derive_param_weyl_sr,
    _persist_quantized_state,
    _reconstruct_prev_state,
    _step_fused_buckets,
    _step_triton_tensor,
    _store_updated_param,
    _try_rust_cpu_fp8_step,
)
from .kernels import is_triton_fp8_packed16_available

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

        param_ids = [p_id for grp in sd_clean.get("param_groups", []) for p_id in grp.get("params", [])]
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
                            if isinstance(sv, torch.Tensor)
                            else sv
                        )

    @torch.no_grad()
    def step(self, closure: Optional[Callable[[], float]] = None) -> Optional[float]:  # type: ignore[override]
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        for g_idx, group in enumerate(self.param_groups):
            lr, (beta1, beta2) = float(group["lr"]), group["betas"]
            eps, wd = float(group["eps"]), float(group["weight_decay"])
            mode, var_type = str(group["state_mode"]), str(group["variance_type"])
            var_temper = float(group["variance_temper"])
            bsize, tsize = int(group["block_size"]), int(group["tile_size"])
            use_bound, use_cautious = bool(group["bound"]), bool(group["cautious"])
            use_cwd, use_sr = bool(group["cautious_weight_decay"]), bool(group["stochastic_rounding"])
            v_reset = group.get("v_reset_interval", self.defaults.get("v_reset_interval"))
            if v_reset is not None and (isinstance(v_reset, bool) or not isinstance(v_reset, int) or v_reset <= 0):
                raise ValueError(f"v_reset_interval must be a positive integer or None, got {v_reset!r}.")

            handled_ids = _step_fused_buckets(
                self._fused_buckets.get(g_idx),
                g_idx,
                self._advance_s_step,
                mode=mode,
                bsize=bsize,
                lr=lr,
                beta1=beta1,
                beta2=beta2,
                eps=eps,
                wd=wd,
                var_type=var_type,
                var_temper=var_temper,
                use_bound=use_bound,
                use_cautious=use_cautious,
                use_cwd=use_cwd,
                use_sr=use_sr,
                v_reset=v_reset,
            )
            if len(handled_ids) == len(group["params"]):
                continue

            for p_idx, p in enumerate(group["params"]):
                if id(p) in handled_ids or p.grad is None:
                    continue
                if p.grad.is_sparse:
                    raise RuntimeError("LuminaVL1Experimental does not support sparse gradients.")

                st = self.state[p]
                step_num = int(st.get("step", 0)) + 1
                prev_s_step = int(st.get("s_step", max(step_num - 1, 0)))
                s_step, reset_s = self._advance_s_step(prev_s_step, step_num, mode, v_reset)
                st["step"], st["s_step"] = step_num, s_step
                device = p.device

                can_triton = (
                    bsize in (16, 32)
                    and p.is_cuda
                    and p.is_contiguous()
                    and p.dtype in (torch.float32, torch.bfloat16, torch.float16)
                    and mode in ("fp8_packed16", "mix_fp8_fp4", "fp4_packed8")
                    and is_triton_fp8_packed16_available()
                )
                if can_triton:
                    sr_seed = 1337 + g_idx * 1009 + p_idx * 10007
                    _step_triton_tensor(
                        p, p.grad.detach(), st, mode=mode, bsize=bsize, lr=lr, beta1=beta1, beta2=beta2,
                        eps=eps, wd=wd, var_type=var_type, var_temper=var_temper, step_num=step_num,
                        s_step=s_step, use_bound=use_bound, use_cautious=use_cautious, use_cwd=use_cwd,
                        use_sr=use_sr, sr_seed=sr_seed,
                    )
                    continue
                if _try_rust_cpu_fp8_step(
                    self._rust_fp8_step, p, st, mode=mode, bsize=bsize, lr=lr, beta1=beta1, beta2=beta2,
                    eps=eps, wd=wd, var_type=var_type, var_temper=var_temper, step_num=step_num,
                    use_bound=use_bound, use_cautious=use_cautious, use_cwd=use_cwd, use_sr=use_sr, v_reset=v_reset,
                ):
                    continue

                g = torch.nan_to_num(p.grad.detach().to(torch.float32), nan=0.0, posinf=0.0, neginf=0.0)
                w = p.detach().to(torch.float32)
                m_prev, s_prev = _reconstruct_prev_state(st, p, g, mode=mode, step_num=step_num, bsize=bsize, tsize=tsize)
                if reset_s:
                    s_prev = torch.zeros_like(g)
                m_new = beta1 * m_prev + (1.0 - beta1) * g
                abs_d = (g - m_prev).abs() if step_num > 1 else (g - m_new).abs()
                if var_type == "rtv" and s_step > 1:
                    bc2_prev = max(1.0 - (beta2 ** (s_step - 1)), 1e-15)
                    temper_bound = var_temper * torch.maximum(s_prev / bc2_prev, m_prev.abs()) + eps
                    d_mem = abs_d / (1.0 + abs_d / temper_bound)
                else:
                    d_mem = abs_d
                s_new = beta2 * s_prev + (1.0 - beta2) * d_mem

                m_eff, s_eff = _persist_quantized_state(
                    st, m_new, s_new, g, mode=mode, device=device, bsize=bsize, tsize=tsize, use_sr=use_sr
                )
                bc1 = max(1.0 - (beta1 ** step_num), 1e-15)
                bc2 = max(1.0 - (beta2 ** s_step), 1e-15)
                raw_u = (m_eff / bc1) / (s_eff / bc2 + eps)
                u = torch.where(torch.isinf(raw_u), raw_u.sign(), raw_u / (1.0 + raw_u.abs())) if use_bound else raw_u

                if use_cautious:
                    if mode in ("fp8_packed16", "mix_fp8_fp4", "fp4_packed8"):
                        u_flat, g_flat = u.reshape(-1), g.reshape(-1)
                        numel = int(u_flat.numel())
                        pad = (-numel) % bsize
                        mask_flat = (u_flat * g_flat > 0.0).to(torch.float32)
                        if pad:
                            mask_blk = torch.nn.functional.pad(mask_flat, (0, pad)).reshape(-1, bsize)
                            n_valid: Any = torch.nn.functional.pad(
                                torch.ones(numel, dtype=torch.float32, device=device), (0, pad)
                            ).reshape(-1, bsize).sum(dim=-1, keepdim=True).clamp(min=1.0)
                        else:
                            mask_blk, n_valid = mask_flat.reshape(-1, bsize), float(bsize)
                        phi_blk = (mask_blk.sum(dim=-1, keepdim=True) / n_valid).clamp(min=1e-3)
                        u = (u_flat * (mask_blk / phi_blk).reshape(-1)[:numel]).reshape(g.shape)
                    else:
                        mask = (u * g > 0.0).to(torch.float32)
                        u = u * (mask / mask.mean().clamp(min=1e-3))

                if wd != 0.0:
                    if use_cwd:
                        wd_mask = (((u >= 0.0) & (w >= 0.0)) | ((u <= 0.0) & (w <= 0.0))).to(torch.float32)
                        w = w - lr * wd * w * wd_mask
                    else:
                        w = w - lr * wd * w

                seed_p, weyl_p = _derive_param_weyl_sr(g_idx, p_idx, step_num)
                _store_updated_param(
                    p,
                    w - lr * u,
                    use_sr=use_sr,
                    seed=seed_p,
                    step_offset=weyl_p,
                )

        return loss


__all__ = [
    "LuminaVL1Experimental",
    "StateMode",
    "VarianceMode",
    "native_fp8_supported",
    "pack_2x8_into_int16",
    "unpack_int16_to_2x8",
]
