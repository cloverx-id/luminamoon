from __future__ import annotations

import math
from typing import Any, Callable, Dict, Iterable, List, Literal, Optional, Tuple

import torch
from torch.optim import Optimizer

from luminamoon.optimizer import LuminaV
from .._warnings import warn_experimental
from ._t2_l1_step import _derive_param_weyl_sr, _store_updated_param

Non2DBackend = Literal["luminav", "eager"]


def tiled_newton_schulz(
    mat: torch.Tensor,
    *,
    tile_size: int = 64,
    steps: int = 5,
    eps: float = 1e-7,
) -> torch.Tensor:
    """HiMuon-style tiled T x T Newton-Schulz orthogonalization for 2D matrices.

    Splits a 2D gradient/update matrix into tiles along its smaller/square blocks so
    complexity scales as O(H * W * T * K) rather than O(H * W * min(H, W) * K).
    """
    if mat.ndim != 2:
        raise ValueError(f"tiled_newton_schulz requires a 2D tensor, got shape {tuple(mat.shape)}.")
    if tile_size <= 0:
        raise ValueError(f"tile_size must be positive, got {tile_size}.")

    orig_dtype = mat.dtype
    x = mat.to(torch.float32)
    rows, cols = x.shape

    def _ns_block(block: torch.Tensor) -> torch.Tensor:
        if block.numel() == 0:
            return block.clone()
        transposed = block.shape[0] > block.shape[1]
        b = block.T if transposed else block
        max_abs = b.abs().max()
        if not torch.isfinite(max_abs) or float(max_abs.item()) <= 1e-30:
            return torch.zeros_like(block)
        b_scaled = b / max_abs
        norm = b_scaled.norm()
        if float(norm.item()) <= eps:
            return torch.zeros_like(block)
        y = b_scaled / (norm + eps)
        # Quintic Newton-Schulz polynomial coefficients (Muon / Polar-Switch standard).
        a, b_coef, c_coef = 3.4445, -4.7750, 2.0315
        for _ in range(steps):
            gram = y @ y.T
            y = a * y + (b_coef * gram + c_coef * (gram @ gram)) @ y
        return y.T if transposed else y

    if rows <= tile_size and cols <= tile_size:
        return _ns_block(x).to(orig_dtype)

    out = torch.empty_like(x)
    for r0 in range(0, rows, tile_size):
        r1 = min(r0 + tile_size, rows)
        for c0 in range(0, cols, tile_size):
            c1 = min(c0 + tile_size, cols)
            out[r0:r1, c0:c1] = _ns_block(x[r0:r1, c0:c1])
    return out.to(orig_dtype)


def project_l1_sphere(
    weight: torch.Tensor,
    *,
    radius: Optional[float] = None,
    eps: float = 1e-12,
) -> torch.Tensor:
    """Zero-sqrt rational L1-sphere projection for 2D+ weight tensors.

    Normalizes each slice along the last dimension to L1 norm ``radius``
    (default: ``weight.shape[-1]``) without a square root.
    """
    if weight.ndim < 2:
        return weight
    orig_dtype = weight.dtype
    w32 = weight.to(torch.float32)
    target = float(radius) if radius is not None else float(w32.shape[-1])
    # Infinity-norm rescaling prevents FP32 sum overflow on extreme-scale slices.
    scale = w32.abs().amax(dim=-1, keepdim=True).clamp(min=eps)
    w_scaled = w32 / scale
    l1 = w_scaled.abs().sum(dim=-1, keepdim=True).clamp(min=eps)
    return (w_scaled * (target / l1)).to(orig_dtype)


class L1SphereConstraint:
    """Experimental zero-sqrt L1-sphere weight constraint wrapper (Hyperball adaptation)."""

    def __init__(self, *, radius: Optional[float] = None, eps: float = 1e-12, warn: bool = True) -> None:
        warn_experimental("luminamoon.experimental.optimizer.L1SphereConstraint", warn=warn, stacklevel=3)
        self.radius = radius
        self.eps = float(eps)

    @torch.no_grad()
    def apply(self, params: Iterable[torch.Tensor]) -> int:
        """Project all 2D+ trainable parameters onto their L1 sphere in-place."""
        count = 0
        for p in params:
            if p.ndim >= 2:
                p.copy_(project_l1_sphere(p, radius=self.radius, eps=self.eps))
                count += 1
        return count


class LuminaVHybridSpectralExperimental(Optimizer):
    """Experimental hybrid optimizer pairing T2-L1 with tiled HiMuon Newton-Schulz on 2D matrices.

    When ``non_2d_backend="luminav"`` (default), non-2D parameters (1D biases, norm weights,
    or Conv/degenerate shapes that are supported by ``LuminaV``) are delegated to the
    production ``LuminaV(buffer="t2")`` engine (Triton/SIMD/CubeCL, production trust-region
    and cautious clamping semantics). Set ``non_2d_backend="eager"`` to run pure Python T2-L1
    on non-2D tensors as well.
    """

    def __init__(
        self,
        params: Iterable[Any],
        lr: float = 1e-3,
        betas: Tuple[float, float] = (0.9, 0.99),
        eps: float = 1e-8,
        weight_decay: float = 0.0,
        *,
        tile_size: int = 64,
        ns_steps: int = 5,
        cautious: bool = True,
        l1_sphere_radius: Optional[float] = None,
        stochastic_rounding: bool = False,
        non_2d_backend: Non2DBackend = "luminav",
        warn: bool = True,
    ) -> None:
        if lr < 0.0:
            raise ValueError(f"Invalid learning rate: {lr}")
        if not (0.0 <= betas[0] < 1.0 and 0.0 <= betas[1] < 1.0):
            raise ValueError(f"Invalid betas: {betas}")
        if eps <= 0.0:
            raise ValueError(f"Invalid eps: {eps}")
        if tile_size <= 0:
            raise ValueError(f"tile_size must be positive, got {tile_size}.")
        if ns_steps < 0:
            raise ValueError(f"ns_steps must be non-negative, got {ns_steps}.")
        if l1_sphere_radius is not None:
            if isinstance(l1_sphere_radius, bool) or not math.isfinite(float(l1_sphere_radius)) or float(l1_sphere_radius) <= 0.0:
                raise ValueError(f"l1_sphere_radius must be a finite positive float or None, got {l1_sphere_radius!r}.")
            l1_sphere_radius = float(l1_sphere_radius)
        if non_2d_backend not in ("luminav", "eager"):
            raise ValueError(f"non_2d_backend must be 'luminav' or 'eager', got {non_2d_backend!r}.")
        warn_experimental("luminamoon.experimental.optimizer.LuminaVHybridSpectralExperimental", warn=warn, stacklevel=3)
        defaults = dict(
            lr=float(lr),
            betas=(float(betas[0]), float(betas[1])),
            eps=float(eps),
            weight_decay=float(weight_decay),
            tile_size=int(tile_size),
            ns_steps=int(ns_steps),
            cautious=bool(cautious),
            l1_sphere_radius=l1_sphere_radius,
            stochastic_rounding=bool(stochastic_rounding),
            non_2d_backend=str(non_2d_backend),
        )
        self._aux_luminav: Optional[LuminaV] = None
        self._aux_param_ids: Tuple[Tuple[int, ...], ...] = ()
        super().__init__(params, defaults)

    @property
    def aux_optimizer(self) -> Optional[LuminaV]:
        """Return the internal production ``LuminaV`` instance handling delegated non-2D params, if any."""
        return self._aux_luminav

    @staticmethod
    def _is_spectral_2d(p: torch.Tensor) -> bool:
        return p.ndim == 2 and min(p.shape) >= 2

    @staticmethod
    def _can_delegate_to_luminav(p: torch.Tensor) -> bool:
        if p.dtype not in (torch.float32, torch.bfloat16, torch.float16):
            return False
        if p.device.type == "cpu" and not p.is_contiguous():
            return False
        return True

    def add_param_group(self, param_group: Dict[str, Any]) -> None:
        backend = param_group.get("non_2d_backend", self.defaults.get("non_2d_backend", "luminav"))
        if backend not in ("luminav", "eager"):
            raise ValueError(f"non_2d_backend must be 'luminav' or 'eager', got {backend!r}.")
        l1_rad = param_group.get("l1_sphere_radius", self.defaults.get("l1_sphere_radius"))
        if l1_rad is not None and (isinstance(l1_rad, bool) or not math.isfinite(float(l1_rad)) or float(l1_rad) <= 0.0):
            raise ValueError(f"l1_sphere_radius must be a finite positive float or None, got {l1_rad!r}.")
        super().add_param_group(param_group)

    def _ensure_aux_luminav(self) -> Tuple[Optional[LuminaV], set[int]]:
        aux_groups: List[Dict[str, Any]] = []
        sig: List[Tuple[int, ...]] = []
        delegated_ids: set[int] = set()
        for group in self.param_groups:
            backend = str(group.get("non_2d_backend", "luminav"))
            if backend not in ("luminav", "eager"):
                raise ValueError(f"non_2d_backend must be 'luminav' or 'eager', got {backend!r}.")
            if backend != "luminav":
                continue
            non_2d = [
                p for p in group["params"]
                if (not self._is_spectral_2d(p)) and self._can_delegate_to_luminav(p)
            ]
            if not non_2d:
                continue
            sig.append(tuple(id(p) for p in non_2d))
            delegated_ids.update(id(p) for p in non_2d)
            aux_groups.append(
                {
                    "params": non_2d,
                    "lr": float(group["lr"]),
                    "betas": (float(group["betas"][0]), float(group["betas"][1])),
                    "eps": float(group["eps"]),
                    "weight_decay": float(group["weight_decay"]),
                    "cautious": bool(group["cautious"]),
                    "stochastic_rounding": bool(group.get("stochastic_rounding", False)),
                }
            )
        if not aux_groups:
            self._aux_luminav = None
            self._aux_param_ids = ()
            return None, delegated_ids

        sig_tuple = tuple(sig)
        if self._aux_luminav is None or self._aux_param_ids != sig_tuple:
            old_state = dict(self._aux_luminav.state) if self._aux_luminav is not None else {}
            new_aux = LuminaV(
                aux_groups,
                buffer="t2",
                bound=True,
                execution="auto",
            )
            if old_state:
                for grp in aux_groups:
                    for p in grp["params"]:
                        if p in old_state:
                            new_aux.state[p] = old_state[p]
            self._aux_luminav = new_aux
            self._aux_param_ids = sig_tuple
        else:
            for aux_g, src_g in zip(self._aux_luminav.param_groups, aux_groups):
                aux_g["lr"] = src_g["lr"]
                aux_g["betas"] = src_g["betas"]
                aux_g["eps"] = src_g["eps"]
                aux_g["weight_decay"] = src_g["weight_decay"]
                aux_g["cautious"] = src_g["cautious"]
                aux_g["stochastic_rounding"] = src_g["stochastic_rounding"]
        return self._aux_luminav, delegated_ids

    def state_dict(self) -> Dict[str, Any]:
        sd = super().state_dict()
        if self._aux_luminav is not None:
            sd["_aux_luminav_state"] = self._aux_luminav.state_dict()
        return sd

    def load_state_dict(self, state_dict: Dict[str, Any]) -> None:
        aux_saved = state_dict.get("_aux_luminav_state")
        sd_clean = {k: v for k, v in state_dict.items() if k != "_aux_luminav_state"}
        # Snapshot raw FP32 m/s before super().load_state_dict casts float state tensors to p.dtype.
        raw_states = sd_clean.get("state", {})
        saved_fp32: Dict[Any, Dict[str, torch.Tensor]] = {}
        for k_id, st_dict in raw_states.items():
            if not isinstance(st_dict, dict):
                continue
            kept = {
                sk: sv.detach().clone()
                for sk, sv in st_dict.items()
                if sk in ("m", "s") and isinstance(sv, torch.Tensor)
            }
            if kept:
                saved_fp32[k_id] = kept

        super().load_state_dict(sd_clean)
        param_ids = [p_id for grp in sd_clean.get("param_groups", []) for p_id in grp.get("params", [])]
        params_flat = [p for grp in self.param_groups for p in grp.get("params", [])]
        for group in self.param_groups:
            group.setdefault("stochastic_rounding", self.defaults.get("stochastic_rounding", False))
            group.setdefault("non_2d_backend", self.defaults.get("non_2d_backend", "luminav"))
        for p_id, p in zip(param_ids, params_flat):
            st = self.state.get(p)
            if not isinstance(st, dict):
                continue
            raw_for_p = saved_fp32.get(p_id)
            if raw_for_p:
                for sk, sv in raw_for_p.items():
                    st[sk] = sv.to(device=p.device, dtype=torch.float32, copy=True)
            else:
                for sk in ("m", "s"):
                    buf = st.get(sk)
                    if isinstance(buf, torch.Tensor) and buf.dtype != torch.float32:
                        st[sk] = buf.to(device=p.device, dtype=torch.float32)

        self._aux_luminav = None
        self._aux_param_ids = ()
        if isinstance(aux_saved, dict):
            aux_opt, _ = self._ensure_aux_luminav()
            if aux_opt is not None:
                aux_opt.load_state_dict(aux_saved)

    @torch.no_grad()
    def step(self, closure: Optional[Callable[[], float]] = None) -> Optional[float]:  # type: ignore[override]
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        aux_opt, delegated_ids = self._ensure_aux_luminav()
        if aux_opt is not None:
            aux_opt.step()

        for g_idx, group in enumerate(self.param_groups):
            lr = float(group["lr"])
            beta1, beta2 = group["betas"]
            eps = float(group["eps"])
            wd = float(group["weight_decay"])
            tile_size = int(group["tile_size"])
            ns_steps = int(group["ns_steps"])
            use_cautious = bool(group["cautious"])
            use_sr = bool(group.get("stochastic_rounding", False))
            l1_rad = group["l1_sphere_radius"]

            for p_idx, p in enumerate(group["params"]):
                if p.grad is None:
                    continue
                if id(p) in delegated_ids:
                    if l1_rad is not None and p.ndim >= 2:
                        p.copy_(project_l1_sphere(p, radius=float(l1_rad)))
                    continue
                if p.grad.is_sparse:
                    raise RuntimeError("LuminaVHybridSpectralExperimental does not support sparse gradients.")
                is_2d = self._is_spectral_2d(p)
                g = torch.nan_to_num(p.grad.detach().to(torch.float32), nan=0.0, posinf=0.0, neginf=0.0)
                w = p.detach().to(torch.float32)
                st = self.state[p]
                step_num = int(st.get("step", 0)) + 1
                st["step"] = step_num

                if step_num == 1:
                    m = torch.zeros_like(g)
                    s = torch.zeros_like(g)
                else:
                    m = st["m"]
                    s = st["s"]

                m = beta1 * m + (1.0 - beta1) * g
                d = g - m
                s = beta2 * s + (1.0 - beta2) * d.abs()
                st["m"], st["s"] = m, s

                bc1 = max(1.0 - (beta1 ** step_num), 1e-15)
                bc2 = max(1.0 - (beta2 ** step_num), 1e-15)
                m_hat = m / bc1
                s_hat = s / bc2
                raw_u = m_hat / (s_hat + eps)
                bounded_u = torch.where(torch.isinf(raw_u), raw_u.sign(), raw_u / (1.0 + raw_u.abs()))

                if is_2d:
                    # Orthogonalize momentum directly so rotated ill-conditioned eigenspaces
                    # are not distorted by axis-aligned scaling, then match bounded L1 step magnitude.
                    u_ns = tiled_newton_schulz(m_hat, tile_size=tile_size, steps=ns_steps)
                    ns_mean = u_ns.abs().mean().clamp(min=eps)
                    target_mean = bounded_u.abs().mean()
                    u = u_ns * (target_mean / ns_mean)
                else:
                    u = bounded_u

                if use_cautious:
                    mask = (((u > 0.0) & (g > 0.0)) | ((u < 0.0) & (g < 0.0))).to(torch.float32)
                    phi = mask.mean().clamp(min=1e-3)
                    u = u * (mask / phi)

                if wd != 0.0:
                    w = w - lr * wd * w
                w_next = w - lr * u
                if l1_rad is not None and w_next.ndim >= 2:
                    w_next = project_l1_sphere(w_next, radius=float(l1_rad))
                seed_p, weyl_p = _derive_param_weyl_sr(g_idx, p_idx, step_num)
                _store_updated_param(p, w_next, use_sr=use_sr, seed=seed_p, step_offset=weyl_p)

        return loss


__all__ = [
    "L1SphereConstraint",
    "LuminaVHybridSpectralExperimental",
    "Non2DBackend",
    "project_l1_sphere",
    "tiled_newton_schulz",
]
