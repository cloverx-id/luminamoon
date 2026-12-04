from __future__ import annotations

from typing import Any, Callable, Iterable, Optional, Tuple

import torch
from torch.optim import Optimizer

from .._warnings import warn_experimental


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
    """Experimental hybrid optimizer pairing T2-L1 with tiled HiMuon Newton-Schulz on 2D matrices."""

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
        warn: bool = True,
    ) -> None:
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
        )
        super().__init__(params, defaults)

    def load_state_dict(self, state_dict: dict[str, Any]) -> None:
        super().load_state_dict(state_dict)
        for group in self.param_groups:
            for p in group["params"]:
                st = self.state.get(p)
                if not st:
                    continue
                for k in ("m", "s"):
                    buf = st.get(k)
                    if isinstance(buf, torch.Tensor) and buf.dtype != torch.float32:
                        st[k] = buf.to(device=p.device, dtype=torch.float32)

    @torch.no_grad()
    def step(self, closure: Optional[Callable[[], float]] = None) -> Optional[float]:  # type: ignore[override]
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        for group in self.param_groups:
            lr = float(group["lr"])
            beta1, beta2 = group["betas"]
            eps = float(group["eps"])
            wd = float(group["weight_decay"])
            tile_size = int(group["tile_size"])
            ns_steps = int(group["ns_steps"])
            use_cautious = bool(group["cautious"])
            l1_rad = group["l1_sphere_radius"]

            for p in group["params"]:
                if p.grad is None:
                    continue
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

                if raw_u.ndim == 2 and min(raw_u.shape) >= 2:
                    # Orthogonalize momentum directly so rotated ill-conditioned eigenspaces
                    # are not distorted by axis-aligned scaling, then match bounded L1 step magnitude.
                    u_ns = tiled_newton_schulz(m_hat, tile_size=tile_size, steps=ns_steps)
                    ns_mean = u_ns.abs().mean().clamp(min=eps)
                    target_mean = bounded_u.abs().mean()
                    u = u_ns * (target_mean / ns_mean)
                else:
                    u = bounded_u

                if use_cautious:
                    mask = (u * g > 0.0).to(torch.float32)
                    phi = mask.mean().clamp(min=1e-3)
                    u = u * (mask / phi)

                if wd != 0.0:
                    w = w - lr * wd * w
                w_next = w - lr * u
                if l1_rad is not None and w_next.ndim >= 2:
                    w_next = project_l1_sphere(w_next, radius=float(l1_rad))
                p.copy_(w_next.to(p.dtype))

        return loss


__all__ = [
    "L1SphereConstraint",
    "LuminaVHybridSpectralExperimental",
    "project_l1_sphere",
    "tiled_newton_schulz",
]
