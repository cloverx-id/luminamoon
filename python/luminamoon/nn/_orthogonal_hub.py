"""SO(H) orthogonal prefix hub parameterized via a float32 Cayley transform."""

from __future__ import annotations

import threading
from typing import Any, Optional, Tuple

from ._compat import BaseModule, _HAS_TORCH, _is_torch_compiling, nn, torch
from .norm import RaNorm


class OrthogonalHub(BaseModule):
    """SO(H) orthogonal prefix hub parameterized via a float32 Cayley transform.

    Computes `Q = (I + S)^{-1}(I - S)` from a skew-symmetric matrix `S` in float32
    so BF16/FP16 models work with `torch.linalg.solve` without low-precision solve error,
    with eval-mode caching keyed on parameter version, device, and dtype. When
    `use_context_gate=True` in a causal LM, pass only past or prefix tokens as `context`.
    """

    def __init__(
        self,
        hub_size: int = 128,
        dim: int = 512,
        use_context_gate: bool = False,
        eps: float = 1e-6,
    ) -> None:
        super().__init__()
        if not _HAS_TORCH:
            raise ImportError("OrthogonalHub requires PyTorch.")
        if hub_size <= 0 or dim <= 0:
            raise ValueError(f"hub_size and dim must be > 0, got hub_size={hub_size}, dim={dim}.")

        self.hub_size = int(hub_size)
        self.dim = int(dim)
        self.use_context_gate = bool(use_context_gate)

        self.weight_skew = nn.Parameter(torch.randn(self.hub_size, self.hub_size) * 0.01)
        self.hub_basis = nn.Parameter(torch.randn(self.hub_size, self.dim) * 0.02)
        self.context_gate: Optional[Any] = nn.Linear(self.dim, self.dim, bias=False) if self.use_context_gate else None
        self.norm = RaNorm(self.dim, eps=eps, elementwise_affine=True, bias=False)

        self._cache_lock = threading.Lock()
        self._cached_q_entry: Optional[Tuple[Any, int, int]] = None
        self._cached_basis_entry: Optional[Tuple[Any, Tuple[Any, ...]]] = None

    def __getstate__(self) -> dict[str, Any]:
        st = self.__dict__.copy()
        for k in ("_cache_lock", "_cached_q_entry", "_cached_basis_entry"):
            st.pop(k, None)
        return st

    def __setstate__(self, state: dict[str, Any]) -> None:
        self.__dict__.update(state)
        self._cache_lock = threading.Lock()
        self._cached_q_entry = None
        self._cached_basis_entry = None

    def _invalidate_cache(self) -> None:
        with self._cache_lock:
            self._cached_q_entry = None
            self._cached_basis_entry = None

    def _load_from_state_dict(self, *args: Any, **kwargs: Any) -> None:
        self._invalidate_cache()
        super()._load_from_state_dict(*args, **kwargs)

    def train(self, mode: bool = True) -> "OrthogonalHub":
        with self._cache_lock:
            if mode:
                self._cached_q_entry = None
                self._cached_basis_entry = None
            return super().train(mode)

    def get_orthogonal_matrix(self) -> Any:
        compiling = _is_torch_compiling()
        can_cache = (
            not compiling
            and not self.training
            and not (torch.is_grad_enabled() and self.weight_skew.requires_grad)
        )
        cur_ptr = 0
        if can_cache:
            cur_ptr = int(self.weight_skew.data_ptr())
            with self._cache_lock:
                entry = self._cached_q_entry if not self.training else None
            if entry is not None:
                cached_q, cached_ver, cached_ptr = entry
                if (
                    cached_ver == self.weight_skew._version
                    and cached_ptr == cur_ptr
                    and cached_q.device == self.weight_skew.device
                    and cached_q.dtype == self.hub_basis.dtype
                ):
                    return cached_q

        # torch.linalg.solve requires float32/float64 on CPU and CUDA.
        w_f32 = self.weight_skew.to(torch.float32)
        skew = 0.5 * (w_f32 - w_f32.T)
        eye = torch.eye(self.hub_size, device=skew.device, dtype=torch.float32)
        q_mat = torch.linalg.solve(eye + skew, eye - skew).to(dtype=self.hub_basis.dtype)

        if can_cache:
            # Clone as a normal tensor so cached entries created under inference_mode remain autograd-safe.
            q_cached = q_mat.detach()
            if q_cached.is_inference():
                with torch.inference_mode(False):
                    q_cached = q_cached.clone()
            with self._cache_lock:
                if not self.training:
                    self._cached_q_entry = (q_cached, int(self.weight_skew._version), cur_ptr)
        return q_mat

    def forward(self, batch_size: int, context: Optional[Any] = None) -> Any:
        if batch_size <= 0:
            raise ValueError(f"batch_size must be > 0, got {batch_size}.")
        if context is None:
            norm_w = self.norm.weight
            can_cache = (
                not _is_torch_compiling()
                and not self.training
                and not (
                    torch.is_grad_enabled()
                    and (
                        self.weight_skew.requires_grad
                        or self.hub_basis.requires_grad
                        or (norm_w is not None and norm_w.requires_grad)
                    )
                )
            )
            cache_key: Optional[Tuple[Any, ...]] = None
            if can_cache:
                cache_key = (
                    int(self.weight_skew._version),
                    int(self.weight_skew.data_ptr()),
                    int(self.hub_basis._version),
                    int(self.hub_basis.data_ptr()),
                    int(norm_w._version) if norm_w is not None else -1,
                    int(norm_w.data_ptr()) if norm_w is not None else 0,
                    str(self.hub_basis.device),
                    self.hub_basis.dtype,
                )
                with self._cache_lock:
                    entry = self._cached_basis_entry if not self.training else None
                if entry is not None and entry[1] == cache_key:
                    return entry[0].expand(batch_size, -1, -1)
            q_mat = self.get_orthogonal_matrix()
            # Normalize the shared (hub_size, dim) basis before expanding across the batch.
            normed = self.norm(torch.matmul(q_mat, self.hub_basis)).unsqueeze(0)
            if can_cache and cache_key is not None:
                cached = normed.detach()
                if cached.is_inference():
                    with torch.inference_mode(False):
                        cached = cached.clone()
                with self._cache_lock:
                    if not self.training:
                        self._cached_basis_entry = (cached, cache_key)
            return normed.expand(batch_size, -1, -1)

        if self.context_gate is None:
            raise ValueError("context was passed to OrthogonalHub with use_context_gate=False.")
        q_mat = self.get_orthogonal_matrix()
        basis = torch.matmul(q_mat, self.hub_basis).unsqueeze(0).expand(batch_size, -1, -1)
        if context.shape[1] == 0:
            return self.norm(basis)
        ctx_summary = self.context_gate(context.mean(dim=1, keepdim=True))
        return self.norm(basis + 0.5 * ctx_summary)

    def extra_repr(self) -> str:
        return f"hub_size={self.hub_size}, dim={self.dim}, use_context_gate={self.use_context_gate}"


__all__ = ["OrthogonalHub"]
