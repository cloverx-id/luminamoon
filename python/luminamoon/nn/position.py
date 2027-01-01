"""Positional encoding and distance-bias modules for luminamoon.nn."""

from __future__ import annotations

from collections import OrderedDict
import threading
from typing import Any, Literal, Optional

from ._compat import BaseModule, _HAS_TORCH, _HAS_TRITON, _is_onnx_export, _is_torch_compiling, nn, torch
from ._custom_ops import _HAS_CUSTOM_OP, compiled_qrope, compiled_qrope_qk
from ._position_ops import _DEFAULT_QROPE_CACHE_CAP, _can_triton_qrope, _compute_qrope_trig_direct, _qrope_eager
from ._simd_ops import _cpu_qrope
from .kernels._decay_bias_kernels import triton_decay_and_hub_bias
from .kernels.position import triton_qrope_backward, triton_qrope_forward, triton_qrope_qk_backward, triton_qrope_qk_forward


if _HAS_TORCH:

    class _QRoPEFunction(torch.autograd.Function):
        @staticmethod
        def forward(ctx: Any, x: Any, cos_l: Any, sin_l: Any, cos_r: Any, sin_r: Any) -> Any:
            ctx.save_for_backward(cos_l, sin_l, cos_r, sin_r)
            if _can_triton_qrope(x, cos_l, sin_l, cos_r, sin_r, triton_qrope_forward):
                return triton_qrope_forward(x, cos_l, sin_l, cos_r, sin_r)
            cpu_out = _cpu_qrope(x, cos_l, sin_l, cos_r, sin_r, 1.0)
            return cpu_out if cpu_out is not None else _qrope_eager(x, cos_l, sin_l, cos_r, sin_r, sign=1.0)

        @staticmethod
        def backward(ctx: Any, grad_out: Any) -> tuple[Any, None, None, None, None]:  # type: ignore[override]
            cos_l, sin_l, cos_r, sin_r = ctx.saved_tensors
            if _can_triton_qrope(grad_out, cos_l, sin_l, cos_r, sin_r, triton_qrope_backward):
                grad_x = triton_qrope_backward(grad_out, cos_l, sin_l, cos_r, sin_r)
            else:
                grad_x = _cpu_qrope(grad_out, cos_l, sin_l, cos_r, sin_r, -1.0)
                if grad_x is None:
                    grad_x = _qrope_eager(grad_out, cos_l, sin_l, cos_r, sin_r, sign=-1.0)
            return grad_x, None, None, None, None

    class _QRoPEQKFunction(torch.autograd.Function):
        @staticmethod
        def forward(ctx: Any, q: Any, k: Any, cl: Any, sl: Any, cr: Any, sr: Any) -> tuple[Any, Any]:
            ctx.save_for_backward(cl, sl, cr, sr)
            return triton_qrope_qk_forward(q, k, cl, sl, cr, sr)

        @staticmethod
        def backward(ctx: Any, gq: Any, gk: Any) -> tuple[Any, Any, None, None, None, None]:  # type: ignore[override]
            cl, sl, cr, sr = ctx.saved_tensors
            need_q, need_k = bool(ctx.needs_input_grad[0] and gq is not None), bool(ctx.needs_input_grad[1] and gk is not None)
            if need_q and need_k:
                dq, dk = triton_qrope_qk_backward(gq, gk, cl, sl, cr, sr)
                return dq, dk, None, None, None, None
            dq = triton_qrope_backward(gq, cl, sl, cr, sr) if need_q else None
            dk = triton_qrope_backward(gk, cl, sl, cr, sr) if need_k else None
            return dq, dk, None, None, None, None

else:
    _QRoPEFunction = None  # type: ignore[assignment]
    _QRoPEQKFunction = None  # type: ignore[assignment]


def qrope(x: Any, cos_l: Any, sin_l: Any, cos_r: Any, sin_r: Any) -> Any:
    """Apply Spin(4) left-right double-quaternion rotary embedding to a 4D tensor `(B, H, S, D)`."""
    if not _HAS_TORCH or not isinstance(x, torch.Tensor):
        raise TypeError("qrope requires a torch.Tensor input.")
    if x.ndim != 4 or x.shape[-1] <= 0 or x.shape[-1] % 4 != 0:
        raise ValueError(f"qrope expects 4D tensor with head_dim divisible by 4, got shape {tuple(x.shape)}.")
    batch, expected = x.shape[0], (x.shape[2], x.shape[3] // 4)
    shared_n, batched_n = expected[0] * expected[1], batch * expected[0] * expected[1]
    trig_batched: list[bool] = []
    for name, trig in (("cos_l", cos_l), ("sin_l", sin_l), ("cos_r", cos_r), ("sin_r", sin_r)):
        if not isinstance(trig, torch.Tensor):
            raise TypeError(f"qrope requires {name} to be a torch.Tensor.")
        is_shared = trig.shape[-2:] == expected and trig.numel() == shared_n
        is_batched = trig.shape[-2:] == expected and trig.ndim in (3, 4) and trig.shape[0] == batch and trig.numel() == batched_n
        if not (is_shared or is_batched):
            raise ValueError(f"qrope expects {name} with shape {expected} or ({batch}, {expected[0]}, {expected[1]}), got {tuple(trig.shape)}.")
        trig_batched.append(not is_shared)
    if len(set(trig_batched)) != 1:
        raise ValueError("qrope requires cos_l, sin_l, cos_r, and sin_r to all be shared (S, Q) or per-batch (B, S, Q).")
    if _is_onnx_export(): return _qrope_eager(x, cos_l, sin_l, cos_r, sin_r, sign=1.0)
    if _is_torch_compiling():
        if _HAS_CUSTOM_OP and _HAS_TRITON and x.is_cuda and x.dtype in (torch.float16, torch.bfloat16, torch.float32) and cos_l.device == x.device:
            return compiled_qrope(x, cos_l, sin_l, cos_r, sin_r)
        return _qrope_eager(x, cos_l, sin_l, cos_r, sin_r, sign=1.0)
    if _QRoPEFunction is not None:
        return _QRoPEFunction.apply(x, cos_l, sin_l, cos_r, sin_r)
    return _qrope_eager(x, cos_l, sin_l, cos_r, sin_r, sign=1.0)


class QRoPE(BaseModule):
    """Spin(4) left-right double-quaternion rotary positional embedding.

    Applies two commuting unit-quaternion rotations (`q_L * x * q_R`) to every
    4-element block of each head vector, preserving L2 norm and relative-position
    inner products across sequence offsets.
    """

    def __init__(
        self, head_dim: int = 32, max_seq_len: int = 4096,
        base: float = 10000.0, freq_ratio: float = 0.6180339887498949,
    ) -> None:
        super().__init__()
        if not _HAS_TORCH:
            raise ImportError("QRoPE requires PyTorch.")
        if head_dim <= 0 or head_dim % 4 != 0:
            raise ValueError(f"QRoPE requires head_dim divisible by 4, got {head_dim}.")
        if max_seq_len <= 0:
            raise ValueError(f"max_seq_len must be > 0, got {max_seq_len}.")
        if base <= 1.0:
            raise ValueError(f"base must be > 1.0, got {base}.")

        self.head_dim, self.num_quaternions = int(head_dim), int(head_dim) // 4
        self.base, self.freq_ratio = float(base), float(freq_ratio)
        self._cache_cap = max(_DEFAULT_QROPE_CACHE_CAP, int(max_seq_len))
        theta_l = 1.0 / (self.base ** (torch.arange(0, self.num_quaternions, dtype=torch.float32) / self.num_quaternions))
        self.register_buffer("theta_l", theta_l, persistent=False)
        self.register_buffer("theta_r", theta_l * self.freq_ratio, persistent=False)
        self._cached_len = 0
        self._cache_lock = threading.Lock()
        for name in ("cos_l", "sin_l", "cos_r", "sin_r"):
            self.register_buffer(name, torch.empty(0), persistent=False)
        self._build_cache(max_seq_len, device=theta_l.device)

    def __getstate__(self) -> dict[str, Any]:
        st = self.__dict__.copy(); st.pop("_cache_lock", None); return st

    def __setstate__(self, state: dict[str, Any]) -> None:
        self.__dict__.update(state); self._cache_lock = threading.Lock()

    def _build_cache_unlocked(self, seq_len: int, device: Any) -> None:
        req = int(seq_len)
        if req <= self._cached_len and self.cos_l.device == device:
            return
        target_len = max(req, max(1, self._cached_len * 2)) if req > self._cached_len else max(1, self._cached_len)
        target_len = min(target_len, self._cache_cap) if req <= self._cache_cap else req
        idx = torch.arange(target_len, device=device, dtype=torch.long)
        self.cos_l, self.sin_l, self.cos_r, self.sin_r = _compute_qrope_trig_direct(
            idx, self.num_quaternions, self.base, self.freq_ratio, torch.float32
        )
        self._cached_len = target_len

    def _build_cache(self, seq_len: int, device: Any) -> None:
        with self._cache_lock:
            self._build_cache_unlocked(seq_len, device)

    def _lookup_trig_unlocked(self, seq_len: int, device: Any, offset: Any, max_p: int) -> tuple[Any, Any, Any, Any]:
        if isinstance(offset, torch.Tensor):
            needed = max(self._cached_len, seq_len, max_p + 1)
            if needed > self._cached_len or self.cos_l.device != device:
                self._build_cache_unlocked(needed, device=device)
            flat = offset.reshape(-1)
            out_shape = (*offset.shape, self.num_quaternions)
            return tuple(tbl.index_select(0, flat).reshape(out_shape) for tbl in (self.cos_l, self.sin_l, self.cos_r, self.sin_r))  # type: ignore[return-value]
        needed = offset + seq_len
        if needed > self._cached_len or self.cos_l.device != device:
            self._build_cache_unlocked(needed, device=device)
        return self.cos_l[offset:needed], self.sin_l[offset:needed], self.cos_r[offset:needed], self.sin_r[offset:needed]

    def _lookup_trig(
        self, seq_len: int, device: Any, offset: Any, batch_size: int = 1, x_dtype: Any = None,
    ) -> tuple[Any, Any, Any, Any]:
        compiling = _is_torch_compiling()
        is_meta = getattr(device, "type", None) == "meta"
        need_f64 = x_dtype == torch.float64
        max_p, norm_offset = -1, offset
        if isinstance(offset, torch.Tensor):
            if offset.is_floating_point() or offset.is_complex() or offset.dtype == torch.bool:
                raise ValueError(f"Tensor offset must have an integer dtype, got {offset.dtype}.")
            if offset.ndim == 2:
                if offset.shape == (1, seq_len):
                    pos = offset.squeeze(0).to(device=device, dtype=torch.long)
                elif offset.shape == (batch_size, seq_len):
                    pos = offset.to(device=device, dtype=torch.long)
                else:
                    raise ValueError(f"2D tensor offset must have shape ({batch_size}, {seq_len}) or (1, {seq_len}), got {tuple(offset.shape)}.")
            elif offset.ndim == 1 and offset.shape[0] == seq_len:
                pos = offset.to(device=device, dtype=torch.long)
            else:
                raise ValueError(f"Tensor offset must have shape ({seq_len},) or ({batch_size}, {seq_len}), got {tuple(offset.shape)}.")
            if not compiling and not is_meta and pos.numel() > 0:
                min_p, max_p = int(pos.min().item()), int(pos.max().item())
                if min_p < 0:
                    raise ValueError(f"Tensor offset values must be >= 0, got min={min_p}.")
            norm_offset = pos
        elif isinstance(offset, bool) or not isinstance(offset, int) or offset < 0:
            raise ValueError(f"offset must be a non-negative int or integer Tensor, got {offset!r}.")

        out_dtype = torch.float64 if need_f64 else torch.float32
        if isinstance(norm_offset, torch.Tensor):
            over_cap = (not compiling and not is_meta) and (max_p + 1 > self._cache_cap)
            if compiling or is_meta or need_f64 or over_cap:
                return _compute_qrope_trig_direct(
                    norm_offset, self.num_quaternions, self.base, self.freq_ratio, out_dtype
                )
        else:
            needed = norm_offset + seq_len
            if compiling or is_meta or need_f64 or needed > self._cache_cap:
                pos_t = torch.arange(norm_offset, needed, device=device, dtype=torch.long)
                return _compute_qrope_trig_direct(
                    pos_t, self.num_quaternions, self.base, self.freq_ratio, out_dtype
                )
        with self._cache_lock:
            return self._lookup_trig_unlocked(seq_len, device, norm_offset, max_p)

    def forward(self, x: Any, offset: Any = 0) -> Any:
        if x.ndim != 4 or x.shape[-1] != self.head_dim:
            raise ValueError(f"QRoPE expected (B, H, S, {self.head_dim}), got {tuple(x.shape)}.")
        cl, sl, cr, sr = self._lookup_trig(x.shape[2], x.device, offset, batch_size=x.shape[0], x_dtype=x.dtype)
        return qrope(x, cl, sl, cr, sr)

    def apply_qk(self, q: Any, k: Any, offset: Any = 0) -> tuple[Any, Any]:
        """Apply QRoPE to a `(q, k)` pair with a shared or per-batch `(B, S)` offset."""
        if q.ndim != 4 or q.shape[-1] != self.head_dim or k.ndim != 4 or k.shape[-1] != self.head_dim:
            raise ValueError(f"QRoPE expected (B, H, S, {self.head_dim}), got {tuple(q.shape)} and {tuple(k.shape)}.")
        if q.shape[2] != k.shape[2] or q.device != k.device:
            raise ValueError("apply_qk requires q and k to share seq_len and device.")
        if isinstance(offset, torch.Tensor) and offset.ndim == 2 and offset.shape[0] > 1 and q.shape[0] != k.shape[0]:
            raise ValueError("apply_qk requires q and k to share batch size for 2D per-batch offset.")
        trig_dtype = torch.float64 if (q.dtype == torch.float64 or k.dtype == torch.float64) else q.dtype
        cl, sl, cr, sr = self._lookup_trig(q.shape[2], q.device, offset, batch_size=q.shape[0], x_dtype=trig_dtype)
        if (
            _HAS_TRITON and not _is_onnx_export() and q.is_cuda and k.is_cuda and q.shape[0] == k.shape[0] and q.dtype == k.dtype
            and q.dtype in (torch.float16, torch.bfloat16, torch.float32) and cl.device == q.device
        ):
            if _is_torch_compiling() and _HAS_CUSTOM_OP:
                return compiled_qrope_qk(q, k, cl, sl, cr, sr)
            if _QRoPEQKFunction is not None and not _is_torch_compiling():
                if torch.is_grad_enabled() and (q.requires_grad or k.requires_grad):
                    return _QRoPEQKFunction.apply(q, k, cl, sl, cr, sr)
                return triton_qrope_qk_forward(q, k, cl, sl, cr, sr)
        return qrope(q, cl, sl, cr, sr), qrope(k, cl, sl, cr, sr)

    def extra_repr(self) -> str:
        return f"head_dim={self.head_dim}, base={self.base}, freq_ratio={self.freq_ratio:.6f}"


class DistanceDecayBias(BaseModule):
    """Per-head distance-decay attention bias with optional hub-token damping.

    Supports `"linear"` (`-s * d`, ALiBi-style) and `"rational"` (`-log(1 + s * d)`)
    decay modes, optional learnable slopes, and separate damping for prefix hub tokens.
    """

    def __init__(
        self,
        num_heads: int = 8,
        hub_size: int = 0,
        num_hub_heads: Optional[int] = None,
        min_slope: float = 0.01,
        max_slope: float = 0.45,
        mode: Literal["linear", "rational"] = "linear",
        learnable: bool = False,
        min_hub_penalty: float = 0.75,
        max_hub_penalty: float = 2.5,
    ) -> None:
        super().__init__()
        if not _HAS_TORCH:
            raise ImportError("DistanceDecayBias requires PyTorch.")
        if num_heads <= 0:
            raise ValueError(f"num_heads must be > 0, got {num_heads}.")
        if hub_size < 0:
            raise ValueError(f"hub_size must be >= 0, got {hub_size}.")
        mode_l = str(mode).lower()
        if mode_l not in ("linear", "rational"):
            raise ValueError(f"mode must be 'linear' or 'rational', got {mode!r}.")
        self.num_heads, self.hub_size, self.mode, self.learnable = int(num_heads), int(hub_size), mode_l, bool(learnable)
        if self.hub_size == 0:
            self.num_hub_heads, self.num_text_heads = 0, self.num_heads
        elif self.num_heads == 1:
            self.num_hub_heads, self.num_text_heads = 1, 0
        elif num_hub_heads is not None and num_hub_heads > 0:
            self.num_hub_heads = max(1, min(int(num_hub_heads), self.num_heads - 1))
            self.num_text_heads = self.num_heads - self.num_hub_heads
        else:
            self.num_hub_heads = max(1, self.num_heads // 8)
            self.num_text_heads = self.num_heads - self.num_hub_heads
        slope_parts: list[Any] = []
        if self.num_hub_heads > 0:
            slope_parts.append(torch.full((1, self.num_hub_heads, 1, 1), 0.015, dtype=torch.float32))
        if self.num_text_heads > 1:
            slope_parts.append(torch.linspace(float(min_slope), float(max_slope), self.num_text_heads, dtype=torch.float32).view(1, self.num_text_heads, 1, 1))
        elif self.num_text_heads == 1:
            slope_parts.append(torch.full((1, 1, 1, 1), 0.5 * (float(min_slope) + float(max_slope)), dtype=torch.float32))
        init_slopes = torch.cat(slope_parts, dim=1)
        if self.learnable:
            self.raw_slopes = nn.Parameter(torch.log(torch.expm1(init_slopes).clamp(min=1e-6)))
        else:
            self.register_buffer("raw_slopes", init_slopes, persistent=False)
        # Direct log-domain hub penalty keeps text heads differentiated even when min_slope is small.
        pen_parts: list[Any] = []
        if self.num_hub_heads > 0:
            pen_parts.append(torch.zeros(1, self.num_hub_heads, 1, 1, dtype=torch.float32))
        if self.num_text_heads > 1:
            pen_parts.append(torch.linspace(float(min_hub_penalty), float(max_hub_penalty), self.num_text_heads, dtype=torch.float32).view(1, self.num_text_heads, 1, 1))
        elif self.num_text_heads == 1:
            pen_parts.append(torch.full((1, 1, 1, 1), 0.5 * (float(min_hub_penalty) + float(max_hub_penalty)), dtype=torch.float32))
        hub_penalty = torch.cat(pen_parts, dim=1) if pen_parts else torch.zeros(1, self.num_heads, 1, 1, dtype=torch.float32)
        self.register_buffer("hub_penalty", hub_penalty, persistent=False)
        self._cache_lock = threading.Lock()
        self._bias_cache: OrderedDict[tuple[Any, ...], Any] = OrderedDict()
        self._dist_cache: OrderedDict[tuple[Any, ...], Any] = OrderedDict()

    def __getstate__(self) -> dict[str, Any]:
        st = self.__dict__.copy()
        for k in ("_cache_lock", "_bias_cache", "_dist_cache"): st.pop(k, None)
        return st

    def __setstate__(self, state: dict[str, Any]) -> None:
        self.__dict__.update(state)
        self._cache_lock = threading.Lock()
        self._bias_cache, self._dist_cache = OrderedDict(), OrderedDict()

    @staticmethod
    def _lru_put(cache: OrderedDict[tuple[Any, ...], Any], key: tuple[Any, ...], val: Any, max_bytes: int = 32 * 1024 * 1024) -> None:
        v_bytes = int(val.numel() * val.element_size())
        if v_bytes > max_bytes:
            return
        cache[key] = val
        cache.move_to_end(key)
        total = sum(int(t.numel() * t.element_size()) for t in cache.values())
        while len(cache) > 16 or (total > max_bytes and len(cache) > 1):
            _, old = cache.popitem(last=False)
            total -= int(old.numel() * old.element_size())

    @property
    def slopes(self) -> Any:
        if self.learnable:
            return torch.nn.functional.softplus(self.raw_slopes) + 1e-4
        return self.raw_slopes

    def forward(
        self, seq_len: int, num_all: int, device: Any, dtype: Any,
        is_dense_with_hub: bool = True, has_past_kv: bool = False,
    ) -> Any:
        text_k_len = num_all - self.hub_size
        if text_k_len < 0:
            raise ValueError(f"num_all ({num_all}) must be >= hub_size ({self.hub_size}).")
        compiling = _is_torch_compiling()
        use_cache = not self.learnable and not compiling and seq_len > 1
        cache_key: Optional[tuple[Any, ...]] = None
        if use_cache:
            cache_key = (int(seq_len), int(num_all), str(device), dtype, bool(is_dense_with_hub), bool(has_past_kv), int(self.raw_slopes._version), int(self.hub_penalty._version))
            with self._cache_lock:
                cached = self._bias_cache.get(cache_key)
                if cached is not None:
                    self._bias_cache.move_to_end(cache_key)
                    return cached
        cache_dist = not compiling and seq_len > 1
        dist_key = (int(seq_len), int(num_all), str(device), bool(is_dense_with_hub), bool(has_past_kv))
        raw_dist = None
        if cache_dist:
            with self._cache_lock:
                raw_dist = self._dist_cache.get(dist_key)
                if raw_dist is not None:
                    self._dist_cache.move_to_end(dist_key)
        if raw_dist is None:
            hub_pos = torch.arange(-self.hub_size, 0, device=device, dtype=torch.float32)
            pos_k = torch.cat((hub_pos, torch.arange(0, text_k_len, device=device, dtype=torch.float32)), dim=0).unsqueeze(0)
            if is_dense_with_hub and not has_past_kv:
                text_q_len = seq_len - self.hub_size
                if text_q_len < 0:
                    raise ValueError(f"seq_len ({seq_len}) must be >= hub_size ({self.hub_size}) when is_dense_with_hub=True.")
                pos_q = torch.cat((hub_pos, torch.arange(0, text_q_len, device=device, dtype=torch.float32)), dim=0).unsqueeze(1)
            else:
                pos_q = torch.arange(text_k_len - seq_len, text_k_len, device=device, dtype=torch.float32).unsqueeze(1)
            raw_dist = (pos_q - pos_k).clamp(min=0.0).view(1, 1, seq_len, num_all)
            if cache_dist:
                if raw_dist.is_inference():
                    with torch.inference_mode(False):
                        raw_dist = raw_dist.clone()
                with self._cache_lock:
                    self._lru_put(self._dist_cache, dist_key, raw_dist)
        out = self._apply_decay_and_hub(raw_dist, seq_len, device, dtype)
        if use_cache and cache_key is not None:
            if out.is_inference():
                with torch.inference_mode(False):
                    out = out.clone()
            with self._cache_lock:
                self._lru_put(self._bias_cache, cache_key, out)
        return out

    def _apply_decay_and_hub(self, raw_dist: Any, seq_len: int, device: Any, dtype: Any) -> Any:
        active_slopes = self.slopes.to(device=device, dtype=torch.float32)
        if _HAS_TRITON and raw_dist.is_cuda and not _is_torch_compiling():
            fused = triton_decay_and_hub_bias(raw_dist, active_slopes, self.hub_penalty, self.hub_size, self.mode == "rational", dtype)
            if fused is not None:
                return fused
        log_bias = (
            -torch.log((1.0 + active_slopes * raw_dist).clamp(min=1e-8))
            if self.mode == "rational"
            else -active_slopes * raw_dist
        )
        if self.hub_size > 0:
            hub_pen: Any = self.hub_penalty
            hub_bias = -hub_pen.to(device=device, dtype=torch.float32).expand(1, self.num_heads, seq_len, self.hub_size)
            log_bias = torch.cat((hub_bias, log_bias[:, :, :, self.hub_size :]), dim=-1)
        return log_bias.clamp(min=-10.0, max=0.0).to(dtype=dtype)

    def bias_for_positions(self, q_positions: Any, total_len: int, device: Any, dtype: Any) -> Any:
        """Compute distance-decay and hub bias for static-cache query positions."""
        if total_len < self.hub_size:
            raise ValueError(f"total_len ({total_len}) must be >= hub_size ({self.hub_size}).")
        pos_q = q_positions.reshape(-1).to(device=device, dtype=torch.float32).unsqueeze(1) - float(self.hub_size)
        pos_k = torch.arange(0, total_len, device=device, dtype=torch.float32).unsqueeze(0) - float(self.hub_size)
        raw_dist = (pos_q - pos_k).clamp(min=0.0).view(1, 1, pos_q.shape[0], total_len)
        return self._apply_decay_and_hub(raw_dist, pos_q.shape[0], device, dtype)

    def extra_repr(self) -> str:
        return f"num_heads={self.num_heads}, hub_size={self.hub_size}, mode={self.mode!r}, learnable={self.learnable}"


class Sinusoidal3DEmbedding(BaseModule):
    """Sinusoidal positional embedding for 3D discrete or continuous coordinates `(z, y, x)`."""

    def __init__(self, dim: int, theta: float = 10000.0) -> None:
        super().__init__()
        if not _HAS_TORCH:
            raise ImportError("Sinusoidal3DEmbedding requires PyTorch.")
        if dim < 6 or dim % 2 != 0:
            raise ValueError(f"Sinusoidal3DEmbedding requires an even dim >= 6, got {dim}.")
        if theta <= 1.0:
            raise ValueError(f"theta must be > 1.0, got {theta}.")

        self.dim, self.theta = int(dim), float(theta)
        self.dim_z = max(2, 2 * (self.dim // 8))
        self.dim_y = max(2, 2 * ((self.dim - self.dim_z) // 4))
        self.dim_x = self.dim - self.dim_z - self.dim_y
        if self.dim_x < 2:
            self.dim_y = max(2, self.dim_y - 2)
            self.dim_x = self.dim - self.dim_z - self.dim_y

        self.register_buffer("inv_freq_z", 1.0 / (self.theta ** (torch.arange(0, self.dim_z, 2, dtype=torch.float32) / self.dim_z)), persistent=False)
        self.register_buffer("inv_freq_y", 1.0 / (self.theta ** (torch.arange(0, self.dim_y, 2, dtype=torch.float32) / self.dim_y)), persistent=False)
        self.register_buffer("inv_freq_x", 1.0 / (self.theta ** (torch.arange(0, self.dim_x, 2, dtype=torch.float32) / self.dim_x)), persistent=False)

    def forward(self, p_z: Any, p_y: Any, p_x: Any, dtype: Optional[Any] = None) -> Any:
        device = p_z.device
        omega = torch.cat((
            p_z.to(device=device, dtype=torch.float32).unsqueeze(-1) * self.inv_freq_z.to(device=device),
            p_y.to(device=device, dtype=torch.float32).unsqueeze(-1) * self.inv_freq_y.to(device=device),
            p_x.to(device=device, dtype=torch.float32).unsqueeze(-1) * self.inv_freq_x.to(device=device),
        ), dim=-1)
        out = torch.cat((torch.cos(omega), torch.sin(omega)), dim=-1)
        return out.to(dtype=dtype) if dtype is not None else out

    def extra_repr(self) -> str:
        return f"dim={self.dim}, splits=({self.dim_z}, {self.dim_y}, {self.dim_x}), theta={self.theta}"


__all__ = ["qrope", "QRoPE", "DistanceDecayBias", "Sinusoidal3DEmbedding"]
