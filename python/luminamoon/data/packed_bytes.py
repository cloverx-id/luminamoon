from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING, Any, overload

from .packed_bytes_triton import (
    FNV1A_OFFSET_BASIS_U64,
    FNV1A_PRIME_U64,
    can_use_triton,
    triton_ascii_lower,
    triton_hash64,
    triton_is_ascii,
    triton_pack_from_dense,
    triton_unpack_to_dense,
)

if TYPE_CHECKING:
    import torch

    from .string_tensor import StringTensor


def _get_rust_kernel(name: str) -> Any | None:
    try:
        from . import _ffi

        rs_mod = getattr(_ffi, "_rs_mod", None)
        if rs_mod is None:
            return None
        return getattr(rs_mod, name, None)
    except Exception:
        return None


def _require_torch() -> Any:
    try:
        import torch

        return torch
    except ImportError as exc:
        raise ImportError(
            'PyTorch is required for PackedByteTensor. Install it via `pip install "luminamoon[torch]"` or `pip install torch`.'
        ) from exc


def _to_signed_i64(val_u64: int) -> int:
    val_u64 &= 0xFFFF_FFFF_FFFF_FFFF
    return val_u64 - (1 << 64) if val_u64 >= (1 << 63) else val_u64


def _cpu_fnv1a_hash64(offsets: Any, payload: Any, seed: int) -> Any:
    torch = _require_torch()
    num_seqs = int(offsets.numel()) - 1
    if num_seqs <= 0:
        return torch.empty((0,), dtype=torch.int64, device=offsets.device)

    basis = (FNV1A_OFFSET_BASIS_U64 ^ (int(seed) & 0xFFFF_FFFF_FFFF_FFFF)) & 0xFFFF_FFFF_FFFF_FFFF
    off_list = offsets.detach().cpu().tolist()
    raw_bytes = bytes(payload.detach().cpu().tolist()) if payload.numel() > 0 else b""
    out: list[int] = [0] * num_seqs
    mask64 = 0xFFFF_FFFF_FFFF_FFFF
    prime = FNV1A_PRIME_U64
    for i in range(num_seqs):
        start = int(off_list[i])
        end = int(off_list[i + 1])
        h = basis
        for b in raw_bytes[start:end]:
            h = ((h ^ b) * prime) & mask64
        out[i] = _to_signed_i64(h)
    return torch.tensor(out, dtype=torch.int64, device=offsets.device)


class PackedByteTensor:
    """Device-agnostic ragged tensor of UTF-8 or raw byte sequences.

    Stores `N` variable-length byte sequences as two flat contiguous PyTorch tensors:
    - `offsets`: `int32` tensor of shape `[N + 1]` with `offsets[0] == 0` and
      `offsets[N] == payload.numel()`.
    - `payload`: `uint8` tensor of shape `[total_bytes]`.

    Works on CPU, CUDA, ROCm, MPS, and XPU via standard `.to(device)` semantics.
    On CUDA devices with Triton installed, elementwise and ragged pack/unpack
    operations dispatch to fused Triton kernels.
    """

    def __init__(
        self,
        offsets: torch.Tensor,
        payload: torch.Tensor,
        *,
        validate: bool = True,
    ) -> None:
        torch = _require_torch()
        if offsets.ndim != 1:
            raise ValueError(f"offsets must be 1D, got shape {tuple(offsets.shape)}")
        if payload.ndim != 1:
            raise ValueError(f"payload must be 1D, got shape {tuple(payload.shape)}")
        if offsets.dtype not in (torch.int32, torch.int64):
            raise TypeError(f"offsets must be int32 or int64, got {offsets.dtype}")
        if payload.dtype != torch.uint8:
            raise TypeError(f"payload must be uint8, got {payload.dtype}")
        if offsets.device != payload.device:
            raise ValueError(
                f"offsets ({offsets.device}) and payload ({payload.device}) must be on the same device"
            )
        if offsets.numel() < 1:
            raise ValueError("offsets must contain at least 1 element ([0] for an empty batch)")

        self._offsets = offsets.contiguous()
        self._payload = payload.contiguous()

        if validate:
            if int(self._offsets[0].item()) != 0:
                raise ValueError(f"offsets[0] must be 0, got {int(self._offsets[0].item())}")
            if int(self._offsets[-1].item()) != int(self._payload.numel()):
                raise ValueError(
                    f"offsets[-1] ({int(self._offsets[-1].item())}) must match payload length ({int(self._payload.numel())})"
                )
            if self._offsets.numel() > 1 and bool((self._offsets[1:] < self._offsets[:-1]).any().item()):
                raise ValueError("offsets must be monotonically non-decreasing")

    @property
    def offsets(self) -> torch.Tensor:
        return self._offsets

    @property
    def payload(self) -> torch.Tensor:
        return self._payload

    @property
    def device(self) -> torch.device:
        return self._payload.device

    @property
    def total_bytes(self) -> int:
        return int(self._payload.numel())

    @property
    def is_pinned(self) -> bool:
        return bool(self._offsets.is_pinned() and self._payload.is_pinned())

    @classmethod
    def from_string_tensor(
        cls,
        tensor: StringTensor,
        *,
        device: str | Any = "cpu",
        pin_memory: bool = False,
    ) -> PackedByteTensor:
        """Converts a `StringTensor` into a device-agnostic `PackedByteTensor`."""
        torch = _require_torch()
        offset_bytes, payload_bytes = tensor.to_gpu_buffers()
        if len(payload_bytes) > 0x7FFF_FFFF:
            raise ValueError(
                f"StringTensor payload ({len(payload_bytes)} bytes) exceeds int32 offset limit."
            )
        if offset_bytes:
            offsets = torch.frombuffer(bytearray(offset_bytes), dtype=torch.int32)
        else:
            offsets = torch.zeros((1,), dtype=torch.int32)
        if payload_bytes:
            payload = torch.frombuffer(bytearray(payload_bytes), dtype=torch.uint8)
        else:
            payload = torch.empty((0,), dtype=torch.uint8)

        if pin_memory and torch.cuda.is_available():
            offsets = offsets.pin_memory()
            payload = payload.pin_memory()

        target = torch.device(device)
        if target != offsets.device:
            non_blocking = bool(pin_memory and target.type == "cuda")
            offsets = offsets.to(target, non_blocking=non_blocking)
            payload = payload.to(target, non_blocking=non_blocking)

        return cls(offsets, payload, validate=False)

    @classmethod
    def from_strings(
        cls,
        strings: Sequence[str],
        *,
        device: str | Any = "cpu",
        pin_memory: bool = False,
    ) -> PackedByteTensor:
        """Constructs a `PackedByteTensor` from a sequence of Python strings."""
        from .string_tensor import StringTensor

        st = StringTensor.from_list(strings)
        return cls.from_string_tensor(st, device=device, pin_memory=pin_memory)

    @classmethod
    def from_dense(
        cls,
        dense: torch.Tensor,
        lengths: torch.Tensor | None = None,
        *,
        pad_value: int = 0,
    ) -> PackedByteTensor:
        """Packs a 2D `[N, L]` `uint8` tensor into a ragged `PackedByteTensor`."""
        torch = _require_torch()
        if dense.ndim != 2:
            raise ValueError(f"dense must be 2D [N, L], got shape {tuple(dense.shape)}")
        if dense.dtype != torch.uint8:
            raise TypeError(f"dense must have dtype uint8, got {dense.dtype}")

        dense_c = dense.contiguous()
        num_seqs, width = int(dense_c.shape[0]), int(dense_c.shape[1])
        dev = dense_c.device

        if lengths is None:
            if width == 0:
                seq_lens = torch.zeros((num_seqs,), dtype=torch.int32, device=dev)
            else:
                non_pad = dense_c != (int(pad_value) & 0xFF)
                idx = torch.arange(1, width + 1, dtype=torch.int32, device=dev).unsqueeze(0)
                seq_lens = torch.where(non_pad, idx, 0).amax(dim=1)
        else:
            if lengths.ndim != 1 or int(lengths.numel()) != num_seqs:
                raise ValueError(f"lengths must have shape [{num_seqs}], got {tuple(lengths.shape)}")
            seq_lens = lengths.to(device=dev, dtype=torch.int32).clamp(0, width)

        offsets = torch.zeros((num_seqs + 1,), dtype=torch.int32, device=dev)
        if num_seqs > 0:
            torch.cumsum(seq_lens, dim=0, out=offsets[1:])
        total_bytes = int(offsets[-1].item())

        if can_use_triton(dense_c):
            payload = triton_pack_from_dense(dense_c, offsets, total_bytes)
        elif num_seqs == 0 or total_bytes == 0:
            payload = torch.empty((0,), dtype=torch.uint8, device=dev)
        else:
            rust_fn = _get_rust_kernel("packed_bytes_pack_dense_into") if dev.type == "cpu" else None
            if rust_fn is not None and offsets.dtype == torch.int32:
                payload = torch.empty((total_bytes,), dtype=torch.uint8, device=dev)
                rust_fn(dense_c, offsets, payload, width)
                return cls(offsets, payload, validate=False)
            col_idx = torch.arange(width, dtype=torch.int32, device=dev).unsqueeze(0)
            mask = col_idx < seq_lens.unsqueeze(1)
            payload = dense_c[mask].contiguous()

        return cls(offsets, payload, validate=False)

    def to(self, device: str | Any, *, non_blocking: bool = False) -> PackedByteTensor:
        """Moves offsets and payload tensors to the target device."""
        return PackedByteTensor(
            self._offsets.to(device, non_blocking=non_blocking),
            self._payload.to(device, non_blocking=non_blocking),
            validate=False,
        )

    def cpu(self) -> PackedByteTensor:
        return self.to("cpu")

    def cuda(self, device: int | str | Any = None, *, non_blocking: bool = False) -> PackedByteTensor:
        target = "cuda" if device is None else device
        return self.to(target, non_blocking=non_blocking)

    def pin_memory(self) -> PackedByteTensor:
        """Pins host buffers for asynchronous DMA transfers."""
        return PackedByteTensor(
            self._offsets.pin_memory(),
            self._payload.pin_memory(),
            validate=False,
        )

    def lengths(self) -> torch.Tensor:
        """Returns 1D `int32` tensor of byte lengths for each sequence."""
        return (self._offsets[1:] - self._offsets[:-1]).to(self._offsets.dtype)

    def slice(self, start: int, end: int) -> PackedByteTensor:
        """Returns a slice of sequences `[start:end]` sharing the underlying payload buffer."""
        n = len(self)
        s = max(0, min(int(start), n))
        e = max(s, min(int(end), n))
        base = self._offsets[s]
        byte_start = int(base.item())
        byte_end = int(self._offsets[e].item())
        sub_offsets = self._offsets[s : e + 1] - base
        sub_payload = self._payload[byte_start:byte_end]
        return PackedByteTensor(sub_offsets, sub_payload, validate=False)

    def to_dense(
        self,
        *,
        pad_value: int = 0,
        max_len: int | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Unpacks into a padded 2D `[N, L]` `uint8` tensor and `[N]` length tensor."""
        torch = _require_torch()
        num_seqs = len(self)
        seq_lens = self.lengths()
        if num_seqs == 0:
            width = 0 if max_len is None else max(0, int(max_len))
            return (
                torch.empty((0, width), dtype=torch.uint8, device=self.device),
                seq_lens,
            )

        width = int(seq_lens.max().item()) if max_len is None else max(0, int(max_len))
        clipped_lens = seq_lens.clamp(max=width)

        if can_use_triton(self._payload):
            dense = triton_unpack_to_dense(
                self._offsets,
                self._payload,
                num_seqs,
                width,
                pad_value,
            )
            return dense, clipped_lens

        rust_fn = _get_rust_kernel("packed_bytes_unpack_dense_into") if self.device.type == "cpu" else None
        if rust_fn is not None and self._offsets.dtype == torch.int32:
            dense = torch.empty((num_seqs, width), dtype=torch.uint8, device=self.device)
            rust_fn(self._offsets, self._payload, dense, width, int(pad_value) & 0xFF)
            return dense, clipped_lens

        dense = torch.full((num_seqs, width), int(pad_value) & 0xFF, dtype=torch.uint8, device=self.device)
        if width > 0 and self.total_bytes > 0:
            if max_len is None or width >= int(seq_lens.max().item()):
                col_idx = torch.arange(width, dtype=seq_lens.dtype, device=self.device).unsqueeze(0)
                mask = col_idx < seq_lens.unsqueeze(1)
                dense[mask] = self._payload
            else:
                off_list = self._offsets.detach().cpu().tolist()
                for i in range(num_seqs):
                    s = int(off_list[i])
                    ln = min(int(off_list[i + 1]) - s, width)
                    if ln > 0:
                        dense[i, :ln] = self._payload[s : s + ln]
        return dense, clipped_lens

    def ascii_lower(self) -> PackedByteTensor:
        """Lowercases ASCII bytes `A-Z` to `a-z` while leaving UTF-8 multibyte sequences intact."""
        torch = _require_torch()
        if can_use_triton(self._payload):
            lowered = triton_ascii_lower(self._payload)
        else:
            rust_fn = _get_rust_kernel("packed_bytes_ascii_lower_into") if self.device.type == "cpu" else None
            if rust_fn is not None:
                lowered = torch.empty_like(self._payload)
                rust_fn(self._payload, lowered)
            else:
                is_upper = (self._payload >= 65) & (self._payload <= 90)
                lowered = torch.where(is_upper, self._payload + 32, self._payload)
        return PackedByteTensor(self._offsets.clone(), lowered, validate=False)

    def hash64(self, *, seed: int = 0) -> torch.Tensor:
        """Computes deterministic 64-bit FNV-1a hashes (`int64 [N]`) per sequence."""
        torch = _require_torch()
        num_seqs = len(self)
        if can_use_triton(self._payload):
            return triton_hash64(self._offsets, self._payload, num_seqs, seed)
        rust_fn = _get_rust_kernel("packed_bytes_hash64_into") if self.device.type == "cpu" else None
        if rust_fn is not None and self._offsets.dtype == torch.int32:
            out = torch.empty((num_seqs,), dtype=torch.int64, device=self.device)
            rust_fn(self._offsets, self._payload, out, int(seed) & 0xFFFF_FFFF_FFFF_FFFF)
            return out
        return _cpu_fnv1a_hash64(self._offsets, self._payload, seed)

    def is_ascii(self) -> torch.Tensor:
        """Returns a boolean tensor `[N]` indicating whether each sequence contains only ASCII bytes."""
        torch = _require_torch()
        num_seqs = len(self)
        if num_seqs == 0:
            return torch.empty((0,), dtype=torch.bool, device=self.device)
        if can_use_triton(self._payload):
            return triton_is_ascii(self._offsets, self._payload, num_seqs)

        rust_fn = _get_rust_kernel("packed_bytes_is_ascii_into") if self.device.type == "cpu" else None
        if rust_fn is not None and self._offsets.dtype == torch.int32:
            out_u8 = torch.empty((num_seqs,), dtype=torch.uint8, device=self.device)
            rust_fn(self._offsets, self._payload, out_u8)
            return out_u8.to(torch.bool)

        if self.total_bytes == 0 or bool((self._payload < 128).all().item()):
            return torch.ones((num_seqs,), dtype=torch.bool, device=self.device)

        non_ascii = (self._payload >= 128).to(torch.int32)
        prefix = torch.zeros((self.total_bytes + 1,), dtype=torch.int32, device=self.device)
        torch.cumsum(non_ascii, dim=0, out=prefix[1:])
        idx = self._offsets.to(torch.int64)
        counts = prefix[idx[1:]] - prefix[idx[:-1]]
        return counts == 0

    def byte_histogram(self) -> torch.Tensor:
        """Returns a 256-bin `int64` frequency histogram over all bytes in `payload`."""
        torch = _require_torch()
        if self.total_bytes == 0:
            return torch.zeros((256,), dtype=torch.int64, device=self.device)
        rust_fn = _get_rust_kernel("packed_bytes_histogram_into") if self.device.type == "cpu" else None
        if rust_fn is not None:
            out = torch.empty((256,), dtype=torch.int64, device=self.device)
            rust_fn(self._payload, out)
            return out
        return torch.bincount(self._payload.to(torch.int64), minlength=256)

    def to_string_tensor(self) -> StringTensor:
        """Converts back to a CPU `StringTensor`."""
        from .string_tensor import StringTensor

        cpu_bt = self.cpu() if self.device.type != "cpu" else self
        return StringTensor.from_gpu_buffers(cpu_bt._offsets, cpu_bt._payload)

    def to_strings(self) -> list[str]:
        """Decodes all sequences back to Python UTF-8 strings."""
        return self.to_string_tensor().to_list()

    def __len__(self) -> int:
        return int(self._offsets.numel()) - 1

    @overload
    def __getitem__(self, index: int) -> torch.Tensor: ...

    @overload
    def __getitem__(self, index: slice) -> PackedByteTensor: ...

    def __getitem__(self, index: int | slice) -> torch.Tensor | PackedByteTensor:
        if isinstance(index, slice):
            start, stop, step = index.indices(len(self))
            if step == 1:
                return self.slice(start, stop)
            torch = _require_torch()
            parts = [self[i] for i in range(start, stop, step)]
            lens = [int(p.numel()) for p in parts]
            offsets = torch.zeros((len(parts) + 1,), dtype=self._offsets.dtype, device=self.device)
            if lens:
                offsets[1:] = torch.tensor(lens, dtype=self._offsets.dtype, device=self.device).cumsum(0)
                payload = torch.cat(parts, dim=0)
            else:
                payload = torch.empty((0,), dtype=torch.uint8, device=self.device)
            return PackedByteTensor(offsets, payload, validate=False)

        n = len(self)
        idx = index + n if index < 0 else index
        if idx < 0 or idx >= n:
            raise IndexError(f"PackedByteTensor index {index} out of range for length {n}")
        s = int(self._offsets[idx].item())
        e = int(self._offsets[idx + 1].item())
        return self._payload[s:e]

    def __repr__(self) -> str:
        return (
            f"PackedByteTensor(num_sequences={len(self)}, "
            f"total_bytes={self.total_bytes}, device='{self.device}')"
        )


__all__ = ["PackedByteTensor"]
