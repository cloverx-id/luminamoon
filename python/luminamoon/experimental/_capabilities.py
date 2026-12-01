from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Literal, Optional, Tuple

if TYPE_CHECKING:
    import torch

LinearPrecisionMode = Literal["w8a8g8", "w4a8g8", "w4a4g8", "w4a4g4", "fp16_e8m0"]
OptimizerStateMode = Literal["fp8_packed16", "mix_fp8_fp4", "fp4_packed8", "fp4_tm", "factored2d", "fp32"]


@dataclass(frozen=True)
class LowBitCapabilities:
    """Detected hardware capabilities and recommended low-bit modes for a device."""

    device_type: str
    arch: str
    native_fp8_tc: bool
    native_fp4_tc: bool
    triton_t2_l1: bool
    rust_experimental_ffi: bool
    recommended_optimizer_mode: OptimizerStateMode
    recommended_linear_mode: LinearPrecisionMode


def _probe_rust_experimental_ffi() -> bool:
    try:
        from luminamoon.optimizer import _luminamoon_optimizer_rs as rs  # type: ignore[attr-defined]

        fn = getattr(rs, "is_experimental_rust_available_pyo3", None)
        return bool(fn()) if callable(fn) else False
    except Exception:
        return False


def _probe_triton_t2_l1() -> bool:
    try:
        from .optimizer.kernels import is_triton_fp8_packed16_available

        return bool(is_triton_fp8_packed16_available())
    except Exception:
        return False


def _import_torch() -> Any:
    try:
        import torch

        return torch
    except ImportError:
        return None


def _cuda_capability(device_type: str, device: Any) -> Optional[Tuple[int, int]]:
    torch = _import_torch()
    if torch is None or device_type != "cuda" or not torch.cuda.is_available():
        return None
    try:
        major, minor = torch.cuda.get_device_capability(device)
        return int(major), int(minor)
    except Exception:
        return None


def _resolve_device(device: Optional[torch.device | str]) -> Tuple[str, Any]:
    torch = _import_torch()
    if torch is None:
        if isinstance(device, str) and device.strip():
            dev_type = device.strip().split(":", 1)[0].lower()
            return dev_type, device
        return "cpu", "cpu"
    if isinstance(device, str):
        dev = torch.device(device)
        return str(dev.type), dev
    if device is not None and isinstance(device, torch.device):
        return str(device.type), device
    if torch.cuda.is_available():
        dev = torch.device("cuda", torch.cuda.current_device())
        return str(dev.type), dev
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        dev = torch.device("mps")
        return str(dev.type), dev
    dev = torch.device("cpu")
    return str(dev.type), dev


def detect_lowbit_capabilities(
    device: Optional[torch.device | str] = None,
) -> LowBitCapabilities:
    """Inspect device capabilities and pick recommended FP8/FP4/FP16 modes.

    Linear/Conv mode policy (compute-bound):
      - CUDA sm_100+ (Blackwell / Rubin, native FP4 + FP8 Tensor Cores): ``"w4a4g8"``
      - CUDA sm_89..sm_99 (Ada / Hopper, native FP8 Tensor Cores): ``"w8a8g8"``
      - Older CUDA (< sm_89), MPS, or CPU: ``"fp16_e8m0"``

    Optimizer state mode policy (memory-bandwidth-bound):
      - Portable bit-shift FP8/FP4 works across all CUDA SMs and CPUs, defaulting to
        ``"mix_fp8_fp4"`` (~1.69 B/param with block Tile-Mean).
    """
    dev_type, dev = _resolve_device(device)
    cc = _cuda_capability(dev_type, dev)
    native_fp8_tc = False
    native_fp4_tc = False
    arch = dev_type

    if cc is not None:
        major, minor = cc
        arch = f"sm_{major}{minor}"
        native_fp8_tc = (major > 8) or (major == 8 and minor >= 9)
        native_fp4_tc = major >= 10

    if native_fp4_tc:
        linear_mode: LinearPrecisionMode = "w4a4g8"
    elif native_fp8_tc:
        linear_mode = "w8a8g8"
    else:
        linear_mode = "fp16_e8m0"

    return LowBitCapabilities(
        device_type=dev_type,
        arch=arch,
        native_fp8_tc=native_fp8_tc,
        native_fp4_tc=native_fp4_tc,
        triton_t2_l1=(dev_type == "cuda" and _probe_triton_t2_l1()),
        rust_experimental_ffi=_probe_rust_experimental_ffi(),
        recommended_optimizer_mode="mix_fp8_fp4",
        recommended_linear_mode=linear_mode,
    )


def resolve_auto_linear_mode(device: Optional[torch.device | str] = None) -> LinearPrecisionMode:
    """Resolve ``mode='auto'`` for experimental precision wrappers on ``device``."""
    return detect_lowbit_capabilities(device).recommended_linear_mode


def resolve_auto_optimizer_mode(device: Optional[torch.device | str] = None) -> OptimizerStateMode:
    """Resolve ``state_mode='auto'`` for ``LuminaVL1Experimental`` on ``device``."""
    return detect_lowbit_capabilities(device).recommended_optimizer_mode


__all__ = [
    "LowBitCapabilities",
    "detect_lowbit_capabilities",
    "resolve_auto_linear_mode",
    "resolve_auto_optimizer_mode",
]
