"""Regression tests for FFI writable-buffer guards and No-GIL cache concurrency."""

from __future__ import annotations

import gc
import mmap
import sys
import tempfile
import threading
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest
import torch

from luminamoon.data.fallbacks.dedup import StreamDeduplicator as PyStreamDeduplicator
from luminamoon.nn import OrthogonalHub
from luminamoon.optimizer import LuminaV
from luminamoon.optimizer.backends.triton import multi_tensor
from luminamoon.optimizer.config import StepOptions


class TestFfiWritableGuards:
    def test_inference_mode_tensor_rejected_by_rust_ffi(self) -> None:
        from luminamoon.optimizer import _luminamoon_optimizer_rs as rs

        inp = torch.randn(8, dtype=torch.float32)
        with torch.inference_mode():
            out_inf = torch.zeros(8, dtype=torch.float32)

        with pytest.raises(ValueError, match="inference tensor"):
            rs.ra_tanh_f32_pyo3(inp, out_inf, 1.0)
        assert torch.all(out_inf == 0.0)

        with torch.inference_mode():
            in_mode = torch.ones(8, dtype=torch.float32)
            out_in_mode = torch.empty_like(in_mode)
            rs.ra_tanh_f32_pyo3(in_mode, out_in_mode, 1.0)
            assert torch.isfinite(out_in_mode).all() and (out_in_mode.abs() > 0).all()

    @pytest.mark.skipif(sys.platform != "win32", reason="OS page writability VirtualQuery guard is Windows-specific")
    def test_readonly_mmap_tensor_rejected_without_access_violation(self) -> None:
        from luminamoon.optimizer import _luminamoon_optimizer_rs as rs

        mm = mmap.mmap(-1, 4096, access=mmap.ACCESS_READ)
        arr = None
        ro_tensor = None
        p = None
        opt = None
        try:
            arr = np.frombuffer(mm, dtype=np.float32, count=8)
            ro_tensor = torch.from_numpy(arr)
            inp = torch.ones(8, dtype=torch.float32)

            with pytest.raises(ValueError, match="non-writable|read-only"):
                rs.ra_tanh_f32_pyo3(inp, ro_tensor, 1.0)

            p = torch.nn.Parameter(ro_tensor, requires_grad=True)
            p.grad = torch.ones(8, dtype=torch.float32)
            opt = LuminaV([p], lr=1e-2, buffer="t1", execution="simd", prewarm_jit=False)
            with pytest.raises(ValueError, match="non-writable|read-only"):
                opt.step()
        finally:
            del opt, p, ro_tensor, arr
            gc.collect()
            mm.close()


class TestConcurrencyAndWalSafety:
    def test_orthogonal_hub_cache_never_stale_after_concurrent_train(self) -> None:
        hub = OrthogonalHub(hub_size=4, dim=16).eval()
        errors: list[BaseException] = []

        def reader() -> None:
            try:
                for _ in range(40):
                    with torch.no_grad():
                        _ = hub(2)
            except BaseException as exc:
                errors.append(exc)

        def flipper() -> None:
            try:
                for _ in range(40):
                    hub.eval()
                    hub.train(True)
            except BaseException as exc:
                errors.append(exc)

        t1 = threading.Thread(target=reader)
        t2 = threading.Thread(target=flipper)
        t1.start()
        t2.start()
        t1.join()
        t2.join()
        assert not errors

        hub.train(True)
        assert hub._cached_q_entry is None
        assert hub._cached_basis_entry is None

    def test_multi_tensor_post_ema_cache_thread_safe_and_bounded(self) -> None:
        opts = StepOptions(
            lr=1e-3, beta1=0.9, beta2=0.999, eps=1e-8, weight_decay=0.0,
            cautious_weight_decay=False, variance_type="standard", variance_temper=1.0,
            momentum_type="standard", tau=0.0, lam=0.0, cautious=False,
            clamp_min=0.0, buffer=1, use_sr=False, bound=False,
            bound_type="radial", bound_ratio=0.1, bound_floor=0.0, master_weights="none",
            execution="triton", fused_single_pass=False, ema_decay=0.99, fsdp_sync=False, seed=0,
        )
        errors: list[BaseException] = []

        class _FakeKernel:
            def __getitem__(self, _grid: object) -> object:
                return lambda *args, **kwargs: None

        with multi_tensor._META_CACHE_LOCK:
            multi_tensor._POST_EMA_META_CACHE.clear()

        def worker(tid: int) -> None:
            try:
                for step in range(25):
                    sc = torch.zeros(6, dtype=torch.float32)
                    multi_tensor.launch_multi_tensor_post_step_ema(
                        torch.device("cpu"), opts, [sc], [16 + tid * 100 + step]
                    )
            except BaseException as exc:
                errors.append(exc)

        with patch.object(multi_tensor, "_lumina_post_step_ema_multi_kernel", _FakeKernel()):
            threads = [threading.Thread(target=worker, args=(i,)) for i in range(8)]
            for t in threads:
                t.start()
            for t in threads:
                t.join()

        assert not errors
        with multi_tensor._META_CACHE_LOCK:
            assert len(multi_tensor._POST_EMA_META_CACHE) <= multi_tensor._META_CACHE_MAX_ENTRIES

    def test_python_fallback_wal_concurrent_save_load_no_permission_error(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            wal_path = str(Path(td) / "stream")
            d = PyStreamDeduplicator()
            d.filter_batch([f"init-{i}" for i in range(10)], batch_id=0)
            d.commit(batch_id=0)
            d.save_wal(wal_path)

            errors: list[BaseException] = []

            def saver() -> None:
                try:
                    for i in range(1, 21):
                        d.filter_batch([f"item-{i}"], batch_id=i)
                        d.commit(batch_id=i)
                        d.save_wal(wal_path)
                except BaseException as exc:
                    errors.append(exc)

            def loader() -> None:
                try:
                    for _ in range(20):
                        d.load_wal(wal_path)
                except BaseException as exc:
                    errors.append(exc)

            t1 = threading.Thread(target=saver)
            t2 = threading.Thread(target=loader)
            t1.start()
            t2.start()
            t1.join()
            t2.join()

            assert not errors
            leftover = [p.name for p in Path(td).iterdir() if ".tmp." in p.name]
            assert leftover == []
