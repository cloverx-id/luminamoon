"""Regression tests for core NN, optimizer, and data engine behavior."""

from __future__ import annotations

import ast
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest
import torch
import torch.nn as nn

from luminamoon.data import DataPipeline, ResumablePipeline, StateTracker, StreamDeduplicator
from luminamoon.data._ring_codec import encode_text_to_tokens
from luminamoon.data.fallbacks.dedup import StreamDeduplicator as _PyStreamDeduplicator
from luminamoon.nn import LatentKVAttention, LinearCrossEntropy, QRoPE, ReversibleDKDBlock
from luminamoon.nn._compat import StandaloneModule, _init_linear_np
from luminamoon.nn._loss_ops import _linear_ce_backward_impl
from luminamoon.nn.kernels._base import _ptr_aligned
from luminamoon.optimizer import LuminaV
from luminamoon.optimizer._lr_probe import probe_hyperparameters_empirical
from luminamoon.optimizer._model_profile import ModelProfile


ROOT_PYTHON = Path(__file__).resolve().parents[1] / "python"


def test_ptr_aligned_returns_distinct_per_pointer_bitmask() -> None:
    base = torch.zeros(64, dtype=torch.uint8)
    offset = 16 - (base.data_ptr() % 16)
    aligned_a = base[offset : offset + 16]
    aligned_b = base[offset + 16 : offset + 32]
    unaligned_a = base[offset + 1 : offset + 17]
    unaligned_b = base[offset + 17 : offset + 33]

    mask_both = _ptr_aligned(aligned_a, aligned_b)
    mask_first_only = _ptr_aligned(aligned_a, unaligned_b)
    mask_second_only = _ptr_aligned(unaligned_a, aligned_b)
    mask_neither = _ptr_aligned(unaligned_a, unaligned_b)

    assert type(mask_both) is int
    assert mask_both == 0b11
    assert mask_first_only == 0b01
    assert mask_second_only == 0b10
    assert mask_neither == 0b00
    assert len({mask_both, mask_first_only, mask_second_only, mask_neither}) == 4


def test_fused_ce_chunk_bwd_autotune_declares_restore_value_only_on_inplace_kernel() -> None:
    src = (ROOT_PYTHON / "luminamoon" / "nn" / "kernels" / "loss_ce_chunk.py").read_text(encoding="utf-8")
    tree = ast.parse(src)
    found: dict[str, list[str] | None] = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name in (
            "_fused_ce_chunk_fwd_kernel",
            "_fused_ce_chunk_bwd_inplace_kernel",
        ):
            restore_vals: list[str] | None = None
            for dec in node.decorator_list:
                if isinstance(dec, ast.Call):
                    for kw in dec.keywords:
                        if kw.arg == "restore_value" and isinstance(kw.value, ast.List):
                            restore_vals = [
                                elt.value for elt in kw.value.elts if isinstance(elt, ast.Constant) and isinstance(elt.value, str)
                            ]
            found[node.name] = restore_vals

    assert found["_fused_ce_chunk_fwd_kernel"] is None
    assert found["_fused_ce_chunk_bwd_inplace_kernel"] == ["z_ptr"]


@pytest.mark.parametrize("num_tokens", [128, 4200])
def test_linear_ce_fp16_prescaled_backward_avoids_overflow_and_underflow(num_tokens: int) -> None:
    torch.manual_seed(17)
    dim, vocab = 16, 32
    x = torch.randn(num_tokens, dim, dtype=torch.float16) * 2.5
    w = torch.randn(vocab, dim, dtype=torch.float16) * 0.25
    b = torch.randn(vocab, dtype=torch.float16) * 0.1
    targets = torch.randint(0, vocab, (num_tokens,), dtype=torch.long)

    # Reference in FP32
    x_ref = x.float().detach().requires_grad_(True)
    w_ref = w.float().detach().requires_grad_(True)
    b_ref = b.float().detach().requires_grad_(True)
    logits = x_ref @ w_ref.t() + b_ref
    lse = torch.logsumexp(logits, dim=-1)
    loss_ref = torch.nn.functional.cross_entropy(logits, targets, reduction="mean")
    grad_out = torch.tensor(1.0, dtype=torch.float32)
    loss_ref.backward(grad_out)

    dx, dw, db = _linear_ce_backward_impl(
        x_2d=x,
        x_shape=x.shape,
        weight=w,
        bias=b,
        target_1d=targets,
        lse_1d=lse.detach(),
        grad_output=grad_out,
        valid_count=torch.tensor(num_tokens, dtype=torch.long),
        ignore_index=-100,
        label_smoothing=0.0,
        logit_scale=1.0,
        reduction="mean",
        chunk_size=256,
        need_dx=True,
        need_dw=True,
        need_db=True,
        forced_lp_dtype=torch.float16,
    )
    assert dx is not None and dw is not None and db is not None
    assert torch.isfinite(dx).all()
    assert torch.isfinite(dw).all()
    assert torch.isfinite(db).all()
    assert dw.abs().max().item() > 0.0
    assert (dx.float() - x_ref.grad).abs().max().item() < 5e-2
    assert (dw.float() - w_ref.grad).abs().max().item() < 5e-2
    assert (db.float() - b_ref.grad).abs().max().item() < 5e-2

    if torch.cuda.is_available():
        lce = LinearCrossEntropy(dim, vocab).cuda().half()
        x_cu = torch.randn(256, dim, device="cuda", dtype=torch.float16, requires_grad=True)
        t_cu = torch.randint(0, vocab, (256,), device="cuda", dtype=torch.long)
        loss_cu = lce(x_cu, t_cu)
        loss_cu.backward()
        assert x_cu.grad is not None and torch.isfinite(x_cu.grad).all()
        assert lce.weight.grad is not None and torch.isfinite(lce.weight.grad).all()


@pytest.mark.parametrize("loss_branch", ["q_only", "p_only"])
def test_reversible_dkd_block_backward_handles_none_output_grads(loss_branch: str) -> None:
    torch.manual_seed(23)
    blk_eager = ReversibleDKDBlock(
        dim=32, num_heads=4, head_dim=8, kv_latent_dim=16, hub_size=0, reversible=False, attention_backend="sdpa"
    )
    blk_rev = ReversibleDKDBlock(
        dim=32, num_heads=4, head_dim=8, kv_latent_dim=16, hub_size=0, reversible=True, attention_backend="sdpa"
    )
    blk_rev.load_state_dict(blk_eager.state_dict())

    q0 = torch.randn(2, 6, 16)
    p0 = torch.randn(2, 6, 16)

    qe, pe = q0.clone().requires_grad_(True), p0.clone().requires_grad_(True)
    qn_e, pn_e, _ = blk_eager(qe, pe)
    (qn_e.square().mean() if loss_branch == "q_only" else pn_e.square().mean()).backward()

    qr, pr = q0.clone().requires_grad_(True), p0.clone().requires_grad_(True)
    qn_r, pn_r, _ = blk_rev(qr, pr)
    (qn_r.square().mean() if loss_branch == "q_only" else pn_r.square().mean()).backward()

    assert qe.grad is not None and qr.grad is not None
    assert pe.grad is not None and pr.grad is not None
    assert (qe.grad - qr.grad).abs().max().item() < 1e-5
    assert (pe.grad - pr.grad).abs().max().item() < 1e-5
    for p_e, p_r in zip(blk_eager.parameters(), blk_rev.parameters()):
        if p_e.grad is None:
            assert p_r.grad is None or p_r.grad.abs().max().item() < 1e-6
        else:
            assert p_r.grad is not None
            assert (p_e.grad - p_r.grad).abs().max().item() < 1e-5


@pytest.mark.parametrize("bias_mode", ["none", "linear"])
def test_latent_kv_attention_and_dkd_respect_attn_mask_without_cache_position(bias_mode: str) -> None:
    torch.manual_seed(31)
    attn = LatentKVAttention(
        dim=32, num_heads=4, kv_latent_dim=16, hub_size=0, bias_mode=bias_mode, attention_backend="sdpa"
    ).eval()
    x1 = torch.randn(1, 6, 32)
    x2 = x1.clone()
    x2[:, 0, :] += 25.0  # Perturb token 0 heavily; mask it out for tokens 1..5.

    bool_mask = torch.ones((1, 1, 6, 6), dtype=torch.bool)
    bool_mask[:, :, 1:, 0] = False
    add_mask = torch.zeros((1, 1, 6, 6), dtype=torch.float32)
    add_mask[:, :, 1:, 0] = float("-inf")

    with torch.no_grad():
        y1_bool, _ = attn(x1, is_dense_with_hub=False, attn_mask=bool_mask)
        y2_bool, _ = attn(x2, is_dense_with_hub=False, attn_mask=bool_mask)
        y1_add, _ = attn(x1, is_dense_with_hub=False, attn_mask=add_mask)
        y_nomask, _ = attn(x1, is_dense_with_hub=False, attn_mask=None)

    assert (y1_bool[:, 1:] - y2_bool[:, 1:]).abs().max().item() < 1e-5
    assert (y1_bool - y1_add).abs().max().item() < 1e-5
    assert (y1_bool[:, 1:] - y_nomask[:, 1:]).abs().max().item() > 1e-3

    blk = ReversibleDKDBlock(
        dim=32, num_heads=4, head_dim=8, kv_latent_dim=16, hub_size=0, bias_mode=bias_mode, reversible=True, attention_backend="sdpa"
    ).train()
    q_in = torch.randn(1, 6, 16)
    p_in = torch.randn(1, 6, 16)
    _, p_masked, _ = blk(q_in, p_in, is_dense_with_hub=False, attn_mask=bool_mask)
    _, p_unmasked, _ = blk(q_in, p_in, is_dense_with_hub=False, attn_mask=None)
    assert (p_masked[:, 1:] - p_unmasked[:, 1:]).abs().max().item() > 1e-4


@pytest.mark.parametrize("bias_mode,hub_size", [("linear", 0), ("rational", 2)])
def test_latent_kv_static_cache_applies_distance_bias_and_compiles_fullgraph(bias_mode: str, hub_size: int) -> None:
    torch.manual_seed(37)
    attn = LatentKVAttention(
        dim=32,
        num_heads=4,
        kv_latent_dim=16,
        hub_size=hub_size,
        bias_mode=bias_mode,
        cache_mode="kv",
        attention_backend="sdpa",
    ).eval()
    max_len = 16
    prefill_len = 6
    x_pre = torch.randn(1, prefill_len, 32)
    x_dec = [torch.randn(1, 1, 32) for _ in range(4)]

    with torch.no_grad():
        _, dyn_kv = attn(x_pre, past_kv=None, is_dense_with_hub=(hub_size > 0))
        k_buf = torch.zeros((1, 4, max_len, 8), dtype=x_pre.dtype)
        v_buf = torch.zeros((1, 4, max_len, 8), dtype=x_pre.dtype)
        k_buf[:, :, :prefill_len, :].copy_(dyn_kv[0])
        v_buf[:, :, :prefill_len, :].copy_(dyn_kv[1])
        mask = torch.zeros((1, 1, 1, max_len), dtype=torch.bool)
        mask[:, :, :, :prefill_len] = True

        for step, xt in enumerate(x_dec):
            pos = prefill_len + step
            y_dyn, dyn_kv = attn(xt, past_kv=dyn_kv, is_dense_with_hub=False)
            mask[:, :, :, pos] = True
            y_sta, (k_buf, v_buf) = attn(
                xt,
                past_kv=(k_buf, v_buf),
                is_dense_with_hub=False,
                cache_position=torch.tensor([pos], dtype=torch.long),
                attn_mask=mask,
            )
            assert (y_dyn - y_sta).abs().max().item() < 1e-5

        def _step(tok_x: torch.Tensor, pos_t: torch.Tensor, m_t: torch.Tensor) -> torch.Tensor:
            return attn(tok_x, past_kv=(k_buf, v_buf), is_dense_with_hub=False, cache_position=pos_t, attn_mask=m_t)[0]

        comp = torch.compile(_step, fullgraph=True, backend="eager")
        mask[:, :, :, prefill_len + 4] = True
        yc = comp(torch.randn(1, 1, 32), torch.tensor([prefill_len + 4], dtype=torch.long), mask)
        assert yc.shape == (1, 1, 32) and torch.isfinite(yc).all()


def test_qrope_and_latent_kv_attention_caches_are_thread_safe() -> None:
    torch.manual_seed(41)
    qrope = QRoPE(head_dim=16, max_seq_len=8)
    attn = LatentKVAttention(
        dim=32, num_heads=4, kv_latent_dim=16, hub_size=0, bias_mode="linear", attention_backend="sdpa"
    ).eval()

    def _worker(tid: int) -> None:
        seq_len = 8 + (tid % 12) * 4
        q = torch.randn(1, 4, seq_len, 16)
        out_q = qrope(q, offset=tid)
        assert out_q.shape == q.shape and torch.isfinite(out_q).all()
        x = torch.randn(1, 4 + (tid % 8), 32)
        with torch.no_grad():
            out_a, _ = attn(x, is_dense_with_hub=False)
        assert out_a.shape == x.shape and torch.isfinite(out_a).all()

    with ThreadPoolExecutor(max_workers=8) as pool:
        futs = [pool.submit(_worker, i) for i in range(40)]
        for f in futs:
            f.result()


def test_state_tracker_load_state_dict_persists_rollback_across_reopen(tmp_path: Path) -> None:
    meta_path = tmp_path / "rollback.meta"
    tracker = StateTracker(meta_path)
    tracker.update(shard_id=0, row_offset_in_page=10, global_row_idx=10, batch_id=5)
    tracker.commit(5)
    assert tracker.committed_batch_id == 5

    tracker.load_state_dict(
        {
            "committed_batch_id": 2,
            "consumed_tokens": 77,
            "shard_id": 0,
            "byte_offset": 64,
            "row_group_idx": 0,
            "page_idx": 0,
            "row_offset_in_page": 4,
            "global_row_idx": 4,
        }
    )
    assert tracker.committed_batch_id == 2
    del tracker

    reopened = StateTracker(meta_path)
    assert reopened.committed_batch_id == 2
    assert reopened.consumed_tokens == 77
    coord = reopened.read()
    assert coord is not None and coord.global_row_idx == 4 and coord.byte_offset == 64


def test_resumable_pipeline_prefetch_early_close_does_not_skip_rows() -> None:
    source = [f"unique sample number {i} with enough words" for i in range(20)]
    pipe = ResumablePipeline(source=source, batch_size=2, prefetch_batches=3, cleaner=None)

    it = iter(pipe)
    first_batch = next(it)
    assert first_batch == source[0:2]
    it.close()

    remaining: list[str] = []
    for batch in pipe:
        remaining.extend(batch)
    assert remaining == source[2:]


def test_stream_deduplicator_load_wal_preserves_preexisting_ram_hashes(tmp_path: Path) -> None:
    wal_rust = tmp_path / "rust.wal"
    d_seed = StreamDeduplicator(wal_path=None)
    assert d_seed.is_unique("from-disk-only", batch_id=1)
    d_seed.commit(1)
    d_seed.save_wal(wal_rust)

    d_live = StreamDeduplicator(wal_path=None)
    assert d_live.is_unique("already-in-ram", batch_id=1)
    d_live.commit(1)
    d_live.load_wal(wal_rust)
    d_live.save_wal(wal_rust)

    d_reopen = StreamDeduplicator(wal_path=wal_rust)
    assert not d_reopen.is_unique("from-disk-only", batch_id=2)
    assert not d_reopen.is_unique("already-in-ram", batch_id=2)

    wal_py = tmp_path / "py_fallback.wal"
    p_seed = _PyStreamDeduplicator()
    assert p_seed.is_unique("py-disk-only", batch_id=1)
    p_seed.commit(1)
    p_seed.save_wal(str(wal_py))

    p_live = _PyStreamDeduplicator()
    assert p_live.is_unique("py-in-ram", batch_id=1)
    p_live.commit(1)
    p_live.load_wal(str(wal_py))
    p_live.save_wal(str(wal_py))

    p_reopen = _PyStreamDeduplicator()
    p_reopen.load_wal(str(wal_py))
    assert not p_reopen.is_unique("py-disk-only", batch_id=2)
    assert not p_reopen.is_unique("py-in-ram", batch_id=2)


def test_luminav_fused_buckets_accepts_dict_grads_with_frozen_param() -> None:
    p_active = nn.Parameter(torch.randn(8, 8))
    p_frozen = nn.Parameter(torch.randn(8, 8), requires_grad=False)
    opt = LuminaV([p_active, p_frozen], lr=1e-2, fuse_tensors=True, execution="eager")

    before_active = p_active.detach().clone()
    before_frozen = p_frozen.detach().clone()
    opt.step(grads={p_active: torch.ones_like(p_active), p_frozen: torch.ones_like(p_frozen)})
    assert not torch.allclose(p_active.detach(), before_active)
    assert not torch.allclose(p_frozen.detach(), before_frozen)


def test_distributed_collective_guards_for_auto_exec_and_lr_probe() -> None:
    p = nn.Parameter(torch.randn(4, 4))
    opt = LuminaV([p], lr=1e-2, execution="auto")

    with (
        patch("torch.distributed.is_available", return_value=True),
        patch("torch.distributed.is_initialized", return_value=True),
        patch("torch.distributed.get_world_size", return_value=2),
        patch("torch.distributed.get_rank", return_value=0),
        patch("torch.distributed.broadcast_object_list", side_effect=AssertionError("unexpected collective")),
    ):
        # Empty-grad step must skip auto-benchmarking and emit no global collective
        opt.step()
        assert opt._resolved_auto_exec == {}
        # Active-grad step must resolve locally without invoking broadcast_object_list
        p.grad = torch.full_like(p, 0.05)
        opt.step()
        assert opt.last_backend is not None

    model = nn.Linear(4, 2)
    profile = ModelProfile(
        architecture="mlp",
        total_params=10,
        param_tensors=2,
        param_bytes=40,
        median_width=4,
        max_width=4,
        depth=1,
        dominant_dtype="float32",
        has_low_precision=False,
        has_fp16=False,
        has_bf16=False,
        has_batchnorm=False,
        has_moe=False,
        has_dtensor=False,
        device_type="cuda",
        free_vram_bytes=1024 * 1024 * 1024,
        total_vram_bytes=2 * 1024 * 1024 * 1024,
    )
    base_cfg = {
        "lr": 1e-2,
        "buffer": 2,
        "master_weights": "none",
        "variance_type": "standard",
        "momentum_type": "standard",
        "betas": (0.9, 0.999),
        "eps": 1e-8,
        "weight_decay": 0.0,
    }
    sync_calls: list[bool] = []

    def _fake_sync(local_bad: bool, _device: object) -> bool:
        sync_calls.append(bool(local_bad))
        return bool(local_bad)

    def _boom(_m: nn.Module) -> torch.Tensor:
        raise RuntimeError("simulated local rank OOM")

    with patch("luminamoon.optimizer._lr_probe._any_rank_diverged", side_effect=_fake_sync):
        res = probe_hyperparameters_empirical(
            model,
            _boom,
            profile=profile,
            base_config=base_cfg,
            lr_steps=2,
            lr_multipliers=(1.0,),
            execution_hint="eager",
        )
    # Call 1: VRAM check (False); Call 2: forward exception collective sync (True)
    assert sync_calls == [False, True]
    assert res["trials"][0]["status"].startswith("error:")


def test_data_pipeline_validation_hf_encoding_and_standalone_module_params() -> None:
    with pytest.raises(ValueError, match="Unsupported packing mode"):
        DataPipeline(["hello world"], packing="best-fit", batch_size=1, seq_len=8)

    class _MockEncoding:
        def __init__(self, ids: list[int]) -> None:
            self.ids = ids

    class _MockHFTokenizer:
        def encode(self, text: str) -> _MockEncoding:
            return _MockEncoding([ord(c) for c in text[:4]])

    tok = _MockHFTokenizer()
    assert encode_text_to_tokens(tok, 999, "abcd") == [97, 98, 99, 100, 999]
    pipe = DataPipeline(["abcd", "efgh"], tokenizer=tok, batch_size=1, seq_len=8, packing="pad", clean=False)
    batches = list(pipe)
    assert len(batches) == 2

    class _TinyStandalone(StandaloneModule):
        def __init__(self) -> None:
            super().__init__()
            self.proj = _init_linear_np(4, 3, bias=True)
            self.no_bias = _init_linear_np(3, 2, bias=False)

    mod = _TinyStandalone()
    assert set(mod._parameters.keys()) == {"proj.weight", "proj.bias", "no_bias.weight"}
    params = mod.parameters()
    assert len(params) == 3
    assert all(isinstance(v, np.ndarray) for v in params)


@pytest.mark.parametrize("exec_mode", ["simd", "scalar", "eager"])
def test_explicit_cpu_execution_skips_gpu_hardware_probe(exec_mode: str) -> None:
    p = nn.Parameter(torch.randn(128, dtype=torch.float32))
    opt = LuminaV([p], lr=1e-3, execution=exec_mode, prewarm_jit=False)
    p.grad = torch.randn_like(p)
    with patch.object(LuminaV, "detect_hardware", side_effect=AssertionError("must not probe GPU driver on CPU path")):
        opt.step()
    assert torch.isfinite(p).all()


def test_resolve_auto_execution_on_cuda_skips_gpu_hardware_probe() -> None:
    if not torch.cuda.is_available():
        pytest.skip("Requires a CUDA device")
    p = nn.Parameter(torch.randn(128, device="cuda", dtype=torch.float32))
    opt = LuminaV([p], lr=1e-3, execution="auto", prewarm_jit=False)
    p.grad = torch.randn_like(p)
    with patch.object(LuminaV, "detect_hardware", side_effect=AssertionError("must not probe Rust GPU driver on CUDA auto path")):
        opt.step()
    assert torch.isfinite(p).all()


def test_detect_hardware_preserves_active_cuda_device() -> None:
    if not (torch.cuda.is_available() and torch.cuda.device_count() >= 2):
        pytest.skip("Requires at least 2 CUDA devices")
    prev_dev = torch.cuda.current_device()
    try:
        # Check before any allocation on device 1 as well as after allocation.
        torch.cuda.set_device(1)
        LuminaV.detect_hardware()
        assert torch.cuda.current_device() == 1
        _ = torch.empty(1, device="cuda:1")
        LuminaV.detect_hardware()
        assert torch.cuda.current_device() == 1
    finally:
        torch.cuda.set_device(prev_dev)
