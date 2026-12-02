"""Regression tests for pre-RC3 core, attention, optimizer, experimental, and data edge cases."""

from __future__ import annotations

import math
from pathlib import Path
import sys
import tempfile
import warnings

import numpy as np
import pytest
import torch
import torch.nn as nn

ROOT_PYTHON = Path(__file__).resolve().parents[1] / "python"
if str(ROOT_PYTHON) not in sys.path:
    sys.path.insert(0, str(ROOT_PYTHON))

from luminamoon.data import DataPipeline
from luminamoon.experimental.nn import PrecisionWrapper, ScaleResilientConv2d, ScaleResilientLinear
from luminamoon.nn import LatentKVAttention, QRoPE, RaAttention, RaBatchNorm2d, ra_attention
from luminamoon.optimizer import LuminaV


class _WordIntTokenizer:
    eos_token_id = None
    pad_token_id = 0

    def encode(self, text: str) -> list[int]:
        return [int(tok) for tok in text.split()]


def _token_batch_equal(a, b) -> bool:
    return (
        torch.equal(a.input_ids, b.input_ids)
        and torch.equal(a.labels, b.labels)
        and torch.equal(a.doc_ids, b.doc_ids)
        and torch.equal(a.position_ids, b.position_ids)
        and torch.equal(a.attention_mask, b.attention_mask)
        and a.source_refs == b.source_refs
        and (
            (a.is_continuation is None and b.is_continuation is None)
            or (
                a.is_continuation is not None
                and b.is_continuation is not None
                and torch.equal(a.is_continuation, b.is_continuation)
            )
        )
    )


class TestDataPipelineExactResume:
    @pytest.mark.parametrize("packing", ["continue", "best_fit", "concat", "pad"])
    @pytest.mark.parametrize("shuffle_buffer", [0, 6])
    @pytest.mark.parametrize("prefetch_batches", [0, 2])
    def test_bit_exact_resume_across_packings_shuffle_and_prefetch(
        self,
        packing: str,
        shuffle_buffer: int,
        prefetch_batches: int,
    ) -> None:
        # Variable-length documents spanning 1..3 chunks at seq_len=6.
        records = [
            {
                "text": " ".join(str(d * 100 + t) for t in range(3 + (d % 5) * 4)),
                "loss_mask": [((t % 3) != 0) for t in range(3 + (d % 5) * 4)],
            }
            for d in range(1, 21)
        ]
        kw = dict(
            tokenizer=_WordIntTokenizer(),
            batch_size=2,
            seq_len=6,
            packing=packing,
            pack_window=6,
            clean=False,
            dedup="exact",
            seed=123,
            shuffle_buffer=shuffle_buffer,
            prefetch_batches=prefetch_batches,
            overlap=2 if packing == "continue" else 0,
            cont_token_id=999 if packing == "continue" else None,
        )

        ref = list(DataPipeline(records, **kw))
        assert len(ref) >= 4
        split_at = len(ref) // 2

        with tempfile.TemporaryDirectory() as tmp:
            ckpt = Path(tmp) / f"ckpt_{packing}_{shuffle_buffer}_{prefetch_batches}"
            pipe_a = DataPipeline(records, checkpoint=ckpt, **kw)
            part_a = []
            for batch in pipe_a:
                part_a.append(batch)
                pipe_a.commit()
                if len(part_a) == split_at:
                    break
            pipe_a.close()
            state = pipe_a.state_dict()

            # 1) Resume via in-memory state_dict()
            pipe_mem = DataPipeline(records, **kw)
            pipe_mem.load_state_dict(state)
            part_b_mem = list(pipe_mem)
            assert len(part_a) + len(part_b_mem) == len(ref)
            for idx, (got, exp) in enumerate(zip(part_a + part_b_mem, ref)):
                assert _token_batch_equal(got, exp), f"state_dict mismatch at batch {idx} ({packing})"

            # 2) Resume via disk checkpoint (.state.json + .dedup)
            pipe_disk = DataPipeline(records, checkpoint=ckpt, **kw)
            part_b_disk = list(pipe_disk)
            assert len(part_a) + len(part_b_disk) == len(ref)
            for idx, (got, exp) in enumerate(zip(part_a + part_b_disk, ref)):
                assert _token_batch_equal(got, exp), f"disk checkpoint mismatch at batch {idx} ({packing})"

    def test_weighted_mixture_and_shuffle_text_exact_resume(self) -> None:
        sources = {
            "a": ([f"doc_a_{i}" for i in range(18)], 0.7),
            "b": ([f"doc_b_{i}" for i in range(12)], 0.3),
        }
        kw = dict(batch_size=3, clean=False, seed=77, shuffle_buffer=5)
        ref = list(DataPipeline(sources, **kw))
        assert len(ref) >= 5

        p1 = DataPipeline(sources, **kw)
        part1 = []
        for batch in p1:
            part1.append(batch)
            p1.commit()
            if len(part1) == 3:
                break
        sd = p1.state_dict()

        p2 = DataPipeline(sources, **kw)
        p2.load_state_dict(sd)
        part2 = list(p2)
        assert part1 + part2 == ref


class TestLatentKVAttentionStaticCacheAndHub:
    @pytest.mark.parametrize("hub_size", [0, 2])
    @pytest.mark.parametrize("bias_mode", ["none", "linear"])
    def test_static_cache_position_matches_dynamic_causal_decode(self, hub_size: int, bias_mode: str) -> None:
        torch.manual_seed(11)
        attn = LatentKVAttention(
            dim=32,
            num_heads=4,
            kv_latent_dim=16,
            hub_size=hub_size,
            bias_mode=bias_mode,
            attention_backend="sdpa",
            cache_mode="kv",
        ).eval()
        B, max_len, prefill_len = 2, 16, 6
        x_prefill = torch.randn(B, prefill_len, 32)
        x_step = torch.randn(B, 1, 32)

        with torch.no_grad():
            y_dyn_pre, dyn_kv = attn(x_prefill, is_dense_with_hub=True)
            y_dyn_step, _ = attn(x_step, past_kv=dyn_kv, is_dense_with_hub=False)

            # Poison unwritten slots with large sentinel values to ensure they are masked out.
            k_buf = torch.full((B, 4, max_len, 8), 1e4)
            v_buf = torch.full((B, 4, max_len, 8), -1e4)
            pos_pre = torch.arange(prefill_len, dtype=torch.long)
            y_st_pre, st_kv = attn(x_prefill, past_kv=(k_buf, v_buf), is_dense_with_hub=True, cache_position=pos_pre)
            pos_step = torch.tensor([prefill_len], dtype=torch.long)
            y_st_step, _ = attn(x_step, past_kv=st_kv, is_dense_with_hub=False, cache_position=pos_step)

        assert torch.allclose(y_st_pre, y_dyn_pre, atol=1e-5, rtol=1e-5)
        assert torch.allclose(y_st_step, y_dyn_step, atol=1e-5, rtol=1e-5)

    def test_seq_len_smaller_than_hub_size_raises_value_error(self) -> None:
        attn = LatentKVAttention(dim=32, num_heads=4, kv_latent_dim=16, hub_size=4, bias_mode="none").eval()
        with pytest.raises(ValueError, match="hub_size"):
            attn(torch.randn(1, 2, 32), is_dense_with_hub=True)


class TestLuminaVFuseTensorsAliasing:
    def test_cross_group_weight_tying_preserved_with_fuse_tensors(self) -> None:
        w_emb = nn.Parameter(torch.randn(16, 8))
        w_head = nn.Parameter(w_emb.data)  # distinct Parameter sharing storage across groups
        other = nn.Parameter(torch.randn(8, 8))
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            opt = LuminaV(
                [
                    {"params": [w_emb, other], "weight_decay": 0.01, "fuse_tensors": True},
                    {"params": [w_head], "weight_decay": 0.0, "fuse_tensors": True},
                ],
                lr=1e-2,
                execution="eager",
            )
            w_emb.grad = torch.ones_like(w_emb)
            w_head.grad = torch.ones_like(w_head)
            other.grad = torch.ones_like(other)
            opt.step()
        assert any("aliasing the same storage" in str(w.message) for w in caught)
        assert w_emb.untyped_storage().data_ptr() == w_head.untyped_storage().data_ptr()
        assert torch.equal(w_emb.data, w_head.data)

    def test_overlapping_slice_alias_preserved_with_fuse_tensors(self) -> None:
        base = nn.Parameter(torch.randn(16, 8))
        sub = nn.Parameter(base.data[4:12])  # overlapping storage view with different data_ptr and numel
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            opt = LuminaV([base, sub], lr=1e-2, fuse_tensors=True, execution="eager")
            base.grad = torch.ones_like(base)
            sub.grad = torch.ones_like(sub)
            opt.step()
        assert any("aliasing the same storage" in str(w.message) for w in caught)
        assert base.untyped_storage().data_ptr() == sub.untyped_storage().data_ptr()
        assert torch.equal(base.data[4:12], sub.data)

    def test_fuse_tensors_rebuild_after_load_state_dict_and_post_fusion_tying(self) -> None:
        from luminamoon.optimizer.buckets import build_contiguous_buckets

        p1 = nn.Parameter(torch.randn(16, 8))
        p2 = nn.Parameter(torch.randn(8, 8))
        opt = LuminaV([p1, p2], lr=1e-2, fuse_tensors=True, execution="eager")
        assert len(opt._fused_buckets) == 1
        for _ in range(2):
            p1.grad = torch.ones_like(p1)
            p2.grad = torch.ones_like(p2)
            opt.step()
        sd = opt.state_dict()

        # Rebuilding already-fused disjoint slices via load_state_dict must preserve fusion.
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            opt.load_state_dict(sd)
        assert not any("aliasing the same storage" in str(w.message) for w in caught)
        assert len(opt._fused_buckets) == 1

        # Tying a new parameter to an already-fused slice must still trigger alias protection.
        p3 = nn.Parameter(p1.data)
        with warnings.catch_warnings(record=True) as caught_tie:
            warnings.simplefilter("always")
            opt.add_param_group({"params": [p3], "lr": 1e-2, "fuse_tensors": True})
            build_contiguous_buckets(opt, force_rebuild=True)
        assert any("aliasing the same storage" in str(w.message) for w in caught_tie)
        assert p3.untyped_storage().data_ptr() == p1.untyped_storage().data_ptr()


class TestQRoPEEdgeCases:
    def test_torch_compile_dynamic_offset_beyond_initial_cache(self) -> None:
        rope = QRoPE(head_dim=16, max_seq_len=32)
        compiled = torch.compile(rope, fullgraph=True, backend="eager")
        x = torch.randn(2, 2, 4, 16)
        offset = torch.tensor([1000, 1001, 1002, 1003], dtype=torch.long)
        y_eager = rope(x, offset=offset)
        y_comp = compiled(x, offset=offset)
        assert torch.allclose(y_comp, y_eager, atol=1e-5, rtol=1e-5)

    def test_meta_device_tensor_offset_succeeds(self) -> None:
        rope = QRoPE(head_dim=16, max_seq_len=32).to("meta")
        x = torch.empty(2, 2, 4, 16, device="meta")
        offset = torch.empty(2, 4, dtype=torch.long, device="meta")
        y = rope(x, offset=offset)
        assert y.device.type == "meta" and y.shape == x.shape

    def test_fp64_precision_and_large_offset_cache_cap(self) -> None:
        rope = QRoPE(head_dim=16, max_seq_len=64)
        x64 = torch.randn(1, 2, 4, 16, dtype=torch.float64)
        y64 = rope(x64, offset=20_000_000)
        assert y64.dtype == torch.float64
        # Spin(4) double-quaternion rotation preserves L2 norm to FP64 machine precision.
        norm_err = (y64.norm(dim=-1) - x64.norm(dim=-1)).abs().max().item()
        assert norm_err < 1e-12
        # Cache must remain bounded (no 20M-row allocation).
        assert rope._cached_len <= 65536


class TestEmptyTensorGuards:
    def test_ra_attention_and_module_handle_zero_length_inputs(self) -> None:
        # N_K == 0 with N_Q > 0 and autograd enabled
        q = torch.randn(1, 2, 4, 8, requires_grad=True)
        k = torch.empty(1, 2, 0, 8, requires_grad=True)
        v = torch.empty(1, 2, 0, 8, requires_grad=True)
        out = ra_attention(q, k, v, is_causal=True)
        assert out.shape == (1, 2, 4, 8) and torch.all(out == 0)
        out.sum().backward()
        assert q.grad is not None and torch.isfinite(q.grad).all()
        assert k.grad is not None and k.grad.shape == k.shape
        assert v.grad is not None and v.grad.shape == v.shape

        # N_Q == 0 via RaAttention module (including qk_norm=True)
        mod = RaAttention(dim=16, num_heads=2, qk_norm=True, is_causal=True)
        x0 = torch.empty(2, 0, 16, requires_grad=True)
        y0 = mod(x0)
        assert y0.shape == (2, 0, 16)
        y0.sum().backward()
        assert x0.grad is not None and x0.grad.shape == x0.shape

        # NumPy N_K == 0
        q_np = np.ones((1, 2, 3, 8), dtype=np.float32)
        k_np = np.empty((1, 2, 0, 8), dtype=np.float32)
        v_np = np.empty((1, 2, 0, 8), dtype=np.float32)
        out_np = ra_attention(q_np, k_np, v_np)
        assert out_np.shape == (1, 2, 3, 8) and np.all(out_np == 0.0)

    def test_ra_batch_norm2d_empty_batch_preserves_running_stats(self) -> None:
        bn = RaBatchNorm2d(4).train()
        rm_before = bn.running_mean.clone()
        rmad_before = bn.running_mad.clone()
        x0 = torch.empty(0, 4, 8, 8, requires_grad=True)
        y0 = bn(x0)
        assert y0.shape == (0, 4, 8, 8)
        assert torch.equal(bn.running_mean, rm_before)
        assert torch.equal(bn.running_mad, rmad_before)
        assert int(bn.num_batches_tracked.item()) == 0

        # NumPy empty batch
        y0_np = bn(np.empty((0, 4, 8, 8), dtype=np.float32))
        assert y0_np.shape == (0, 4, 8, 8)
        assert torch.equal(bn.running_mean, rm_before)


class TestScaleResilientSettersAndCrossScale:
    def test_weight_and_bias_setters_support_weight_tying(self) -> None:
        class _TiedLM(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.emb = nn.Embedding(32, 16)
                self.head = nn.Linear(16, 32, bias=True)

            def tie_weights(self) -> None:
                self.head.weight = self.emb.weight

        model = _TiedLM()
        wrapped = PrecisionWrapper(model, mode="fp16_e8m0", warn=False)
        assert isinstance(wrapped.module.head, ScaleResilientLinear)
        wrapped.module.tie_weights()
        assert wrapped.module.head.weight is wrapped.module.emb.weight
        new_bias = nn.Parameter(torch.zeros(32))
        wrapped.module.head.bias = new_bias
        assert wrapped.module.head.bias is new_bias

        conv = ScaleResilientConv2d(nn.Conv2d(4, 4, 3, padding=1), mode="fp16_e8m0", warn=False)
        new_cw = nn.Parameter(torch.randn(4, 4, 3, 3))
        new_cb = nn.Parameter(torch.zeros(4))
        conv.weight = new_cw
        conv.bias = new_cb
        assert conv.weight is new_cw and conv.bias is new_cb

    def test_fp16_e8m0_cross_scale_product_no_overflow(self) -> None:
        lin = nn.Linear(16, 8, bias=False)
        with torch.no_grad():
            lin.weight.fill_(1e-36)
        wrapped = ScaleResilientLinear(lin, mode="fp16_e8m0", warn=False)
        x = torch.full((2, 16), 1e36, dtype=torch.float32, requires_grad=True)
        y = wrapped(x)
        assert torch.isfinite(y).all()
        assert math.isclose(float(y.mean().item()), 16.0, rel_tol=1e-2)
        y.sum().backward()
        assert x.grad is not None and torch.isfinite(x.grad).all()
        assert wrapped.weight.grad is not None and torch.isfinite(wrapped.weight.grad).all()

        conv = nn.Conv2d(4, 4, 3, padding=1, bias=False)
        with torch.no_grad():
            conv.weight.fill_(1e-36)
        wconv = ScaleResilientConv2d(conv, mode="fp16_e8m0", warn=False)
        xc = torch.full((1, 4, 4, 4), 1e36, dtype=torch.float32, requires_grad=True)
        yc = wconv(xc)
        assert torch.isfinite(yc).all()
        yc.sum().backward()
        assert xc.grad is not None and torch.isfinite(xc.grad).all()
        assert wconv.weight.grad is not None and torch.isfinite(wconv.weight.grad).all()
