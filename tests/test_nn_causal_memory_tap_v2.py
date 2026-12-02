"""Tests for per-token cross-attention and is_continuation gating in CausalMemoryTap."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from luminamoon.data import SequencePacker
from luminamoon.nn import CausalMemoryTap, assert_causal_no_leak


def _make_active_tap(
    dim: int = 32,
    num_heads: int = 4,
    num_terminals: int = 4,
    slots_per_terminal: int = 2,
    attention_backend: str = "ra",
    seed: int = 11,
) -> CausalMemoryTap:
    torch.manual_seed(seed)
    tap = CausalMemoryTap(
        dim=dim,
        num_heads=num_heads,
        max_l1=2,
        max_l2=4,
        num_terminals=num_terminals,
        slots_per_terminal=slots_per_terminal,
        memory_dropout=0.0,
        attention_backend=attention_backend,  # type: ignore[arg-type]
    ).eval()
    with torch.no_grad():
        torch.nn.init.normal_(tap.fuse_proj.weight, mean=0.0, std=0.1)
    return tap


class TestCausalMemoryTapV2:
    def test_zero_init_identity_and_parameter_scaling(self) -> None:
        torch.manual_seed(0)
        tap = CausalMemoryTap(dim=32, num_heads=4, num_terminals=4, slots_per_terminal=2, memory_dropout=0.0).eval()
        assert tuple(tap.fuse_proj.weight.shape) == (32, 32)
        assert torch.all(tap.fuse_proj.weight == 0.0)

        x = torch.randn(2, 6, 32, requires_grad=True)
        past = torch.randn(2, 5, 32, requires_grad=True)
        out = tap(x, past)
        assert torch.equal(out, x)

        out.sum().backward()
        assert x.grad is not None and torch.all(x.grad == 1.0)
        assert tap.fuse_proj.weight.grad is not None
        assert tap.fuse_proj.weight.grad.abs().max().item() > 0.0

        # Readout projection size stays O(D^2), independent of total slot count M.
        tap_more_slots = CausalMemoryTap(dim=32, num_heads=4, num_terminals=8, slots_per_terminal=4, memory_dropout=0.0)
        assert tuple(tap_more_slots.fuse_proj.weight.shape) == (32, 32)

    def test_per_token_cross_attention_varies_across_tokens(self) -> None:
        tap = _make_active_tap(dim=32, num_heads=4, attention_backend="ra", seed=2)
        torch.manual_seed(3)
        x = torch.randn(2, 6, 32)
        past = torch.randn(2, 5, 32)
        delta = tap(x, past) - x
        # Different tokens must attend differently to past slots (no single-vector broadcast).
        token_spread = (delta[:, 0, :] - delta[:, 1, :]).abs().max().item()
        assert token_spread > 1e-4

    @pytest.mark.parametrize("backend", ["ra", "sdpa", "auto"])
    def test_causal_no_leak_across_backends(self, backend: str) -> None:
        tap = _make_active_tap(dim=32, num_heads=4, attention_backend=backend, seed=5)
        torch.manual_seed(6)
        x = torch.randn(2, 8, 32)
        past = torch.randn(2, 5, 32)
        cached = tap.memory.encode_keys(past)
        cont = torch.tensor([True, False], dtype=torch.bool)

        assert assert_causal_no_leak(lambda inp: tap(inp, past), x, atol=0.0) == 0.0
        assert assert_causal_no_leak(lambda inp: tap(inp, past, cached_keys=cached), x, atol=0.0) == 0.0
        assert assert_causal_no_leak(lambda inp: tap(inp, past, is_continuation=cont), x, atol=0.0) == 0.0

        out_plain = tap(x, past)
        out_cached = tap(x, past, cached_keys=cached)
        assert torch.equal(out_plain, out_cached)

    def test_is_continuation_per_lane_gating_and_gradients(self) -> None:
        tap = _make_active_tap(dim=32, num_heads=4, attention_backend="ra", seed=7)
        torch.manual_seed(8)
        x = torch.randn(2, 6, 32, requires_grad=True)
        past = torch.randn(2, 5, 32)
        # Simulate a cold-start lane with zeroed past buffer alongside a continuing lane.
        past[1].zero_()
        past.requires_grad_(True)

        cont_torch = torch.tensor([True, False], dtype=torch.bool)
        out = tap(x, past, is_continuation=cont_torch)

        assert not torch.allclose(out[0], x[0])
        assert torch.equal(out[1], x[1])

        loss = (out * torch.linspace(0.5, 1.5, out.numel()).view_as(out)).sum()
        loss.backward()
        assert x.grad is not None and torch.isfinite(x.grad).all()
        assert past.grad is not None and torch.isfinite(past.grad).all()
        assert past.grad[0].abs().max().item() > 0.0
        assert torch.all(past.grad[1] == 0.0)

        # NumPy bool array (matching TokenBatch.is_continuation) and Python list[bool] match torch.bool.
        with torch.no_grad():
            out_ref = tap(x.detach(), past.detach(), is_continuation=cont_torch)
            out_np = tap(x.detach(), past.detach(), is_continuation=np.array([True, False], dtype=np.bool_))
            out_list = tap(x.detach(), past.detach(), is_continuation=[True, False])
            assert torch.equal(out_np, out_ref)
            assert torch.equal(out_list, out_ref)
            assert torch.allclose(out_ref, out.detach(), atol=1e-6, rtol=1e-6)

            # All-False returns x unchanged; all-True matches is_continuation=None.
            out_none_cont = tap(x.detach(), past.detach(), is_continuation=torch.tensor([False, False]))
            assert torch.equal(out_none_cont, x.detach())

            out_all_cont = tap(x.detach(), past.detach(), is_continuation=torch.tensor([True, True]))
            out_default = tap(x.detach(), past.detach())
            assert torch.equal(out_all_cont, out_default)

    def test_validation_errors(self) -> None:
        tap = _make_active_tap(dim=32, num_heads=4, attention_backend="ra")
        x = torch.randn(2, 6, 32)
        past = torch.randn(2, 4, 32)

        with pytest.raises(ValueError, match="dim"):
            CausalMemoryTap(dim=30, num_heads=4)
        with pytest.raises(ValueError, match="num_terminals"):
            CausalMemoryTap(dim=32, num_heads=4, num_terminals=0)
        with pytest.raises(TypeError, match="attention_fn"):
            CausalMemoryTap(dim=32, num_heads=4, attention_fn="not_callable")  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="x must have shape"):
            tap(torch.randn(2, 32), past)
        with pytest.raises(ValueError, match="past_chunks must have shape"):
            tap(x, torch.randn(3, 4, 32))
        with pytest.raises(ValueError, match="alias"):
            tap(x, x)
        for bad_keys in (
            torch.randn(1, 4, 4, 8),
            torch.randn(4, 4, 8),
            torch.randn(3, 4, 4, 8),
        ):
            with pytest.raises(ValueError, match="cached_keys must have shape"):
                tap(x, past, cached_keys=bad_keys, is_continuation=torch.tensor([True, False]))

        # Invalid is_continuation must fail even when past_chunks is None.
        for bad_mask in (
            torch.tensor([1, 0], dtype=torch.int64),
            torch.tensor([1.0, 0.0], dtype=torch.float32),
            torch.tensor([[True], [False]], dtype=torch.bool),
            torch.tensor([True, False, True], dtype=torch.bool),
            np.array([1, 0], dtype=np.int32),
            [1, 0],
        ):
            with pytest.raises(ValueError, match="is_continuation"):
                tap(x, None, is_continuation=bad_mask)

        # Empty sequences pass through unchanged.
        empty_x = torch.empty(2, 0, 32)
        assert torch.equal(tap(empty_x, past), empty_x)
        assert torch.equal(tap(x, torch.empty(2, 0, 32)), x)

    def test_low_precision_and_float64_gradcheck(self) -> None:
        for dtype in (torch.bfloat16, torch.float16):
            tap_lp = _make_active_tap(dim=32, num_heads=4, attention_backend="ra", seed=13).to(dtype=dtype)
            x_lp = torch.randn(2, 5, 32, dtype=dtype, requires_grad=True)
            past_lp = torch.randn(2, 4, 32, dtype=dtype, requires_grad=True)
            out_lp = tap_lp(x_lp, past_lp, is_continuation=torch.tensor([True, False]))
            assert out_lp.dtype == dtype and torch.isfinite(out_lp).all()
            out_lp.float().sum().backward()
            assert x_lp.grad is not None and torch.isfinite(x_lp.grad).all()
            assert past_lp.grad is not None and torch.isfinite(past_lp.grad).all()

        tap_f64 = _make_active_tap(
            dim=8, num_heads=2, num_terminals=2, slots_per_terminal=2, attention_backend="ra", seed=17
        ).double()
        x_f64 = torch.randn(2, 3, 8, dtype=torch.float64, requires_grad=True)
        past_f64 = torch.randn(2, 3, 8, dtype=torch.float64, requires_grad=True)
        cont = torch.tensor([True, False], dtype=torch.bool)
        assert torch.autograd.gradcheck(
            lambda x_, p_: tap_f64(x_, p_, is_continuation=cont),
            (x_f64, past_f64),
            eps=1e-6,
            atol=1e-4,
        )

    def test_torch_compile_fullgraph_parity(self) -> None:
        tap = _make_active_tap(dim=32, num_heads=4, attention_backend="ra", seed=19)
        compiled = torch.compile(tap, backend="eager", fullgraph=True)
        x = torch.randn(2, 6, 32)
        past = torch.randn(2, 4, 32)
        for cont in (
            torch.tensor([True, False], dtype=torch.bool),
            torch.tensor([False, False], dtype=torch.bool),
            None,
        ):
            ref = tap(x, past, is_continuation=cont)
            got = compiled(x, past, is_continuation=cont)
            assert torch.allclose(got, ref, atol=1e-6, rtol=1e-5)

    def test_all_false_training_participates_all_params_for_ddp(self) -> None:
        tap = _make_active_tap(dim=32, num_heads=4, attention_backend="ra", seed=29).train()
        x = torch.randn(2, 5, 32, requires_grad=True)
        past = torch.randn(2, 4, 32, requires_grad=True)
        cont = torch.tensor([False, False], dtype=torch.bool)
        out = tap(x, past, is_continuation=cont)
        assert torch.equal(out, x)
        out.sum().backward()
        for name, param in tap.named_parameters():
            assert param.grad is not None, f"Parameter {name} missing grad on all-False mask (DDP deadlock risk)."
            assert torch.all(param.grad == 0.0), f"Parameter {name} received non-zero grad on all-False mask."
        assert x.grad is not None and torch.all(x.grad == 1.0)
        assert past.grad is not None and torch.all(past.grad == 0.0)

    def test_inactive_lane_nan_in_past_does_not_poison_gradients(self) -> None:
        tap = _make_active_tap(dim=32, num_heads=4, attention_backend="ra", seed=31).train()
        torch.manual_seed(32)
        x = torch.randn(2, 6, 32, requires_grad=True)
        past = torch.randn(2, 5, 32)
        past[1].fill_(float("nan"))
        past.requires_grad_(True)

        cont = torch.tensor([True, False], dtype=torch.bool)
        out = tap(x, past, is_continuation=cont)
        assert torch.isfinite(out).all()
        assert torch.equal(out[1], x[1])

        out.sum().backward()
        assert x.grad is not None and torch.isfinite(x.grad).all()
        assert past.grad is not None and torch.isfinite(past.grad).all()
        assert torch.all(past.grad[1] == 0.0)
        for name, param in tap.named_parameters():
            assert param.grad is not None and torch.isfinite(param.grad).all(), f"Non-finite grad on {name}"

        # Cached keys with NaN on an inactive lane also leave forward and gradients finite.
        tap.zero_grad(set_to_none=True)
        x2 = torch.randn(2, 6, 32, requires_grad=True)
        with torch.no_grad():
            cached_keys = tap.memory.encode_keys(torch.where(cont.view(2, 1, 1), past.detach(), torch.zeros_like(past)))
            cached_keys[1].fill_(float("nan"))
        out2 = tap(x2, past.detach(), cached_keys=cached_keys, is_continuation=cont)
        assert torch.isfinite(out2).all() and torch.equal(out2[1], x2[1])
        out2.sum().backward()
        assert x2.grad is not None and torch.isfinite(x2.grad).all()
        for name, param in tap.named_parameters():
            if param.grad is not None:
                assert torch.isfinite(param.grad).all(), f"Non-finite grad on {name} with cached_keys"

    def test_meta_device_and_empty_batch(self) -> None:
        tap_meta = CausalMemoryTap(dim=32, num_heads=4, memory_dropout=0.0).to("meta")
        x_meta = torch.empty(2, 6, 32, device="meta")
        past_meta = torch.empty(2, 4, 32, device="meta")
        cont_meta = torch.empty(2, dtype=torch.bool, device="meta")
        out_meta = tap_meta(x_meta, past_meta, is_continuation=cont_meta)
        assert out_meta.device.type == "meta" and tuple(out_meta.shape) == (2, 6, 32)

        tap = _make_active_tap(dim=32, num_heads=4, attention_backend="ra", seed=37)
        x_empty = torch.empty(0, 6, 32)
        past_empty = torch.empty(0, 4, 32)
        assert torch.equal(tap(x_empty, past_empty, is_continuation=[]), x_empty)
        assert torch.equal(tap(x_empty, past_empty, is_continuation=np.array([], dtype=np.bool_)), x_empty)
        assert torch.equal(tap(x_empty, past_empty, is_continuation=torch.empty(0, dtype=torch.bool)), x_empty)

    def test_sequence_packer_continue_mode_integration(self) -> None:
        # Lane 0 receives a long document spanning two chunks; lane 1 receives short docs.
        docs = [
            list(range(10, 36)),
            list(range(100, 108)),
            list(range(200, 208)),
        ]
        packer = SequencePacker(
            batch_size=2,
            seq_len=12,
            mode="continue",
            pad_token_id=0,
            cont_token_id=2,
        )
        for doc in docs:
            packer.add_document(doc)
        batches = packer.pop_ready_batches() + packer.flush()
        assert len(batches) >= 2
        assert not bool(batches[0].is_continuation.any())
        assert bool(batches[1].is_continuation.any())

        tap = _make_active_tap(dim=32, num_heads=4, attention_backend="ra", seed=23)
        emb = torch.nn.Embedding(256, 32)
        with torch.no_grad():
            h0 = emb(batches[0].input_ids.to(torch.int64))
            out0 = tap(h0, None, is_continuation=batches[0].is_continuation)
            assert torch.equal(out0, h0)

            past_summary = h0[:, -4:, :].contiguous()
            h1 = emb(batches[1].input_ids.to(torch.int64))
            out1 = tap(h1, past_summary, is_continuation=batches[1].is_continuation)
            for lane, is_cont in enumerate(batches[1].is_continuation.tolist()):
                if is_cont:
                    assert not torch.allclose(out1[lane], h1[lane])
                else:
                    assert torch.equal(out1[lane], h1[lane])
