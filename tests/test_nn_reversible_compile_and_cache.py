from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT_PYTHON = Path(__file__).resolve().parents[1] / "python"
if str(ROOT_PYTHON) not in sys.path:
    if any((ROOT_PYTHON / "luminamoon" / "optimizer").glob("_luminamoon_optimizer_rs*")):
        sys.path.insert(0, str(ROOT_PYTHON))
    else:
        sys.path.append(str(ROOT_PYTHON))

torch = pytest.importorskip("torch")
import torch.nn as nn
import torch.nn.functional as F

import luminamoon.nn as lnn
from luminamoon.nn import (
    DistanceDecayBias,
    LatentKVAttention,
    OrthogonalHub,
    QRoPE,
    ReversibleDKDBlock,
)


def test_selective_reversible_dkd_stack_and_compile_state_dict() -> None:
    from luminamoon.nn import RaMoE, ReversibleDKDStack, resolve_selective_reversible

    assert [resolve_selective_reversible(i, 8, selective_type="every", every=3) for i in range(8)] == [
        True, False, False, True, False, False, True, False
    ]
    assert [resolve_selective_reversible(i, 6, selective_type="even") for i in range(6)] == [
        True, False, True, False, True, False
    ]
    assert [resolve_selective_reversible(i, 6, selective_type="odd") for i in range(6)] == [
        False, True, False, True, False, True
    ]
    assert [resolve_selective_reversible(i, 6, selective_type="first_half") for i in range(6)] == [
        True, True, True, False, False, False
    ]
    assert [resolve_selective_reversible(i, 6, selective_type="second_half") for i in range(6)] == [
        False, False, False, True, True, True
    ]
    assert [resolve_selective_reversible(i, 5, selective_type="indices", selective_indices=[1, 4]) for i in range(5)] == [
        False, True, False, False, True
    ]
    assert resolve_selective_reversible(0, 4, selective_type="all") is True
    assert resolve_selective_reversible(0, 4, reversible=False, selective_type="none") is False

    with pytest.raises(ValueError, match="every must be > 0"):
        resolve_selective_reversible(0, 4, selective_type="every", every=0)
    with pytest.raises(ValueError, match="layer_idx must be"):
        resolve_selective_reversible(None, 4, selective_type="every", every=2)
    with pytest.raises(ValueError, match="selective_type must be one of"):
        resolve_selective_reversible(0, 4, selective_type="invalid")  # type: ignore[arg-type]

    torch.manual_seed(99)
    stack_sel = ReversibleDKDStack(
        num_layers=6,
        dim=32,
        num_heads=4,
        hub_size=2,
        selective_type="every",
        every=2,
        bias_mode="linear",
        drift_ffn_fn=lambda i: (
            RaMoE(16, 24, 16, num_experts=2, top_k=1, return_aux_loss=False) if (i + 1) % 3 == 0 else None
        ),
    )
    assert stack_sel.reversible_layer_indices == (0, 2, 4)

    stack_dense = ReversibleDKDStack(
        num_layers=6,
        dim=32,
        num_heads=4,
        hub_size=2,
        reversible=False,
        bias_mode="linear",
        drift_ffn_fn=lambda i: (
            RaMoE(16, 24, 16, num_experts=2, top_k=1, return_aux_loss=False) if (i + 1) % 3 == 0 else None
        ),
    )
    stack_dense.load_state_dict(stack_sel.state_dict())

    q_a = torch.randn(2, 10, 16, requires_grad=True)
    p_a = torch.randn(2, 10, 16, requires_grad=True)
    q_b = q_a.detach().clone().requires_grad_(True)
    p_b = p_a.detach().clone().requires_grad_(True)

    oq_a, op_a, _ = stack_sel(q_a, p_a)
    (oq_a.square().mean() + op_a.square().mean()).backward()
    oq_b, op_b, _ = stack_dense(q_b, p_b)
    (oq_b.square().mean() + op_b.square().mean()).backward()

    assert (oq_a - oq_b).abs().max().item() < 1e-5
    assert (op_a - op_b).abs().max().item() < 1e-5
    assert (q_a.grad - q_b.grad).abs().max().item() < 1e-4
    assert (p_a.grad - p_b.grad).abs().max().item() < 1e-4

    # In-place compilation preserves state_dict keys and numerical outputs.
    stack_compiled = ReversibleDKDStack(
        num_layers=4,
        dim=32,
        num_heads=4,
        hub_size=2,
        selective_type="every",
        every=2,
        compile_blocks=True,
        compile_kwargs={"backend": "eager"},
        bias_mode="linear",
    )
    stack_ref = ReversibleDKDStack(
        num_layers=4,
        dim=32,
        num_heads=4,
        hub_size=2,
        selective_type="every",
        every=2,
        compile_blocks=False,
        bias_mode="linear",
    )
    assert list(stack_compiled.state_dict().keys()) == list(stack_ref.state_dict().keys())
    stack_compiled.load_state_dict(stack_ref.state_dict())
    q_c = torch.randn(2, 8, 16, requires_grad=True)
    p_c = torch.randn(2, 8, 16, requires_grad=True)
    q_r = q_c.detach().clone().requires_grad_(True)
    p_r = p_c.detach().clone().requires_grad_(True)
    oqc, opc, _ = stack_compiled(q_c, p_c)
    (oqc.square().mean() + opc.square().mean()).backward()
    oqr, opr, _ = stack_ref(q_r, p_r)
    (oqr.square().mean() + opr.square().mean()).backward()
    assert (oqc - oqr).abs().max().item() < 1e-5
    assert (q_c.grad - q_r.grad).abs().max().item() < 1e-4


def test_compiled_ra_attention_bias_custom_op_parity() -> None:
    from luminamoon.nn._custom_ops import _HAS_CUSTOM_OP, compiled_ra_attention_bias
    from luminamoon.nn.attention import ra_attention

    if not _HAS_CUSTOM_OP:
        pytest.skip("torch.library.custom_op unavailable")

    torch.manual_seed(55)
    q = torch.randn(2, 4, 16, 16, requires_grad=True)
    k = torch.randn(2, 4, 16, 16, requires_grad=True)
    v = torch.randn(2, 4, 16, 16, requires_grad=True)
    db = DistanceDecayBias(num_heads=4, hub_size=2, mode="linear")
    lat = LatentKVAttention(dim=64, num_heads=4, hub_size=2, bias_mode="linear")
    scale = 0.25

    causal = lat._build_causal_mask(16, 16, q.device, q.dtype, True, False)
    decay = db(16, 16, q.device, q.dtype, is_dense_with_hub=True, has_past_kv=False)
    ref = ra_attention(q, k, v, attn_mask=(causal + decay), is_causal=False, scale=scale)
    g = torch.randn_like(ref)
    dq_r, dk_r, dv_r = torch.autograd.grad(ref, (q, k, v), g)

    slopes = db.slopes.reshape(-1)
    hpen = db.hub_penalty.reshape(-1)

    def _fn(qq, kk, vv):
        return compiled_ra_attention_bias(
            qq,
            kk,
            vv,
            bias_slopes=slopes,
            hub_penalty=hpen,
            bias_mode="linear",
            hub_size=2,
            q_offset=0,
            check_hub_q=True,
            is_causal=True,
            sm_scale=scale,
            ra_scale=0.0625,
        )

    compiled_fn = torch.compile(_fn, backend="eager", fullgraph=True)
    out = compiled_fn(q, k, v)
    dq_c, dk_c, dv_c = torch.autograd.grad(out, (q, k, v), g)
    assert (out - ref).abs().max().item() < 1e-5
    assert (dq_c - dq_r).abs().max().item() < 1e-4
    assert (dk_c - dk_r).abs().max().item() < 1e-4
    assert (dv_c - dv_r).abs().max().item() < 1e-4


def test_reversible_autocast_rng_kv_and_hub_cache_edge_cases() -> None:
    from luminamoon.nn import RaAttention, ReversibleDKDStack
    from luminamoon.nn._attention_dispatch import dispatch_attention

    # 1. ReversibleDKDBlock under CPU bfloat16 autocast matches non-reversible without dtype crash.
    torch.manual_seed(11)
    lin = torch.nn.Linear(16, 16)
    blk_r = ReversibleDKDBlock(dim=32, num_heads=4, hub_size=2, reversible=True, bias_mode="linear")
    blk_s = ReversibleDKDBlock(dim=32, num_heads=4, hub_size=2, reversible=False, bias_mode="linear")
    blk_s.load_state_dict(blk_r.state_dict())
    x = torch.randn(2, 8, 16)
    with torch.amp.autocast("cpu", dtype=torch.bfloat16):
        q1 = lin(x).detach().requires_grad_(True)
        p1 = lin(x).detach().requires_grad_(True)
        oq1, op1, _ = blk_r(q1, p1)
        loss1 = oq1.float().square().mean() + op1.float().square().mean()
    loss1.backward()

    with torch.amp.autocast("cpu", dtype=torch.bfloat16):
        q2 = q1.detach().clone().requires_grad_(True)
        p2 = p1.detach().clone().requires_grad_(True)
        oq2, op2, _ = blk_s(q2, p2)
        loss2 = oq2.float().square().mean() + op2.float().square().mean()
    loss2.backward()
    assert q1.grad is not None and q2.grad is not None
    assert (q1.grad.float() - q2.grad.float()).abs().max().item() < 1e-3
    assert (p1.grad.float() - p2.grad.float()).abs().max().item() < 1e-3

    # 2. Stochastic kick_attn (dropout) stays consistent across reversible forward/backward recompute.
    torch.manual_seed(21)
    blk_dr = ReversibleDKDBlock(
        dim=32, num_heads=4, reversible=True, kick_attn=RaAttention(dim=16, num_heads=4, attn_drop=0.3)
    )
    blk_ds = ReversibleDKDBlock(
        dim=32, num_heads=4, reversible=False, kick_attn=RaAttention(dim=16, num_heads=4, attn_drop=0.3)
    )
    blk_ds.load_state_dict(blk_dr.state_dict())
    qa = torch.randn(2, 6, 16, requires_grad=True)
    pa = torch.randn(2, 6, 16, requires_grad=True)
    qb = qa.detach().clone().requires_grad_(True)
    pb = pa.detach().clone().requires_grad_(True)
    torch.manual_seed(777)
    oqa, opa, _ = blk_dr(qa, pa)
    (oqa.square().mean() + opa.square().mean()).backward()
    torch.manual_seed(777)
    oqb, opb, _ = blk_ds(qb, pb)
    (oqb.square().mean() + opb.square().mean()).backward()
    assert (qa.grad - qb.grad).abs().max().item() < 1e-4
    assert (pa.grad - pb.grad).abs().max().item() < 1e-4

    # 3. ReversibleDKDStack(..., return_past_kvs=True) populates KV caches during training.
    stk = ReversibleDKDStack(num_layers=2, dim=32, num_heads=4, selective_type="all")
    _, _, kvs = stk(torch.randn(1, 6, 16), torch.randn(1, 6, 16), return_past_kvs=True)
    assert kvs is not None and len(kvs) == 2 and all(kv is not None for kv in kvs)

    # 4. Constant custom drift_ffn (allow_unused None grad) does not crash reversible backward.
    class _ConstFFN(torch.nn.Module):
        def forward(self, z: torch.Tensor) -> torch.Tensor:
            return torch.ones_like(z)

    blk_c = ReversibleDKDBlock(dim=32, num_heads=4, reversible=True, drift_ffn=_ConstFFN())
    qc = torch.randn(1, 4, 16, requires_grad=True)
    pc = torch.randn(1, 4, 16, requires_grad=True)
    oqc, opc, _ = blk_c(qc, pc)
    (oqc.sum() + opc.sum()).backward()
    assert qc.grad is not None and pc.grad is not None

    # 5. OrthogonalHub invalidates cache on assign=True and preserves autograd in eval mode.
    hub = OrthogonalHub(hub_size=8, dim=16).eval()
    with torch.no_grad():
        q_before = hub.get_orthogonal_matrix().clone()
    new_sd = {
        k: (v + torch.triu(torch.ones_like(v), diagonal=1) * 0.5) if k == "weight_skew" else v.clone()
        for k, v in hub.state_dict().items()
    }
    hub.load_state_dict(new_sd, assign=True)
    with torch.no_grad():
        q_after = hub.get_orthogonal_matrix()
    assert (q_after - q_before).abs().max().item() > 1e-2

    hub.zero_grad(set_to_none=True)
    _ = hub(2)
    out2 = hub(2)
    out2.sum().backward()
    assert hub.weight_skew.grad is not None

    # 6. QRoPE._build_cache does not double _cached_len when req <= _cached_len, and flex rejects attn_mask.
    qr = QRoPE(head_dim=8, max_seq_len=32)
    qr._build_cache(16, device=torch.device("cpu"))
    assert qr._cached_len == 32

    with pytest.raises(ValueError, match="does not accept an explicit attn_mask"):
        dispatch_attention(
            "flex", None, torch.randn(1, 2, 4, 8), torch.randn(1, 2, 4, 8), torch.randn(1, 2, 4, 8),
            attn_mask=torch.zeros(1, 1, 4, 4), is_causal=False, scale=0.25,
        )


def test_whole_stack_compile_and_cudagraph_boundary_guard() -> None:
    from luminamoon.nn import RaMoE, ReversibleDKDStack
    from luminamoon.nn._reversible_ops import _is_cudagraph_compile_mode

    assert _is_cudagraph_compile_mode({"mode": "reduce-overhead"}) is True
    assert _is_cudagraph_compile_mode({"mode": "max-autotune"}) is True
    assert _is_cudagraph_compile_mode({"options": {"triton.cudagraphs": True}}) is True
    assert _is_cudagraph_compile_mode({"mode": "default"}) is False
    assert _is_cudagraph_compile_mode(None) is False

    torch.manual_seed(101)
    ref = ReversibleDKDStack(
        num_layers=4,
        dim=32,
        num_heads=4,
        hub_size=2,
        selective_type="none",
        reversible=False,
        compile_blocks=False,
        drift_ffn_fn=lambda i: RaMoE(16, 24, 16, num_experts=2, top_k=1, return_aux_loss=False) if i % 2 == 1 else None,
    )
    stk_whole = ReversibleDKDStack(
        num_layers=4,
        dim=32,
        num_heads=4,
        hub_size=2,
        selective_type="none",
        reversible=False,
        compile_blocks=True,
        compile_kwargs={"backend": "eager"},
        drift_ffn_fn=lambda i: RaMoE(16, 24, 16, num_experts=2, top_k=1, return_aux_loss=False) if i % 2 == 1 else None,
    )
    stk_whole.load_state_dict(ref.state_dict(), strict=True)
    assert stk_whole.whole_stack_compiled is True
    assert list(stk_whole.state_dict().keys()) == list(ref.state_dict().keys())

    # Multi-chunk forward (2 calls before 1 backward) must match the eager reference.
    q1, p1 = torch.randn(2, 8, 16, requires_grad=True), torch.randn(2, 8, 16, requires_grad=True)
    q2, p2 = torch.randn(2, 8, 16, requires_grad=True), torch.randn(2, 8, 16, requires_grad=True)
    oq1, op1, _ = stk_whole(q1, p1)
    oq2, op2, _ = stk_whole(q2, p2)
    (oq1.square().mean() + op1.square().mean() + oq2.square().mean() + op2.square().mean()).backward()

    q1r, p1r = q1.detach().clone().requires_grad_(True), p1.detach().clone().requires_grad_(True)
    q2r, p2r = q2.detach().clone().requires_grad_(True), p2.detach().clone().requires_grad_(True)
    rq1, rp1, _ = ref(q1r, p1r)
    rq2, rp2, _ = ref(q2r, p2r)
    (rq1.square().mean() + rp1.square().mean() + rq2.square().mean() + rp2.square().mean()).backward()
    assert (oq1 - rq1).abs().max().item() < 1e-5
    assert (oq2 - rq2).abs().max().item() < 1e-5
    assert (q1.grad - q1r.grad).abs().max().item() < 1e-4

    # Selective reversible stack keeps whole_stack_compiled=False and respects CUDA Graph guard flag.
    stk_sel = ReversibleDKDStack(
        num_layers=4,
        dim=32,
        num_heads=4,
        selective_type="every",
        every=2,
        compile_blocks=True,
        compile_kwargs={"backend": "eager", "options": {"triton.cudagraphs": True}},
    )
    assert stk_sel.whole_stack_compiled is False
    assert stk_sel.layers[0]._use_cudagraph_guard is True
    assert stk_sel.layers[1]._use_cudagraph_guard is True
    qs, ps = torch.randn(1, 6, 16, requires_grad=True), torch.randn(1, 6, 16, requires_grad=True)
    oqs, ops, _ = stk_sel(qs, ps)
    (oqs.square().mean() + ops.square().mean()).backward()
    assert qs.grad is not None and ps.grad is not None


def test_ramoe_small_batch_decode_parity_and_fullgraph():
    """RaMoE M<=4 fast path matches reference routing (fwd/bwd), skips eval aux loss, and compiles fullgraph."""
    from luminamoon.nn import RaMoE

    torch.manual_seed(77)
    for expert_type in ("ra_swiglu", "ra_glu"):
        for use_bias in (False, True):
            moe = RaMoE(
                in_features=16,
                hidden_features=24,
                out_features=16,
                num_experts=4,
                top_k=2,
                num_shared_experts=1,
                expert_type=expert_type,
                bias=use_bias,
            )
            x = torch.randn(1, 3, 16, requires_grad=True)
            out = moe(x)
            out.square().mean().backward()
            assert x.grad is not None and moe.last_aux_loss is not None

            # Compare against explicit per-expert reference using identical router weights
            x_ref = x.detach().clone().requires_grad_(True)
            moe_ref = RaMoE(
                in_features=16,
                hidden_features=24,
                out_features=16,
                num_experts=4,
                top_k=2,
                num_shared_experts=1,
                expert_type=expert_type,
                bias=use_bias,
            )
            moe_ref.load_state_dict(moe.state_dict())
            x2 = x_ref.reshape(-1, 16)
            logits = moe_ref.router(x2)
            from luminamoon.nn import ra_softmax
            top_v, top_i = torch.topk(logits, k=2, dim=-1)
            top_w = ra_softmax(top_v, dim=-1, scale=moe_ref.ra_scale)
            ref_2d = torch.zeros_like(x2)
            for e_idx in range(4):
                w_e = torch.where(top_i == e_idx, top_w, torch.zeros_like(top_w)).sum(dim=-1, keepdim=True)
                ref_2d = ref_2d + moe_ref.eval_expert(e_idx, x2) * w_e
            for sh in moe_ref.shared_experts:
                ref_2d = ref_2d + sh(x2)
            ref_out = ref_2d.reshape_as(x_ref)
            ref_out.square().mean().backward()
            assert (out.detach() - ref_out.detach()).abs().max().item() < 1e-5
            assert (x.grad - x_ref.grad).abs().max().item() < 1e-4

    # Eval mode with return_aux_loss=False skips aux_loss computation; fullgraph compile succeeds.
    moe_eval = RaMoE(16, 24, 16, num_experts=4, top_k=2, num_shared_experts=1).eval()
    moe_eval.last_aux_loss = None
    x1 = torch.randn(1, 1, 16)
    with torch.no_grad():
        y_eager = moe_eval(x1)
    assert moe_eval.last_aux_loss is None

    compiled_moe = torch.compile(moe_eval, fullgraph=True, backend="eager")
    with torch.no_grad():
        y_comp = compiled_moe(x1)
    assert (y_eager - y_comp).abs().max().item() < 1e-6


def test_qrope_tensor_offset_and_static_kv_cache_parity():
    """QRoPE tensor offset and LatentKVAttention static KV-cache match dynamic KV-cache decode."""
    from luminamoon.nn import LatentKVAttention, QRoPE

    torch.manual_seed(99)
    qr = QRoPE(head_dim=16, max_seq_len=64)
    q_tok = torch.randn(2, 4, 1, 16)
    y_int = qr(q_tok, offset=11)
    y_ten = qr(q_tok, offset=torch.tensor([11], dtype=torch.long))
    assert (y_int - y_ten).abs().max().item() < 1e-6

    with pytest.raises(ValueError, match="Tensor offset"):
        qr(q_tok, offset=torch.tensor([1, 2], dtype=torch.long))

    attn = LatentKVAttention(
        dim=32, num_heads=4, kv_latent_dim=16, hub_size=0, bias_mode="none", cache_mode="kv", attention_backend="sdpa"
    ).eval()

    with pytest.raises(ValueError, match="cache_position"):
        attn(torch.randn(1, 1, 32), past_kv=None, cache_position=torch.tensor([0]))

    # Prefill 6 tokens, then decode 6 tokens comparing dynamic torch.cat cache vs pre-allocated static buffer
    max_len = 16
    x_pre = torch.randn(1, 6, 32)
    x_dec = [torch.randn(1, 1, 32) for _ in range(6)]
    with torch.no_grad():
        out_pre, dyn_kv = attn(x_pre, past_kv=None, is_dense_with_hub=False)
        k_buf = torch.zeros((1, 4, max_len, 8), dtype=x_pre.dtype)
        v_buf = torch.zeros((1, 4, max_len, 8), dtype=x_pre.dtype)
        k_buf[:, :, :6, :].copy_(dyn_kv[0])
        v_buf[:, :, :6, :].copy_(dyn_kv[1])
        mask = torch.zeros((1, 1, 1, max_len), dtype=torch.bool)
        mask[:, :, :, :6] = True

        for step, xt in enumerate(x_dec):
            pos = 6 + step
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

        # Confirm fullgraph torch.compile on static KV-cache decode step
        def _static_step(tok_x, pos_t, m_t):
            return attn(tok_x, past_kv=(k_buf, v_buf), is_dense_with_hub=False, cache_position=pos_t, attn_mask=m_t)[0]

        comp_step = torch.compile(_static_step, fullgraph=True, backend="eager")
        mask[:, :, :, 12] = True
        y_c = comp_step(torch.randn(1, 1, 32), torch.tensor([12], dtype=torch.long), mask)
        assert y_c.shape == (1, 1, 32)

    # Confirm OrthogonalHub compiles fullgraph=True in both eval and train modes
    from luminamoon.nn import OrthogonalHub
    hub = OrthogonalHub(hub_size=4, dim=32)
    hub_comp = torch.compile(hub, fullgraph=True, backend="eager")
    with torch.no_grad():
        hub.eval()
        assert hub_comp(2).shape == (2, 4, 32)
        hub.train()
        assert hub_comp(2).shape == (2, 4, 32)


def test_distance_decay_and_latent_kv_mask_caching():
    """Non-learnable DistanceDecayBias and LatentKVAttention cache masks, invalidate on mutation, and compile fullgraph."""
    from luminamoon.nn import DistanceDecayBias, LatentKVAttention

    torch.manual_seed(101)
    ddb = DistanceDecayBias(num_heads=4, hub_size=2, mode="linear", learnable=False)
    b1 = ddb(10, 10, torch.device("cpu"), torch.float32, is_dense_with_hub=True, has_past_kv=False)
    b2 = ddb(10, 10, torch.device("cpu"), torch.float32, is_dense_with_hub=True, has_past_kv=False)
    assert b1 is b2

    # In-place buffer update invalidates cached bias via version tracking
    ddb.raw_slopes.mul_(2.0)
    b3 = ddb(10, 10, torch.device("cpu"), torch.float32, is_dense_with_hub=True, has_past_kv=False)
    assert b3 is not b1

    # Learnable DistanceDecayBias bypasses caching so gradients flow into raw_slopes
    ddb_l = DistanceDecayBias(num_heads=4, hub_size=2, mode="rational", learnable=True)
    bl = ddb_l(8, 8, torch.device("cpu"), torch.float32)
    bl.sum().backward()
    assert ddb_l.raw_slopes.grad is not None and len(ddb_l._bias_cache) == 0

    # LatentKVAttention caches combined causal+decay mask in eager and still compiles fullgraph=True
    attn = LatentKVAttention(dim=32, num_heads=4, kv_latent_dim=16, hub_size=2, bias_mode="linear", attention_backend="sdpa").eval()
    x = torch.randn(2, 10, 32)
    with torch.no_grad():
        y1, _ = attn(x, is_dense_with_hub=True)
        assert len(attn._mask_cache) == 1
        y2, _ = attn(x, is_dense_with_hub=True)
        assert (y1 - y2).abs().max().item() == 0.0
        comp_attn = torch.compile(attn, fullgraph=True, backend="eager")
        yc, _ = comp_attn(x, is_dense_with_hub=True)
        assert (y1 - yc).abs().max().item() < 1e-5

    # Cached masks and biases created under inference_mode() must remain autograd-safe during backward passes
    attn_im = LatentKVAttention(dim=32, num_heads=4, kv_latent_dim=16, hub_size=2, bias_mode="linear", attention_backend="sdpa")
    x_prefill = torch.randn(2, 10, 32)
    x_step = torch.randn(2, 1, 32)
    with torch.inference_mode():
        _, kv_im = attn_im(x_prefill, is_dense_with_hub=True)
        attn_im(x_step, past_kv=kv_im, is_dense_with_hub=False)
    assert attn_im._mask_cache and all(not t.is_inference() for t in attn_im._mask_cache.values())
    assert attn_im.distance_bias is not None and attn_im.distance_bias._bias_cache
    assert all(not t.is_inference() for t in attn_im.distance_bias._bias_cache.values())

    attn_im.train()
    x_tr = torch.randn(2, 10, 32, requires_grad=True)
    y_tr, kv_tr = attn_im(x_tr, is_dense_with_hub=True)
    y_tr.square().mean().backward()
    assert x_tr.grad is not None

    x_tok = torch.randn(2, 1, 32, requires_grad=True)
    kv_det = kv_tr.detach()
    y_tok, _ = attn_im(x_tok, past_kv=kv_det, is_dense_with_hub=False)
    y_tok.square().mean().backward()
    assert x_tok.grad is not None


def test_stack_static_kv_cache_qrope_qk_and_hub_eval_cache():
    """ReversibleDKDStack forwards static KV-cache args, QRoPE.apply_qk matches separate calls, and OrthogonalHub caches eval basis safely."""
    from luminamoon.nn import OrthogonalHub, QRoPE, ReversibleDKDStack

    torch.manual_seed(202)
    # 1. QRoPE.apply_qk parity for tensor offsets (forward + backward)
    qr = QRoPE(head_dim=16, max_seq_len=64)
    q1 = torch.randn(2, 4, 6, 16, requires_grad=True)
    k1 = torch.randn(2, 4, 6, 16, requires_grad=True)
    q2 = q1.detach().clone().requires_grad_(True)
    k2 = k1.detach().clone().requires_grad_(True)
    pos = torch.arange(3, 9, dtype=torch.long)
    (qr(q1, offset=pos).square().mean() + qr(k1, offset=pos).square().mean()).backward()
    oq, ok = qr.apply_qk(q2, k2, offset=pos)
    (oq.square().mean() + ok.square().mean()).backward()
    assert (q1.grad - q2.grad).abs().max().item() == 0.0
    assert (k1.grad - k2.grad).abs().max().item() == 0.0

    # 2. ReversibleDKDStack static KV-cache decode parity + fullgraph torch.compile
    stack = ReversibleDKDStack(
        num_layers=2, dim=64, num_heads=4, hub_size=0, bias_mode="none", cache_mode="kv", attention_backend="sdpa"
    ).eval()
    q_pf = torch.randn(1, 5, 32)
    p_pf = torch.randn(1, 5, 32)
    max_len = 16
    with torch.no_grad():
        _, _, dyn_kvs = stack(q_pf, p_pf, is_dense_with_hub=False, return_past_kvs=True)
        assert dyn_kvs is not None
        static_kvs = []
        for k_p, v_p in dyn_kvs:
            kb = torch.zeros(1, 4, max_len, 8)
            vb = torch.zeros(1, 4, max_len, 8)
            kb[:, :, :5, :] = k_p
            vb[:, :, :5, :] = v_p
            static_kvs.append((kb, vb))
        mask = torch.zeros(1, 1, 1, max_len, dtype=torch.bool)
        mask[:, :, :, :5] = True

        for step in range(3):
            qt = torch.randn(1, 1, 32)
            pt = torch.randn(1, 1, 32)
            pos_idx = 5 + step
            dq, dp, dyn_kvs = stack(qt, pt, past_kvs=dyn_kvs, is_dense_with_hub=False)
            mask[:, :, :, pos_idx] = True
            sq, sp, static_kvs = stack(
                qt,
                pt,
                past_kvs=static_kvs,
                is_dense_with_hub=False,
                cache_position=torch.tensor([pos_idx], dtype=torch.long),
                attn_mask=mask,
            )
            assert (dq - sq).abs().max().item() < 1e-5
            assert (dp - sp).abs().max().item() < 1e-5

        def _stack_step(tq, tp, pos_t, m_t):
            return stack(tq, tp, past_kvs=static_kvs, is_dense_with_hub=False, cache_position=pos_t, attn_mask=m_t)[0]

        comp_stack = torch.compile(_stack_step, fullgraph=True, backend="eager")
        mask[:, :, :, 8] = True
        cq = comp_stack(torch.randn(1, 1, 32), torch.randn(1, 1, 32), torch.tensor([8], dtype=torch.long), mask)
        assert cq.shape == (1, 1, 32)

    # 3. OrthogonalHub eval basis cache, invalidation on mutation, and inference_mode -> train backward safety
    hub = OrthogonalHub(hub_size=6, dim=32).eval()
    with torch.inference_mode():
        h1 = hub(4)
        assert hub._cached_basis_entry is not None
        assert not hub._cached_basis_entry[0].is_inference()
        h2 = hub(4)
        assert (h1 - h2).abs().max().item() == 0.0
    with torch.no_grad():
        hub.hub_basis.add_(0.5)
        h3 = hub(4)
        assert (h3 - h1).abs().max().item() > 1e-2

    hub.train()
    out_tr = hub(4)
    out_tr.square().mean().backward()
    assert hub.weight_skew.grad is not None and hub.hub_basis.grad is not None and hub.norm.weight.grad is not None
