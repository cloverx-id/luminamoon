from __future__ import annotations

import pytest

from luminamoon.nn.kernels._attn_schedule import ATTN_LPT_SWIZZLE_TILES, swizzle_gqa_lpt_pid_py


def test_swizzle_gqa_lpt_pid_bijection_lpt_and_locality() -> None:
    with pytest.raises(ValueError, match="positive"):
        swizzle_gqa_lpt_pid_py(0, 0, 0, 4, 1, reverse_tile=True)
    with pytest.raises(ValueError, match="divisible"):
        swizzle_gqa_lpt_pid_py(0, 0, 6, 4, 4, reverse_tile=True)
    with pytest.raises(ValueError, match="out of grid bounds"):
        swizzle_gqa_lpt_pid_py(4, 0, 4, 4, 2, reverse_tile=False)

    # Full-grid bijection check across tested MHA/GQA shapes, odd/even tile counts, and both directions.
    for b in (1, 2, 3):
        for h_kv in (1, 2, 4):
            for group_size in (1, 2, 4, 8):
                num_pid_0 = b * h_kv * group_size
                for num_pid_1 in (1, 2, 3, 4, 5, 7, 8, 11):
                    for swizzle_tiles in (1, 2, ATTN_LPT_SWIZZLE_TILES):
                        for reverse_tile in (False, True):
                            seen = set()
                            seq = []
                            for pid_1 in range(num_pid_1):
                                for pid_0 in range(num_pid_0):
                                    pair = swizzle_gqa_lpt_pid_py(
                                        pid_0,
                                        pid_1,
                                        num_pid_0,
                                        num_pid_1,
                                        group_size,
                                        reverse_tile=reverse_tile,
                                        swizzle_tiles=swizzle_tiles,
                                    )
                                    bh_q, tile_idx = pair
                                    assert 0 <= bh_q < num_pid_0
                                    assert 0 <= tile_idx < num_pid_1
                                    seen.add(pair)
                                    seq.append(pair)
                            assert len(seen) == num_pid_0 * num_pid_1

                            # First super-tile must schedule longest causal tiles first when reverse_tile=True.
                            first_group_tiles = {
                                t for _, t in seq[: num_pid_0 * min(swizzle_tiles, num_pid_1)]
                            }
                            if reverse_tile:
                                expected_first = set(
                                    range(num_pid_1 - min(swizzle_tiles, num_pid_1), num_pid_1)
                                )
                            else:
                                expected_first = set(range(0, min(swizzle_tiles, num_pid_1)))
                            assert first_group_tiles == expected_first

                            # Within the first super-tile, contiguous CTAs share the same kv_id.
                            kv_block = group_size * min(swizzle_tiles, num_pid_1)
                            for kv_id in range(b * h_kv):
                                chunk = seq[kv_id * kv_block : (kv_id + 1) * kv_block]
                                assert {bh // group_size for bh, _ in chunk} == {kv_id}


def test_flash_ra_attn_swizzle_ptx_compilation() -> None:
    from luminamoon.nn.kernels._base import HAS_FDIV_APPROX, HAS_TRITON

    if not HAS_TRITON:
        pytest.skip("Triton is not installed in this environment")

    from triton.backends.compiler import GPUTarget
    from triton.compiler import ASTSource, compile as tc

    from luminamoon.nn.kernels.attention_bwd import (
        _flash_ra_attn_bwd_dkdv_kernel,
        _flash_ra_attn_bwd_dq_kernel,
    )
    from luminamoon.nn.kernels.attention_fwd import _flash_ra_attn_fwd_kernel

    target = GPUTarget("cuda", 89, 32)

    fwd_sig = {
        "q_ptr": "*bf16",
        "k_ptr": "*bf16",
        "v_ptr": "*bf16",
        "out_ptr": "*bf16",
        "m_ptr": "*fp32",
        "l_ptr": "*fp32",
        "m_idx_ptr": "*i32",
        "doc_ids_ptr": "*i32",
        "bias_slopes_ptr": "*fp32",
        "hub_penalty_ptr": "*fp32",
        "block_mask_ptr": "*u8",
        "stride_qb": "i64",
        "stride_qh": "i64",
        "stride_qn": "i64",
        "stride_kb": "i64",
        "stride_kh": "i64",
        "stride_kn": "i64",
        "stride_vb": "i64",
        "stride_vh": "i64",
        "stride_vn": "i64",
        "stride_ob": "i64",
        "stride_oh": "i64",
        "stride_on": "i64",
        "stride_db": "i64",
        "H_Q": "i32",
        "N_Q": "i32",
        "N_K": "i32",
        "hub_size": "i32",
        "q_offset": "i32",
        "n_q_blk": "i32",
        "n_k_blk": "i32",
        "N_Q_BUCKET": "i32",
        "N_K_BUCKET": "i32",
    }
    fwd_ce = {
        "sm_scale": 0.125,
        "ra_scale": 0.0625,
        "IS_CAUSAL": True,
        "HAS_DOC_IDS": False,
        "HAS_DECAY_BIAS": False,
        "HAS_HUB": False,
        "BIAS_IS_RATIONAL": False,
        "CHECK_HUB_Q": False,
        "RECORD_BLOCK_MASK": False,
        "SAVE_STATS": True,
        "HEAD_DIM": 64,
        "BLOCK_D": 64,
        "EVEN_D": True,
        "GROUP_SIZE": 4,
        "USE_APPROX_DIV": HAS_FDIV_APPROX,
        "BLOCK_M": 64,
        "BLOCK_N": 64,
    }
    c_fwd = tc(ASTSource(fn=_flash_ra_attn_fwd_kernel.fn, signature=fwd_sig, constexprs=fwd_ce), target=target, options={"enable_fp_fusion": True})
    assert len(c_fwd.asm["ptx"]) > 400

    dq_sig = {
        "q_ptr": "*bf16",
        "k_ptr": "*bf16",
        "v_ptr": "*bf16",
        "do_ptr": "*bf16",
        "dq_ptr": "*bf16",
        "m_ptr": "*fp32",
        "l_ptr": "*fp32",
        "m_idx_ptr": "*i32",
        "d_ptr": "*fp32",
        "c_ptr": "*fp32",
        "doc_ids_ptr": "*i32",
        "bias_slopes_ptr": "*fp32",
        "hub_penalty_ptr": "*fp32",
        "block_mask_ptr": "*u8",
        "stride_qb": "i64",
        "stride_qh": "i64",
        "stride_qn": "i64",
        "stride_kb": "i64",
        "stride_kh": "i64",
        "stride_kn": "i64",
        "stride_vb": "i64",
        "stride_vh": "i64",
        "stride_vn": "i64",
        "stride_dob": "i64",
        "stride_doh": "i64",
        "stride_don": "i64",
        "stride_db": "i64",
        "H_Q": "i32",
        "N_Q": "i32",
        "N_K": "i32",
        "hub_size": "i32",
        "q_offset": "i32",
        "n_q_blk": "i32",
        "n_k_blk": "i32",
        "N_Q_BUCKET": "i32",
        "N_K_BUCKET": "i32",
    }
    bwd_ce = {
        "sm_scale": 0.125,
        "ra_scale": 0.0625,
        "IS_CAUSAL": True,
        "HAS_DOC_IDS": False,
        "HAS_DECAY_BIAS": False,
        "HAS_HUB": False,
        "BIAS_IS_RATIONAL": False,
        "CHECK_HUB_Q": False,
        "USE_BLOCK_MASK": False,
        "HEAD_DIM": 64,
        "BLOCK_D": 64,
        "EVEN_D": True,
        "GROUP_SIZE": 4,
        "USE_APPROX_DIV": HAS_FDIV_APPROX,
        "BLOCK_M": 64,
        "BLOCK_N": 64,
    }
    c_dq = tc(ASTSource(fn=_flash_ra_attn_bwd_dq_kernel.fn, signature=dq_sig, constexprs=bwd_ce), target=target, options={"enable_fp_fusion": True})
    assert len(c_dq.asm["ptx"]) > 400

    dkdv_sig = dict(dq_sig)
    del dkdv_sig["dq_ptr"]
    dkdv_sig["dk_ptr"] = "*bf16"
    dkdv_sig["dv_ptr"] = "*bf16"
    # Match the parameter order of _flash_ra_attn_bwd_dkdv_kernel.
    dkdv_order = [
        "q_ptr", "k_ptr", "v_ptr", "do_ptr", "dk_ptr", "dv_ptr",
        "m_ptr", "l_ptr", "m_idx_ptr", "d_ptr", "c_ptr", "doc_ids_ptr",
        "bias_slopes_ptr", "hub_penalty_ptr", "block_mask_ptr",
        "stride_qb", "stride_qh", "stride_qn", "stride_kb", "stride_kh", "stride_kn",
        "stride_vb", "stride_vh", "stride_vn", "stride_dob", "stride_doh", "stride_don", "stride_db",
        "H_Q", "N_Q", "N_K", "hub_size", "q_offset", "n_q_blk", "n_k_blk", "N_Q_BUCKET", "N_K_BUCKET",
    ]
    dkdv_ordered = {k: dkdv_sig[k] for k in dkdv_order}
    c_dkdv = tc(ASTSource(fn=_flash_ra_attn_bwd_dkdv_kernel.fn, signature=dkdv_ordered, constexprs=bwd_ce), target=target, options={"enable_fp_fusion": True})
    assert len(c_dkdv.asm["ptx"]) > 400
