"""Fused Triton forward and backward kernel for QRoPE (Spin(4) double-quaternion rotation)."""

from __future__ import annotations

from collections import OrderedDict
from typing import TYPE_CHECKING, Any

from ._base import HAS_TRITON, _dev_idx, _int_spec, _launch_ck_direct, _ptr_aligned, _store_ck, tl, torch, triton

_QROPE_CK_CACHE: OrderedDict[tuple[Any, ...], Any] = OrderedDict()

if TYPE_CHECKING:
    _qrope_spin4_kernel: Any = None
    _qrope_spin4_qk_kernel: Any = None
    _qrope_spin4_contig_pow2_kernel: Any = None
    _qrope_spin4_shared_trig_pow2_kernel: Any = None
    _qrope_spin4_qk_contig_pow2_kernel: Any = None
elif HAS_TRITON:

    @triton.jit
    def _qrope_spin4_kernel(
        x_ptr,
        out_ptr,
        cos_l_ptr,
        sin_l_ptr,
        cos_r_ptr,
        sin_r_ptr,
        n_rows,
        heads,
        seq_len,
        num_quaternions,
        stride_xb,
        stride_xh,
        stride_xs,
        stride_out_row,
        stride_trig_b,
        stride_trig,
        SIGN: tl.constexpr,
        BLOCK_Q: tl.constexpr,
        ROWS_PER_CTA: tl.constexpr,
    ):
        pid = tl.program_id(axis=0)
        row_offs = pid * ROWS_PER_CTA + tl.arange(0, ROWS_PER_CTA)
        row_mask = row_offs < n_rows

        pos_idx = row_offs % seq_len
        bh_idx = row_offs // seq_len
        h_idx = bh_idx % heads
        b_idx = bh_idx // heads

        quat_offs = tl.arange(0, BLOCK_Q)
        q_mask = row_mask[:, None] & (quat_offs[None, :] < num_quaternions)

        trig_offs = (
            b_idx[:, None].to(tl.int64) * stride_trig_b
            + pos_idx[:, None].to(tl.int64) * stride_trig
            + quat_offs[None, :]
        )
        cl = tl.load(cos_l_ptr + trig_offs, mask=q_mask, other=1.0).to(tl.float32)
        sl = tl.load(sin_l_ptr + trig_offs, mask=q_mask, other=0.0).to(tl.float32) * SIGN
        cr = tl.load(cos_r_ptr + trig_offs, mask=q_mask, other=1.0).to(tl.float32)
        sr = tl.load(sin_r_ptr + trig_offs, mask=q_mask, other=0.0).to(tl.float32) * SIGN

        BLOCK_D: tl.constexpr = BLOCK_Q * 4
        d_offs = tl.arange(0, BLOCK_D)
        d_mask = row_mask[:, None] & (d_offs[None, :] < num_quaternions * 4)
        in_offs = (
            b_idx[:, None].to(tl.int64) * stride_xb
            + h_idx[:, None].to(tl.int64) * stride_xh
            + pos_idx[:, None].to(tl.int64) * stride_xs
            + d_offs[None, :]
        )
        # Coalesced 128-bit load and register de-interleave of [w, i, j, k] avoids stride-4 traffic.
        x_vec = tl.load(x_ptr + in_offs, mask=d_mask, other=0.0).to(tl.float32)
        even, odd = tl.split(tl.reshape(x_vec, (ROWS_PER_CTA, BLOCK_Q, 2, 2)))
        w, j = tl.split(even)
        i, k = tl.split(odd)

        # Left quaternion multiply: y = q_L * x with axis u_L = (1, 1, 1) / sqrt(3)
        yw = cl * w - sl * (i + j + k)
        yi = cl * i + sl * (w + k - j)
        yj = cl * j + sl * (w + i - k)
        yk = cl * k + sl * (w + j - i)

        # Right quaternion multiply: out = y * q_R with axis u_R = (1, -1, 0) / sqrt(2)
        ow = cr * yw - sr * (yi - yj)
        oi = cr * yi + sr * (yw + yk)
        oj = cr * yj + sr * (yk - yw)
        ok = cr * yk - sr * (yi + yj)

        out_vec = tl.reshape(tl.join(tl.join(ow, oj), tl.join(oi, ok)), (ROWS_PER_CTA, BLOCK_D))
        out_offs = row_offs[:, None].to(tl.int64) * stride_out_row + d_offs[None, :]
        tl.store(out_ptr + out_offs, out_vec, mask=d_mask)

    @triton.jit
    def _qrope_spin4_qk_kernel(
        q_ptr, k_ptr, oq_ptr, ok_ptr,
        cos_l_ptr, sin_l_ptr, cos_r_ptr, sin_r_ptr,
        n_rows_q, n_rows_k, heads_q, heads_k, seq_len, num_quaternions,
        sqb, sqh, sqs, skb, skh, sks,
        soq_row, sok_row, stride_trig_b, stride_trig,
        SIGN: tl.constexpr, BLOCK_Q: tl.constexpr, ROWS_PER_CTA: tl.constexpr,
    ):
        pid = tl.program_id(axis=0)
        q_ctas = tl.cdiv(n_rows_q, ROWS_PER_CTA)
        if pid >= q_ctas:
            row_offs = (pid - q_ctas) * ROWS_PER_CTA + tl.arange(0, ROWS_PER_CTA)
            row_mask = row_offs < n_rows_k
            pos_idx = row_offs % seq_len
            bh_idx = row_offs // seq_len
            h_idx = bh_idx % heads_k
            b_idx = bh_idx // heads_k
            in_ptr, out_ptr, sb, sh, ss, so = k_ptr, ok_ptr, skb, skh, sks, sok_row
        else:
            row_offs = pid * ROWS_PER_CTA + tl.arange(0, ROWS_PER_CTA)
            row_mask = row_offs < n_rows_q
            pos_idx = row_offs % seq_len
            bh_idx = row_offs // seq_len
            h_idx = bh_idx % heads_q
            b_idx = bh_idx // heads_q
            in_ptr, out_ptr, sb, sh, ss, so = q_ptr, oq_ptr, sqb, sqh, sqs, soq_row

        quat_offs = tl.arange(0, BLOCK_Q)
        q_mask = row_mask[:, None] & (quat_offs[None, :] < num_quaternions)
        trig_offs = (
            b_idx[:, None].to(tl.int64) * stride_trig_b
            + pos_idx[:, None].to(tl.int64) * stride_trig
            + quat_offs[None, :]
        )
        cl = tl.load(cos_l_ptr + trig_offs, mask=q_mask, other=1.0).to(tl.float32)
        sl = tl.load(sin_l_ptr + trig_offs, mask=q_mask, other=0.0).to(tl.float32) * SIGN
        cr = tl.load(cos_r_ptr + trig_offs, mask=q_mask, other=1.0).to(tl.float32)
        sr = tl.load(sin_r_ptr + trig_offs, mask=q_mask, other=0.0).to(tl.float32) * SIGN

        BLOCK_D: tl.constexpr = BLOCK_Q * 4
        d_offs = tl.arange(0, BLOCK_D)
        d_mask = row_mask[:, None] & (d_offs[None, :] < num_quaternions * 4)
        in_offs = (
            b_idx[:, None].to(tl.int64) * sb
            + h_idx[:, None].to(tl.int64) * sh
            + pos_idx[:, None].to(tl.int64) * ss
            + d_offs[None, :]
        )
        x_vec = tl.load(in_ptr + in_offs, mask=d_mask, other=0.0).to(tl.float32)
        even, odd = tl.split(tl.reshape(x_vec, (ROWS_PER_CTA, BLOCK_Q, 2, 2)))
        w, j = tl.split(even)
        i, k = tl.split(odd)

        yw = cl * w - sl * (i + j + k)
        yi = cl * i + sl * (w + k - j)
        yj = cl * j + sl * (w + i - k)
        yk = cl * k + sl * (w + j - i)

        ow = cr * yw - sr * (yi - yj)
        oi = cr * yi + sr * (yw + yk)
        oj = cr * yj + sr * (yk - yw)
        ok = cr * yk - sr * (yi + yj)

        out_vec = tl.reshape(tl.join(tl.join(ow, oj), tl.join(oi, ok)), (ROWS_PER_CTA, BLOCK_D))
        out_offs = row_offs[:, None].to(tl.int64) * so + d_offs[None, :]
        tl.store(out_ptr + out_offs, out_vec, mask=d_mask)

    @triton.jit
    def _qrope_spin4_contig_pow2_kernel(
        x_ptr, out_ptr, cos_l_ptr, sin_l_ptr, cos_r_ptr, sin_r_ptr,
        n_rows, heads, seq_len, stride_trig_b, stride_trig,
        SIGN: tl.constexpr, BLOCK_Q: tl.constexpr, ROWS_PER_CTA: tl.constexpr,
    ):
        pid = tl.program_id(axis=0)
        row_offs = pid * ROWS_PER_CTA + tl.arange(0, ROWS_PER_CTA)
        row_mask = row_offs < n_rows
        pos_idx = row_offs % seq_len
        b_idx = (row_offs // seq_len) // heads
        quat_offs = tl.arange(0, BLOCK_Q)
        trig_offs = (
            b_idx[:, None].to(tl.int64) * stride_trig_b
            + pos_idx[:, None].to(tl.int64) * stride_trig
            + quat_offs[None, :]
        )
        cl = tl.load(cos_l_ptr + trig_offs, mask=row_mask[:, None], other=1.0).to(tl.float32)
        sl = tl.load(sin_l_ptr + trig_offs, mask=row_mask[:, None], other=0.0).to(tl.float32) * SIGN
        cr = tl.load(cos_r_ptr + trig_offs, mask=row_mask[:, None], other=1.0).to(tl.float32)
        sr = tl.load(sin_r_ptr + trig_offs, mask=row_mask[:, None], other=0.0).to(tl.float32) * SIGN

        BLOCK_D: tl.constexpr = BLOCK_Q * 4
        offs = row_offs[:, None].to(tl.int64) * BLOCK_D + tl.arange(0, BLOCK_D)[None, :]
        # Compile-time BLOCK_D stride lets Triton emit 128-bit ld.global.v4 / st.global.v4.
        x_vec = tl.load(x_ptr + offs, mask=row_mask[:, None], other=0.0).to(tl.float32)
        even, odd = tl.split(tl.reshape(x_vec, (ROWS_PER_CTA, BLOCK_Q, 2, 2)))
        w, j = tl.split(even)
        i, k = tl.split(odd)

        yw = cl * w - sl * (i + j + k)
        yi = cl * i + sl * (w + k - j)
        yj = cl * j + sl * (w + i - k)
        yk = cl * k + sl * (w + j - i)

        ow = cr * yw - sr * (yi - yj)
        oi = cr * yi + sr * (yw + yk)
        oj = cr * yj + sr * (yk - yw)
        ok = cr * yk - sr * (yi + yj)

        out_vec = tl.reshape(tl.join(tl.join(ow, oj), tl.join(oi, ok)), (ROWS_PER_CTA, BLOCK_D))
        tl.store(out_ptr + offs, out_vec, mask=row_mask[:, None])

    @triton.jit
    def _qrope_spin4_shared_trig_pow2_kernel(
        x_ptr, out_ptr, cos_l_ptr, sin_l_ptr, cos_r_ptr, sin_r_ptr,
        heads, seq_len, stride_trig,
        SIGN: tl.constexpr, BLOCK_Q: tl.constexpr, POS_PER_CTA: tl.constexpr, HEADS_PER_CTA: tl.constexpr,
    ):
        pid_pos = tl.program_id(axis=0)
        pid_bh = tl.program_id(axis=1)
        h_groups = tl.cdiv(heads, HEADS_PER_CTA)
        b_idx = pid_bh // h_groups
        h_base = (pid_bh % h_groups) * HEADS_PER_CTA

        pos_offs = pid_pos * POS_PER_CTA + tl.arange(0, POS_PER_CTA)
        pos_mask = pos_offs < seq_len
        quat_offs = tl.arange(0, BLOCK_Q)
        trig_offs = pos_offs[:, None].to(tl.int64) * stride_trig + quat_offs[None, :]
        # Load shared (S, Q) trig tables once into registers and reuse across HEADS_PER_CTA heads.
        cl = tl.load(cos_l_ptr + trig_offs, mask=pos_mask[:, None], other=1.0).to(tl.float32)
        sl = tl.load(sin_l_ptr + trig_offs, mask=pos_mask[:, None], other=0.0).to(tl.float32) * SIGN
        cr = tl.load(cos_r_ptr + trig_offs, mask=pos_mask[:, None], other=1.0).to(tl.float32)
        sr = tl.load(sin_r_ptr + trig_offs, mask=pos_mask[:, None], other=0.0).to(tl.float32) * SIGN

        BLOCK_D: tl.constexpr = BLOCK_Q * 4
        d_offs = tl.arange(0, BLOCK_D)[None, :]
        seq_i64 = tl.full((), seq_len, tl.int64)
        b_head_base = b_idx.to(tl.int64) * heads
        pos_i64 = pos_offs[:, None].to(tl.int64)

        for h_i in tl.static_range(0, HEADS_PER_CTA):
            h_cur = h_base + h_i
            if h_cur < heads:
                offs = ((b_head_base + h_cur.to(tl.int64)) * seq_i64 + pos_i64) * BLOCK_D + d_offs
                x_vec = tl.load(x_ptr + offs, mask=pos_mask[:, None], other=0.0).to(tl.float32)
                even, odd = tl.split(tl.reshape(x_vec, (POS_PER_CTA, BLOCK_Q, 2, 2)))
                w, j = tl.split(even)
                i, k = tl.split(odd)

                yw = cl * w - sl * (i + j + k)
                yi = cl * i + sl * (w + k - j)
                yj = cl * j + sl * (w + i - k)
                yk = cl * k + sl * (w + j - i)

                ow = cr * yw - sr * (yi - yj)
                oi = cr * yi + sr * (yw + yk)
                oj = cr * yj + sr * (yk - yw)
                ok = cr * yk - sr * (yi + yj)

                out_vec = tl.reshape(tl.join(tl.join(ow, oj), tl.join(oi, ok)), (POS_PER_CTA, BLOCK_D))
                tl.store(out_ptr + offs, out_vec, mask=pos_mask[:, None])

    @triton.jit
    def _qrope_spin4_qk_contig_pow2_kernel(
        q_ptr, k_ptr, oq_ptr, ok_ptr, cos_l_ptr, sin_l_ptr, cos_r_ptr, sin_r_ptr,
        n_rows_q, n_rows_k, heads_q, heads_k, seq_len, stride_trig_b, stride_trig,
        SIGN: tl.constexpr, BLOCK_Q: tl.constexpr, ROWS_PER_CTA: tl.constexpr,
    ):
        pid = tl.program_id(axis=0)
        q_ctas = tl.cdiv(n_rows_q, ROWS_PER_CTA)
        if pid >= q_ctas:
            row_offs = (pid - q_ctas) * ROWS_PER_CTA + tl.arange(0, ROWS_PER_CTA)
            row_mask = row_offs < n_rows_k
            pos_idx = row_offs % seq_len
            b_idx = (row_offs // seq_len) // heads_k
            in_ptr, out_ptr = k_ptr, ok_ptr
        else:
            row_offs = pid * ROWS_PER_CTA + tl.arange(0, ROWS_PER_CTA)
            row_mask = row_offs < n_rows_q
            pos_idx = row_offs % seq_len
            b_idx = (row_offs // seq_len) // heads_q
            in_ptr, out_ptr = q_ptr, oq_ptr

        quat_offs = tl.arange(0, BLOCK_Q)
        trig_offs = (
            b_idx[:, None].to(tl.int64) * stride_trig_b
            + pos_idx[:, None].to(tl.int64) * stride_trig
            + quat_offs[None, :]
        )
        cl = tl.load(cos_l_ptr + trig_offs, mask=row_mask[:, None], other=1.0).to(tl.float32)
        sl = tl.load(sin_l_ptr + trig_offs, mask=row_mask[:, None], other=0.0).to(tl.float32) * SIGN
        cr = tl.load(cos_r_ptr + trig_offs, mask=row_mask[:, None], other=1.0).to(tl.float32)
        sr = tl.load(sin_r_ptr + trig_offs, mask=row_mask[:, None], other=0.0).to(tl.float32) * SIGN

        BLOCK_D: tl.constexpr = BLOCK_Q * 4
        offs = row_offs[:, None].to(tl.int64) * BLOCK_D + tl.arange(0, BLOCK_D)[None, :]
        x_vec = tl.load(in_ptr + offs, mask=row_mask[:, None], other=0.0).to(tl.float32)
        even, odd = tl.split(tl.reshape(x_vec, (ROWS_PER_CTA, BLOCK_Q, 2, 2)))
        w, j = tl.split(even)
        i, k = tl.split(odd)

        yw = cl * w - sl * (i + j + k)
        yi = cl * i + sl * (w + k - j)
        yj = cl * j + sl * (w + i - k)
        yk = cl * k + sl * (w + j - i)

        ow = cr * yw - sr * (yi - yj)
        oi = cr * yi + sr * (yw + yk)
        oj = cr * yj + sr * (yk - yw)
        ok = cr * yk - sr * (yi + yj)

        out_vec = tl.reshape(tl.join(tl.join(ow, oj), tl.join(oi, ok)), (ROWS_PER_CTA, BLOCK_D))
        tl.store(out_ptr + offs, out_vec, mask=row_mask[:, None])

else:
    _qrope_spin4_kernel: Any = None
    _qrope_spin4_qk_kernel: Any = None
    _qrope_spin4_contig_pow2_kernel: Any = None
    _qrope_spin4_shared_trig_pow2_kernel: Any = None
    _qrope_spin4_qk_contig_pow2_kernel: Any = None


def _normalize_qrope_trigs(
    device: Any,
    batch: int,
    seq_len: int,
    num_quaternions: int,
    cos_l: Any,
    sin_l: Any,
    cos_r: Any,
    sin_r: Any,
) -> tuple[Any, Any, Any, Any, int, int]:
    shared = (seq_len, num_quaternions)
    batched = (batch, seq_len, num_quaternions)
    modes: list[bool] = []
    normed: list[Any] = []
    for name, trig in (("cos_l", cos_l), ("sin_l", sin_l), ("cos_r", cos_r), ("sin_r", sin_r)):
        if not isinstance(trig, torch.Tensor) or trig.device != device:
            raise ValueError(f"{name} must be a Tensor on the same device as input ({device}).")
        if trig.shape[-2:] == shared and trig.numel() == seq_len * num_quaternions:
            t_c = trig if (tuple(trig.shape) == shared and trig.is_contiguous()) else trig.reshape(shared).contiguous()
            normed.append(t_c)
            modes.append(False)
        elif trig.shape[-2:] == shared and trig.ndim in (3, 4) and trig.shape[0] == batch and trig.numel() == batch * seq_len * num_quaternions:
            t_c = trig if (tuple(trig.shape) == batched and trig.is_contiguous()) else trig.reshape(batched).contiguous()
            normed.append(t_c)
            modes.append(True)
        else:
            raise ValueError(f"{name} must have shape {shared} or {batched}, got {tuple(trig.shape)}.")
    if len(set(modes)) != 1:
        raise ValueError("cos_l, sin_l, cos_r, and sin_r must all be either shared (S, Q) or per-batch (B, S, Q).")
    cl_c, sl_c, cr_c, sr_c = normed
    if modes[0]:
        return cl_c, sl_c, cr_c, sr_c, int(cl_c.stride(0)), int(cl_c.stride(1))
    return cl_c, sl_c, cr_c, sr_c, 0, int(cl_c.stride(0))


def _select_qrope_launch_cfg(block_q: int, max_rows: int) -> tuple[int, int]:
    if block_q <= 16:
        rows = 16 if max_rows >= 16 else (8 if max_rows >= 8 else 1)
        return rows, (4 if rows == 16 else 2)
    if block_q == 32:
        return (8 if max_rows >= 8 else 1), 4
    if block_q == 64:
        return (4 if max_rows >= 4 else 1), 4
    return 1, (4 if block_q <= 128 else 8)


def _launch_qrope(
    x: Any,
    cos_l: Any,
    sin_l: Any,
    cos_r: Any,
    sin_r: Any,
    sign: float,
) -> Any:
    if not HAS_TRITON or _qrope_spin4_kernel is None:
        raise RuntimeError("Triton is not available for QRoPE kernel launch.")
    if not (isinstance(x, torch.Tensor) and x.is_cuda and x.ndim == 4 and x.shape[-1] > 0 and x.shape[-1] % 4 == 0):
        raise ValueError(f"triton_qrope expects 4D CUDA tensor with head_dim % 4 == 0, got {getattr(x, 'shape', type(x))}.")
    batch, heads, seq_len, d_head = x.shape
    num_quaternions = d_head // 4
    cl_c, sl_c, cr_c, sr_c, stride_trig_b, stride_trig = _normalize_qrope_trigs(
        x.device, batch, seq_len, num_quaternions, cos_l, sin_l, cos_r, sin_r
    )
    # Accept strided (B, H, S, D) views when head_dim is unit-strided to avoid HBM copies.
    x_in = x if x.stride(-1) == 1 else x.contiguous()
    n_rows = batch * heads * seq_len
    out = torch.empty((batch, heads, seq_len, d_head), device=x_in.device, dtype=x_in.dtype)
    if n_rows == 0 or num_quaternions == 0:
        return out

    block_q = triton.next_power_of_2(num_quaternions)
    rows_per_cta, num_warps = _select_qrope_launch_cfg(block_q, n_rows)
    if (
        x_in.is_contiguous()
        and num_quaternions == block_q
        and stride_trig_b == 0
        and block_q <= 64
        and heads >= 4
        and (batch * triton.cdiv(heads, 4) <= 65535)
        and _qrope_spin4_shared_trig_pow2_kernel is not None
    ):
        pos_per_cta = 16 if block_q <= 16 else (8 if block_q == 32 else 4)
        heads_per_cta = 4
        grid_2d = (triton.cdiv(seq_len, pos_per_cta), batch * triton.cdiv(heads, heads_per_cta), 1)
        sh_args = (x_in, out, cl_c, sl_c, cr_c, sr_c, heads, seq_len, stride_trig)
        ck_key = (
            "q_sh", _dev_idx(x_in.device), x_in.dtype, cl_c.dtype, sl_c.dtype, cr_c.dtype, sr_c.dtype,
            float(sign), block_q, pos_per_cta, heads_per_cta, _ptr_aligned(x_in, out, cl_c, sl_c, cr_c, sr_c),
            tuple(_int_spec(v) for v in sh_args[6:]),
        )
        if not _launch_ck_direct(_QROPE_CK_CACHE, ck_key, x_in.device, grid_2d, sh_args):
            with torch.cuda.device(x_in.device):
                ck = _qrope_spin4_shared_trig_pow2_kernel[(grid_2d[0], grid_2d[1])](
                    *sh_args, SIGN=sign, BLOCK_Q=block_q, POS_PER_CTA=pos_per_cta,
                    HEADS_PER_CTA=heads_per_cta, num_warps=4, enable_fp_fusion=True,
                )
            if hasattr(ck, "__getitem__"):
                _store_ck(_QROPE_CK_CACHE, ck_key, ck)
        return out

    grid = (triton.cdiv(n_rows, rows_per_cta), 1, 1)
    if x_in.is_contiguous() and num_quaternions == block_q and _qrope_spin4_contig_pow2_kernel is not None:
        cp_args = (x_in, out, cl_c, sl_c, cr_c, sr_c, n_rows, heads, seq_len, stride_trig_b, stride_trig)
        ck_key = (
            "q_cp", _dev_idx(x_in.device), x_in.dtype, cl_c.dtype, sl_c.dtype, cr_c.dtype, sr_c.dtype,
            float(sign), block_q, rows_per_cta, _ptr_aligned(x_in, out, cl_c, sl_c, cr_c, sr_c),
            tuple(_int_spec(v) for v in cp_args[6:]),
        )
        if not _launch_ck_direct(_QROPE_CK_CACHE, ck_key, x_in.device, grid, cp_args):
            with torch.cuda.device(x_in.device):
                ck = _qrope_spin4_contig_pow2_kernel[(grid[0],)](
                    *cp_args, SIGN=sign, BLOCK_Q=block_q, ROWS_PER_CTA=rows_per_cta,
                    num_warps=num_warps, enable_fp_fusion=True,
                )
            if hasattr(ck, "__getitem__"):
                _store_ck(_QROPE_CK_CACHE, ck_key, ck)
        return out

    q_args = (
        x_in,
        out,
        cl_c,
        sl_c,
        cr_c,
        sr_c,
        n_rows,
        heads,
        seq_len,
        num_quaternions,
        x_in.stride(0),
        x_in.stride(1),
        x_in.stride(2),
        d_head,
        stride_trig_b,
        stride_trig,
    )
    ck_key = (
        "q", _dev_idx(x_in.device), x_in.dtype, cl_c.dtype, sl_c.dtype, cr_c.dtype, sr_c.dtype,
        float(sign), block_q, rows_per_cta, _ptr_aligned(x_in, out, cl_c, sl_c, cr_c, sr_c),
        tuple(_int_spec(v) for v in q_args[6:]),
    )
    if not _launch_ck_direct(_QROPE_CK_CACHE, ck_key, x_in.device, grid, q_args):
        with torch.cuda.device(x_in.device):
            ck = _qrope_spin4_kernel[(grid[0],)](
                *q_args,
                SIGN=sign,
                BLOCK_Q=block_q,
                ROWS_PER_CTA=rows_per_cta,
                num_warps=num_warps,
                enable_fp_fusion=True,
            )
        if hasattr(ck, "__getitem__"):
            _store_ck(_QROPE_CK_CACHE, ck_key, ck)
    return out


def _launch_qrope_qk(
    q: Any, k: Any, cos_l: Any, sin_l: Any, cos_r: Any, sin_r: Any, sign: float,
) -> tuple[Any, Any]:
    if not HAS_TRITON or _qrope_spin4_qk_kernel is None:
        raise RuntimeError("Triton is not available for QRoPE QK kernel launch.")
    if q.ndim != 4 or k.ndim != 4 or q.shape[0] != k.shape[0] or q.shape[2] != k.shape[2] or q.shape[3] != k.shape[3]:
        raise ValueError(f"triton_qrope_qk requires matching (B, *, S, D), got {tuple(q.shape)} and {tuple(k.shape)}.")
    if q.shape[3] <= 0 or (q.shape[3] % 4) != 0 or q.device != k.device or q.dtype != k.dtype:
        raise ValueError("triton_qrope_qk requires matching device/dtype and head_dim divisible by 4.")
    batch, heads_q, seq_len, d_head = q.shape
    heads_k = k.shape[1]
    num_quaternions = d_head // 4
    cl_c, sl_c, cr_c, sr_c, stride_trig_b, stride_trig = _normalize_qrope_trigs(
        q.device, batch, seq_len, num_quaternions, cos_l, sin_l, cos_r, sin_r
    )
    q_in = q if q.stride(-1) == 1 else q.contiguous()
    k_in = k if k.stride(-1) == 1 else k.contiguous()
    oq = torch.empty(q_in.shape, device=q_in.device, dtype=q_in.dtype)
    ok = torch.empty(k_in.shape, device=k_in.device, dtype=k_in.dtype)
    n_rows_q, n_rows_k = batch * heads_q * seq_len, batch * heads_k * seq_len
    if (n_rows_q == 0 and n_rows_k == 0) or num_quaternions == 0:
        return oq, ok
    block_q = triton.next_power_of_2(num_quaternions)
    rows_per_cta, num_warps = _select_qrope_launch_cfg(block_q, max(n_rows_q, n_rows_k))
    grid = (triton.cdiv(n_rows_q, rows_per_cta) + triton.cdiv(n_rows_k, rows_per_cta), 1, 1)
    if q_in.is_contiguous() and k_in.is_contiguous() and num_quaternions == block_q and _qrope_spin4_qk_contig_pow2_kernel is not None:
        cp_args = (
            q_in, k_in, oq, ok, cl_c, sl_c, cr_c, sr_c,
            n_rows_q, n_rows_k, heads_q, heads_k, seq_len, stride_trig_b, stride_trig,
        )
        ck_key = (
            "qk_cp", _dev_idx(q_in.device), q_in.dtype, k_in.dtype, cl_c.dtype, sl_c.dtype, cr_c.dtype, sr_c.dtype,
            float(sign), block_q, rows_per_cta, _ptr_aligned(q_in, k_in, oq, ok, cl_c, sl_c, cr_c, sr_c),
            tuple(_int_spec(v) for v in cp_args[8:]),
        )
        if not _launch_ck_direct(_QROPE_CK_CACHE, ck_key, q_in.device, grid, cp_args):
            with torch.cuda.device(q_in.device):
                ck = _qrope_spin4_qk_contig_pow2_kernel[(grid[0],)](
                    *cp_args, SIGN=sign, BLOCK_Q=block_q, ROWS_PER_CTA=rows_per_cta,
                    num_warps=num_warps, enable_fp_fusion=True,
                )
            if hasattr(ck, "__getitem__"):
                _store_ck(_QROPE_CK_CACHE, ck_key, ck)
        return oq, ok

    qk_args = (
        q_in, k_in, oq, ok, cl_c, sl_c, cr_c, sr_c,
        n_rows_q, n_rows_k, heads_q, heads_k, seq_len, num_quaternions,
        q_in.stride(0), q_in.stride(1), q_in.stride(2),
        k_in.stride(0), k_in.stride(1), k_in.stride(2),
        d_head, d_head, stride_trig_b, stride_trig,
    )
    ck_key = (
        "qk", _dev_idx(q_in.device), q_in.dtype, k_in.dtype, cl_c.dtype, sl_c.dtype, cr_c.dtype, sr_c.dtype,
        float(sign), block_q, rows_per_cta,
        _ptr_aligned(q_in, k_in, oq, ok, cl_c, sl_c, cr_c, sr_c),
        tuple(_int_spec(v) for v in qk_args[8:]),
    )
    if not _launch_ck_direct(_QROPE_CK_CACHE, ck_key, q_in.device, grid, qk_args):
        with torch.cuda.device(q_in.device):
            ck = _qrope_spin4_qk_kernel[(grid[0],)](
                *qk_args, SIGN=sign, BLOCK_Q=block_q, ROWS_PER_CTA=rows_per_cta,
                num_warps=num_warps, enable_fp_fusion=True,
            )
        if hasattr(ck, "__getitem__"):
            _store_ck(_QROPE_CK_CACHE, ck_key, ck)
    return oq, ok


def triton_qrope_forward(x: Any, cos_l: Any, sin_l: Any, cos_r: Any, sin_r: Any) -> Any:
    return _launch_qrope(x, cos_l, sin_l, cos_r, sin_r, sign=1.0)


def triton_qrope_backward(grad_out: Any, cos_l: Any, sin_l: Any, cos_r: Any, sin_r: Any) -> Any:
    # Spin(4) double-quaternion multiplication is orthogonal, so transpose equals inverse rotation.
    return _launch_qrope(grad_out, cos_l, sin_l, cos_r, sin_r, sign=-1.0)


def triton_qrope_qk_forward(q: Any, k: Any, cos_l: Any, sin_l: Any, cos_r: Any, sin_r: Any) -> tuple[Any, Any]:
    return _launch_qrope_qk(q, k, cos_l, sin_l, cos_r, sin_r, sign=1.0)


def triton_qrope_qk_backward(gq: Any, gk: Any, cos_l: Any, sin_l: Any, cos_r: Any, sin_r: Any) -> tuple[Any, Any]:
    return _launch_qrope_qk(gq, gk, cos_l, sin_l, cos_r, sin_r, sign=-1.0)


__all__ = ["triton_qrope_forward", "triton_qrope_backward", "triton_qrope_qk_forward", "triton_qrope_qk_backward"]
