use rayon::prelude::*;

const PARALLEL_QROPE_ROWS: usize = 256;

#[inline(always)]
pub(crate) fn qrope_row_scalar(
    x_row: &[f32],
    out_row: &mut [f32],
    cl_row: &[f32],
    sl_row: &[f32],
    cr_row: &[f32],
    sr_row: &[f32],
    sign: f32,
) {
    let nq = cl_row.len();
    for q in 0..nq {
        let base = q * 4;
        let w = x_row[base];
        let i = x_row[base + 1];
        let j = x_row[base + 2];
        let k = x_row[base + 3];

        let cl = cl_row[q];
        let sl = sl_row[q] * sign;
        let cr = cr_row[q];
        let sr = sr_row[q] * sign;

        let yw = cl * w - sl * (i + j + k);
        let yi = cl * i + sl * (w + k - j);
        let yj = cl * j + sl * (w + i - k);
        let yk = cl * k + sl * (w + j - i);

        out_row[base] = cr * yw - sr * (yi - yj);
        out_row[base + 1] = cr * yi + sr * (yw + yk);
        out_row[base + 2] = cr * yj + sr * (yk - yw);
        out_row[base + 3] = cr * yk - sr * (yi + yj);
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn qrope_row_avx2(
    x_row: &[f32],
    out_row: &mut [f32],
    cl_row: &[f32],
    sl_row: &[f32],
    cr_row: &[f32],
    sr_row: &[f32],
    sign: f32,
) {
    use std::arch::x86_64::*;
    let nq = cl_row.len();
    let chunks = nq / 8;
    let sign_v = _mm256_set1_ps(sign);
    // Align trig lanes to the in-lane 4x4 transpose order [0, 2, 4, 6 | 1, 3, 5, 7].
    let perm = _mm256_setr_epi32(0, 2, 4, 6, 1, 3, 5, 7);

    for c in 0..chunks {
        let q = c * 8;
        let xp = x_row.as_ptr().add(q * 4);
        let a = _mm256_loadu_ps(xp);
        let b = _mm256_loadu_ps(xp.add(8));
        let d0 = _mm256_loadu_ps(xp.add(16));
        let d1 = _mm256_loadu_ps(xp.add(24));

        let t0 = _mm256_unpacklo_ps(a, b);
        let t1 = _mm256_unpackhi_ps(a, b);
        let t2 = _mm256_unpacklo_ps(d0, d1);
        let t3 = _mm256_unpackhi_ps(d0, d1);
        let w = _mm256_shuffle_ps::<0x44>(t0, t2);
        let i = _mm256_shuffle_ps::<0xEE>(t0, t2);
        let j = _mm256_shuffle_ps::<0x44>(t1, t3);
        let k = _mm256_shuffle_ps::<0xEE>(t1, t3);

        let cl = _mm256_permutevar8x32_ps(_mm256_loadu_ps(cl_row.as_ptr().add(q)), perm);
        let sl = _mm256_mul_ps(
            _mm256_permutevar8x32_ps(_mm256_loadu_ps(sl_row.as_ptr().add(q)), perm),
            sign_v,
        );
        let cr = _mm256_permutevar8x32_ps(_mm256_loadu_ps(cr_row.as_ptr().add(q)), perm);
        let sr = _mm256_mul_ps(
            _mm256_permutevar8x32_ps(_mm256_loadu_ps(sr_row.as_ptr().add(q)), perm),
            sign_v,
        );

        let yw = _mm256_fnmadd_ps(
            sl,
            _mm256_add_ps(_mm256_add_ps(i, j), k),
            _mm256_mul_ps(cl, w),
        );
        let yi = _mm256_fmadd_ps(
            sl,
            _mm256_sub_ps(_mm256_add_ps(w, k), j),
            _mm256_mul_ps(cl, i),
        );
        let yj = _mm256_fmadd_ps(
            sl,
            _mm256_sub_ps(_mm256_add_ps(w, i), k),
            _mm256_mul_ps(cl, j),
        );
        let yk = _mm256_fmadd_ps(
            sl,
            _mm256_sub_ps(_mm256_add_ps(w, j), i),
            _mm256_mul_ps(cl, k),
        );

        let ow = _mm256_fnmadd_ps(sr, _mm256_sub_ps(yi, yj), _mm256_mul_ps(cr, yw));
        let oi = _mm256_fmadd_ps(sr, _mm256_add_ps(yw, yk), _mm256_mul_ps(cr, yi));
        let oj = _mm256_fmadd_ps(sr, _mm256_sub_ps(yk, yw), _mm256_mul_ps(cr, yj));
        let ok = _mm256_fnmadd_ps(sr, _mm256_add_ps(yi, yj), _mm256_mul_ps(cr, yk));

        let u0 = _mm256_unpacklo_ps(ow, oi);
        let u1 = _mm256_unpackhi_ps(ow, oi);
        let u2 = _mm256_unpacklo_ps(oj, ok);
        let u3 = _mm256_unpackhi_ps(oj, ok);
        let op = out_row.as_mut_ptr().add(q * 4);
        _mm256_storeu_ps(op, _mm256_shuffle_ps::<0x44>(u0, u2));
        _mm256_storeu_ps(op.add(8), _mm256_shuffle_ps::<0xEE>(u0, u2));
        _mm256_storeu_ps(op.add(16), _mm256_shuffle_ps::<0x44>(u1, u3));
        _mm256_storeu_ps(op.add(24), _mm256_shuffle_ps::<0xEE>(u1, u3));
    }

    let rem_q = chunks * 8;
    if rem_q < nq {
        qrope_row_scalar(
            &x_row[rem_q * 4..],
            &mut out_row[rem_q * 4..],
            &cl_row[rem_q..],
            &sl_row[rem_q..],
            &cr_row[rem_q..],
            &sr_row[rem_q..],
            sign,
        );
    }
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn qrope_row_neon(
    x_row: &[f32],
    out_row: &mut [f32],
    cl_row: &[f32],
    sl_row: &[f32],
    cr_row: &[f32],
    sr_row: &[f32],
    sign: f32,
) {
    use std::arch::aarch64::{
        float32x4x4_t, vaddq_f32, vdupq_n_f32, vfmaq_f32, vfmsq_f32, vld1q_f32, vld4q_f32,
        vmulq_f32, vst4q_f32, vsubq_f32,
    };
    let nq = cl_row.len();
    let chunks = nq / 4;
    let sign_v = vdupq_n_f32(sign);

    for c in 0..chunks {
        let q = c * 4;
        let q4 = vld4q_f32(x_row.as_ptr().add(q * 4));
        let (w, i, j, k) = (q4.0, q4.1, q4.2, q4.3);

        let cl = vld1q_f32(cl_row.as_ptr().add(q));
        let sl = vmulq_f32(vld1q_f32(sl_row.as_ptr().add(q)), sign_v);
        let cr = vld1q_f32(cr_row.as_ptr().add(q));
        let sr = vmulq_f32(vld1q_f32(sr_row.as_ptr().add(q)), sign_v);

        let yw = vfmsq_f32(vmulq_f32(cl, w), sl, vaddq_f32(vaddq_f32(i, j), k));
        let yi = vfmaq_f32(vmulq_f32(cl, i), sl, vsubq_f32(vaddq_f32(w, k), j));
        let yj = vfmaq_f32(vmulq_f32(cl, j), sl, vsubq_f32(vaddq_f32(w, i), k));
        let yk = vfmaq_f32(vmulq_f32(cl, k), sl, vsubq_f32(vaddq_f32(w, j), i));

        let ow = vfmsq_f32(vmulq_f32(cr, yw), sr, vsubq_f32(yi, yj));
        let oi = vfmaq_f32(vmulq_f32(cr, yi), sr, vaddq_f32(yw, yk));
        let oj = vfmaq_f32(vmulq_f32(cr, yj), sr, vsubq_f32(yk, yw));
        let ok = vfmsq_f32(vmulq_f32(cr, yk), sr, vaddq_f32(yi, yj));

        vst4q_f32(
            out_row.as_mut_ptr().add(q * 4),
            float32x4x4_t(ow, oi, oj, ok),
        );
    }

    let rem_q = chunks * 4;
    if rem_q < nq {
        qrope_row_scalar(
            &x_row[rem_q * 4..],
            &mut out_row[rem_q * 4..],
            &cl_row[rem_q..],
            &sl_row[rem_q..],
            &cr_row[rem_q..],
            &sr_row[rem_q..],
            sign,
        );
    }
}

#[inline(always)]
fn qrope_row_f32(
    x_row: &[f32],
    out_row: &mut [f32],
    cl_row: &[f32],
    sl_row: &[f32],
    cr_row: &[f32],
    sr_row: &[f32],
    sign: f32,
) {
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx512f")
            && std::arch::is_x86_feature_detected!("fma")
        {
            unsafe {
                crate::qrope_avx512::qrope_row_avx512(
                    x_row, out_row, cl_row, sl_row, cr_row, sr_row, sign,
                );
            }
            return;
        }
        if std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma")
        {
            unsafe {
                qrope_row_avx2(x_row, out_row, cl_row, sl_row, cr_row, sr_row, sign);
            }
            return;
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        if std::arch::is_aarch64_feature_detected!("neon") {
            unsafe {
                qrope_row_neon(x_row, out_row, cl_row, sl_row, cr_row, sr_row, sign);
            }
            return;
        }
    }
    qrope_row_scalar(x_row, out_row, cl_row, sl_row, cr_row, sr_row, sign);
}

/// Applies Spin(4) double-quaternion rotary embedding over contiguous `(B*H, S, 4*Q)` float32 buffers.
/// `sign = +1.0` for forward rotation, `sign = -1.0` for orthogonal inverse (backward).
#[allow(clippy::too_many_arguments)]
pub fn qrope_batch_f32(
    x: &[f32],
    out: &mut [f32],
    cos_l: &[f32],
    sin_l: &[f32],
    cos_r: &[f32],
    sin_r: &[f32],
    batch_heads: usize,
    seq_len: usize,
    num_quaternions: usize,
    sign: f32,
) {
    let d_head = num_quaternions
        .checked_mul(4)
        .expect("num_quaternions * 4 overflow");
    let total_rows = batch_heads
        .checked_mul(seq_len)
        .expect("batch_heads * seq_len overflow");
    let expected = total_rows
        .checked_mul(d_head)
        .expect("total_rows * d_head overflow");
    assert_eq!(x.len(), expected);
    assert_eq!(out.len(), expected);
    let trig_len = seq_len
        .checked_mul(num_quaternions)
        .expect("seq_len * num_quaternions overflow");
    assert_eq!(cos_l.len(), trig_len);
    assert_eq!(sin_l.len(), trig_len);
    assert_eq!(cos_r.len(), trig_len);
    assert_eq!(sin_r.len(), trig_len);
    if total_rows == 0 || num_quaternions == 0 {
        return;
    }

    if total_rows >= PARALLEL_QROPE_ROWS {
        let rows_per_task = (16_384 / d_head).clamp(1, 64);
        let task_elems = rows_per_task * d_head;
        x.par_chunks(task_elems)
            .zip(out.par_chunks_mut(task_elems))
            .enumerate()
            .for_each(|(ti, (xc, oc))| {
                let base_row = ti * rows_per_task;
                for (r, (x_row, out_row)) in xc
                    .chunks_exact(d_head)
                    .zip(oc.chunks_exact_mut(d_head))
                    .enumerate()
                {
                    let t_off = ((base_row + r) % seq_len) * num_quaternions;
                    qrope_row_f32(
                        x_row,
                        out_row,
                        &cos_l[t_off..t_off + num_quaternions],
                        &sin_l[t_off..t_off + num_quaternions],
                        &cos_r[t_off..t_off + num_quaternions],
                        &sin_r[t_off..t_off + num_quaternions],
                        sign,
                    );
                }
            });
    } else {
        for (row_idx, (x_row, out_row)) in x
            .chunks_exact(d_head)
            .zip(out.chunks_exact_mut(d_head))
            .enumerate()
        {
            let pos = row_idx % seq_len;
            let t_off = pos * num_quaternions;
            qrope_row_f32(
                x_row,
                out_row,
                &cos_l[t_off..t_off + num_quaternions],
                &sin_l[t_off..t_off + num_quaternions],
                &cos_r[t_off..t_off + num_quaternions],
                &sin_r[t_off..t_off + num_quaternions],
                sign,
            );
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_qrope_orthogonality_and_invertibility() {
        let bh = 8usize;
        let seq_len = 64usize;
        let nq = 8usize;
        let d = nq * 4;
        let x: Vec<f32> = (0..bh * seq_len * d)
            .map(|i| ((i % 29) as f32 - 14.0) * 0.15)
            .collect();
        let inv_sqrt3 = 1.0_f32 / 3.0_f32.sqrt();
        let inv_sqrt2 = 1.0_f32 / 2.0_f32.sqrt();
        let mut cl = vec![0.0_f32; seq_len * nq];
        let mut sl = vec![0.0_f32; seq_len * nq];
        let mut cr = vec![0.0_f32; seq_len * nq];
        let mut sr = vec![0.0_f32; seq_len * nq];
        for p in 0..seq_len {
            for q in 0..nq {
                let tl = (p as f32) * 0.05 / ((q + 1) as f32);
                let tr = tl * 0.618_034;
                cl[p * nq + q] = tl.cos();
                sl[p * nq + q] = tl.sin() * inv_sqrt3;
                cr[p * nq + q] = tr.cos();
                sr[p * nq + q] = tr.sin() * inv_sqrt2;
            }
        }
        let mut y = vec![0.0_f32; x.len()];
        let mut x_rec = vec![0.0_f32; x.len()];
        qrope_batch_f32(&x, &mut y, &cl, &sl, &cr, &sr, bh, seq_len, nq, 1.0);
        qrope_batch_f32(&y, &mut x_rec, &cl, &sl, &cr, &sr, bh, seq_len, nq, -1.0);
        for i in 0..x.len() {
            assert!((x[i] - x_rec[i]).abs() < 1e-5);
        }
    }

    #[test]
    fn test_qrope_simd_matches_scalar_across_lengths() {
        for &nq in &[1usize, 3, 4, 7, 8, 9, 15, 16, 19] {
            let x: Vec<f32> = (0..nq * 4)
                .map(|i| ((i % 23) as f32 - 11.0) * 0.17)
                .collect();
            let cl: Vec<f32> = (0..nq).map(|q| (q as f32 * 0.13).cos()).collect();
            let sl: Vec<f32> = (0..nq).map(|q| (q as f32 * 0.13).sin() * 0.577).collect();
            let cr: Vec<f32> = (0..nq).map(|q| (q as f32 * 0.09).cos()).collect();
            let sr: Vec<f32> = (0..nq).map(|q| (q as f32 * 0.09).sin() * 0.707).collect();

            for &sign in &[1.0_f32, -1.0_f32] {
                let mut out_dispatch = vec![0.0_f32; nq * 4];
                let mut out_scalar = vec![0.0_f32; nq * 4];
                qrope_row_f32(&x, &mut out_dispatch, &cl, &sl, &cr, &sr, sign);
                qrope_row_scalar(&x, &mut out_scalar, &cl, &sl, &cr, &sr, sign);
                for (a, b) in out_dispatch.iter().zip(&out_scalar) {
                    assert!(
                        (a - b).abs() <= 1e-5,
                        "nq={nq} sign={sign}: dispatch={a} scalar={b}"
                    );
                }
            }
        }
    }
}
