//! AVX-512 / AVX2 / NEON + Rayon kernels for H-Net EMA dechunking scan (forward & backward).

use rayon::prelude::*;

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
unsafe fn ema_fwd_row_avx512(z: &[f32], p: &[f32], out: &mut [f32], m: usize, d: usize) {
    use std::arch::x86_64::*;

    // Process 16 floats per ZMM register; keep accumulator in register across j = 0..m.
    let mut c = 0usize;
    while c + 16 <= d {
        let mut acc = _mm512_loadu_ps(z.as_ptr().add(c));
        _mm512_storeu_ps(out.as_mut_ptr().add(c), acc);
        for j in 1..m {
            let pj = *p.get_unchecked(j);
            let vp = _mm512_set1_ps(pj);
            let v1mp = _mm512_set1_ps(1.0 - pj);
            let off = j * d + c;
            let vz = _mm512_loadu_ps(z.as_ptr().add(off));
            acc = _mm512_fmadd_ps(vp, vz, _mm512_mul_ps(v1mp, acc));
            _mm512_storeu_ps(out.as_mut_ptr().add(off), acc);
        }
        c += 16;
    }
    if c < d {
        ema_fwd_row_scalar_tail(z, p, out, m, d, c);
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn ema_fwd_row_avx2(z: &[f32], p: &[f32], out: &mut [f32], m: usize, d: usize) {
    use std::arch::x86_64::*;

    let mut c = 0usize;
    while c + 8 <= d {
        let mut acc = _mm256_loadu_ps(z.as_ptr().add(c));
        _mm256_storeu_ps(out.as_mut_ptr().add(c), acc);
        for j in 1..m {
            let pj = *p.get_unchecked(j);
            let vp = _mm256_set1_ps(pj);
            let v1mp = _mm256_set1_ps(1.0 - pj);
            let off = j * d + c;
            let vz = _mm256_loadu_ps(z.as_ptr().add(off));
            acc = _mm256_fmadd_ps(vp, vz, _mm256_mul_ps(v1mp, acc));
            _mm256_storeu_ps(out.as_mut_ptr().add(off), acc);
        }
        c += 8;
    }
    if c < d {
        ema_fwd_row_scalar_tail(z, p, out, m, d, c);
    }
}

#[cfg(target_arch = "aarch64")]
unsafe fn ema_fwd_row_neon(z: &[f32], p: &[f32], out: &mut [f32], m: usize, d: usize) {
    use std::arch::aarch64::*;

    let mut c = 0usize;
    while c + 4 <= d {
        let mut acc = vld1q_f32(z.as_ptr().add(c));
        vst1q_f32(out.as_mut_ptr().add(c), acc);
        for j in 1..m {
            let pj = *p.get_unchecked(j);
            let vp = vdupq_n_f32(pj);
            let v1mp = vdupq_n_f32(1.0 - pj);
            let off = j * d + c;
            let vz = vld1q_f32(z.as_ptr().add(off));
            acc = vfmaq_f32(vmulq_f32(v1mp, acc), vp, vz);
            vst1q_f32(out.as_mut_ptr().add(off), acc);
        }
        c += 4;
    }
    if c < d {
        ema_fwd_row_scalar_tail(z, p, out, m, d, c);
    }
}

#[inline]
fn ema_fwd_row_scalar_tail(
    z: &[f32],
    p: &[f32],
    out: &mut [f32],
    m: usize,
    d: usize,
    start_c: usize,
) {
    for c in start_c..d {
        let mut acc = z[c];
        out[c] = acc;
        for (j, &pj) in p.iter().enumerate().take(m).skip(1) {
            let off = j * d + c;
            acc = pj * z[off] + (1.0 - pj) * acc;
            out[off] = acc;
        }
    }
}

fn ema_fwd_row(z: &[f32], p: &[f32], out: &mut [f32], m: usize, d: usize) {
    if m == 0 || d == 0 {
        return;
    }
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx512f") {
            unsafe { ema_fwd_row_avx512(z, p, out, m, d) };
            return;
        }
        if std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma")
        {
            unsafe { ema_fwd_row_avx2(z, p, out, m, d) };
            return;
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        unsafe { ema_fwd_row_neon(z, p, out, m, d) };
        return;
    }
    #[allow(unreachable_code)]
    ema_fwd_row_scalar_tail(z, p, out, m, d, 0);
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
unsafe fn ema_bwd_step_avx512(
    go: &[f32],
    z: &[f32],
    prev_o: &[f32],
    carry: &mut [f32],
    dz: &mut [f32],
    pj: f32,
) -> f32 {
    use std::arch::x86_64::*;

    let d = go.len();
    let vp = _mm512_set1_ps(pj);
    let v1mp = _mm512_set1_ps(1.0 - pj);
    let mut vdp = _mm512_setzero_ps();
    let mut c = 0usize;
    while c + 16 <= d {
        let vgo = _mm512_loadu_ps(go.as_ptr().add(c));
        let vca = _mm512_loadu_ps(carry.as_ptr().add(c));
        let vg = _mm512_add_ps(vgo, vca);
        _mm512_storeu_ps(dz.as_mut_ptr().add(c), _mm512_mul_ps(vp, vg));
        let vz = _mm512_loadu_ps(z.as_ptr().add(c));
        let vpo = _mm512_loadu_ps(prev_o.as_ptr().add(c));
        vdp = _mm512_fmadd_ps(vg, _mm512_sub_ps(vz, vpo), vdp);
        _mm512_storeu_ps(carry.as_mut_ptr().add(c), _mm512_mul_ps(v1mp, vg));
        c += 16;
    }
    let mut dp_sum = _mm512_reduce_add_ps(vdp);
    let one_m_p = 1.0 - pj;
    while c < d {
        let g = *go.get_unchecked(c) + *carry.get_unchecked(c);
        *dz.get_unchecked_mut(c) = pj * g;
        dp_sum += g * (*z.get_unchecked(c) - *prev_o.get_unchecked(c));
        *carry.get_unchecked_mut(c) = one_m_p * g;
        c += 1;
    }
    dp_sum
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn ema_bwd_step_avx2(
    go: &[f32],
    z: &[f32],
    prev_o: &[f32],
    carry: &mut [f32],
    dz: &mut [f32],
    pj: f32,
) -> f32 {
    use std::arch::x86_64::*;

    let d = go.len();
    let vp = _mm256_set1_ps(pj);
    let v1mp = _mm256_set1_ps(1.0 - pj);
    let mut vdp = _mm256_setzero_ps();
    let mut c = 0usize;
    while c + 8 <= d {
        let vgo = _mm256_loadu_ps(go.as_ptr().add(c));
        let vca = _mm256_loadu_ps(carry.as_ptr().add(c));
        let vg = _mm256_add_ps(vgo, vca);
        _mm256_storeu_ps(dz.as_mut_ptr().add(c), _mm256_mul_ps(vp, vg));
        let vz = _mm256_loadu_ps(z.as_ptr().add(c));
        let vpo = _mm256_loadu_ps(prev_o.as_ptr().add(c));
        vdp = _mm256_fmadd_ps(vg, _mm256_sub_ps(vz, vpo), vdp);
        _mm256_storeu_ps(carry.as_mut_ptr().add(c), _mm256_mul_ps(v1mp, vg));
        c += 8;
    }
    let mut lanes = [0.0f32; 8];
    _mm256_storeu_ps(lanes.as_mut_ptr(), vdp);
    let mut dp_sum: f32 = lanes.iter().sum();
    let one_m_p = 1.0 - pj;
    while c < d {
        let g = *go.get_unchecked(c) + *carry.get_unchecked(c);
        *dz.get_unchecked_mut(c) = pj * g;
        dp_sum += g * (*z.get_unchecked(c) - *prev_o.get_unchecked(c));
        *carry.get_unchecked_mut(c) = one_m_p * g;
        c += 1;
    }
    dp_sum
}

#[inline]
fn ema_bwd_step_scalar(
    go: &[f32],
    z: &[f32],
    prev_o: &[f32],
    carry: &mut [f32],
    dz: &mut [f32],
    pj: f32,
) -> f32 {
    let one_m_p = 1.0 - pj;
    let mut dp_sum = 0.0f32;
    for c in 0..go.len() {
        let g = go[c] + carry[c];
        dz[c] = pj * g;
        dp_sum += g * (z[c] - prev_o[c]);
        carry[c] = one_m_p * g;
    }
    dp_sum
}

#[allow(clippy::too_many_arguments)]
fn ema_bwd_row(
    go: &[f32],
    z: &[f32],
    p: &[f32],
    out: &[f32],
    dz: &mut [f32],
    dp: &mut [f32],
    m: usize,
    d: usize,
) {
    if m == 0 || d == 0 {
        return;
    }
    let mut carry = vec![0.0f32; d];
    #[cfg(target_arch = "x86_64")]
    let use_avx512 = std::arch::is_x86_feature_detected!("avx512f");
    #[cfg(target_arch = "x86_64")]
    let use_avx2 = !use_avx512
        && std::arch::is_x86_feature_detected!("avx2")
        && std::arch::is_x86_feature_detected!("fma");

    for j in (1..m).rev() {
        let off = j * d;
        let prev_off = (j - 1) * d;
        let pj = p[j];
        let dp_j = {
            #[cfg(target_arch = "x86_64")]
            {
                if use_avx512 {
                    unsafe {
                        ema_bwd_step_avx512(
                            &go[off..off + d],
                            &z[off..off + d],
                            &out[prev_off..prev_off + d],
                            &mut carry,
                            &mut dz[off..off + d],
                            pj,
                        )
                    }
                } else if use_avx2 {
                    unsafe {
                        ema_bwd_step_avx2(
                            &go[off..off + d],
                            &z[off..off + d],
                            &out[prev_off..prev_off + d],
                            &mut carry,
                            &mut dz[off..off + d],
                            pj,
                        )
                    }
                } else {
                    ema_bwd_step_scalar(
                        &go[off..off + d],
                        &z[off..off + d],
                        &out[prev_off..prev_off + d],
                        &mut carry,
                        &mut dz[off..off + d],
                        pj,
                    )
                }
            }
            #[cfg(not(target_arch = "x86_64"))]
            {
                ema_bwd_step_scalar(
                    &go[off..off + d],
                    &z[off..off + d],
                    &out[prev_off..prev_off + d],
                    &mut carry,
                    &mut dz[off..off + d],
                    pj,
                )
            }
        };
        dp[j] = dp_j;
    }

    for c in 0..d {
        dz[c] = go[c] + carry[c];
    }
    dp[0] = 0.0;
}

/// Parallel SIMD forward pass for H-Net EMA smoothing scan `[B, M, D]`.
pub fn hnet_ema_scan_fwd_f32(
    z: &[f32],
    p: &[f32],
    out: &mut [f32],
    batch: usize,
    m: usize,
    d: usize,
) {
    if batch == 0 || m == 0 || d == 0 {
        return;
    }
    let row_elems = m * d;
    if batch > 1 && batch * row_elems >= 8_192 {
        out.par_chunks_mut(row_elems)
            .enumerate()
            .for_each(|(b, out_row)| {
                let z_row = &z[b * row_elems..(b + 1) * row_elems];
                let p_row = &p[b * m..(b + 1) * m];
                ema_fwd_row(z_row, p_row, out_row, m, d);
            });
    } else {
        for b in 0..batch {
            let z_row = &z[b * row_elems..(b + 1) * row_elems];
            let p_row = &p[b * m..(b + 1) * m];
            let out_row = &mut out[b * row_elems..(b + 1) * row_elems];
            ema_fwd_row(z_row, p_row, out_row, m, d);
        }
    }
}

/// Parallel SIMD analytical reverse-mode backward pass for H-Net EMA smoothing scan `[B, M, D]`.
#[allow(clippy::too_many_arguments)]
pub fn hnet_ema_scan_bwd_f32(
    grad_out: &[f32],
    z: &[f32],
    p: &[f32],
    out: &[f32],
    dz: &mut [f32],
    dp: &mut [f32],
    batch: usize,
    m: usize,
    d: usize,
) {
    if batch == 0 || m == 0 || d == 0 {
        return;
    }
    let row_elems = m * d;
    if batch > 1 && batch * row_elems >= 8_192 {
        dz.par_chunks_mut(row_elems)
            .zip(dp.par_chunks_mut(m))
            .enumerate()
            .for_each(|(b, (dz_row, dp_row))| {
                let go_row = &grad_out[b * row_elems..(b + 1) * row_elems];
                let z_row = &z[b * row_elems..(b + 1) * row_elems];
                let p_row = &p[b * m..(b + 1) * m];
                let o_row = &out[b * row_elems..(b + 1) * row_elems];
                ema_bwd_row(go_row, z_row, p_row, o_row, dz_row, dp_row, m, d);
            });
    } else {
        for b in 0..batch {
            let go_row = &grad_out[b * row_elems..(b + 1) * row_elems];
            let z_row = &z[b * row_elems..(b + 1) * row_elems];
            let p_row = &p[b * m..(b + 1) * m];
            let o_row = &out[b * row_elems..(b + 1) * row_elems];
            let dz_row = &mut dz[b * row_elems..(b + 1) * row_elems];
            let dp_row = &mut dp[b * m..(b + 1) * m];
            ema_bwd_row(go_row, z_row, p_row, o_row, dz_row, dp_row, m, d);
        }
    }
}
