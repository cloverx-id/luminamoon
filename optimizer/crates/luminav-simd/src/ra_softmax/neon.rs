use std::arch::aarch64::{
    float32x4_t, vabsq_f32, vadd_f32, vaddq_f32, vaddvq_u32, vandq_u32, vbslq_f32, vceqq_f32,
    vcgtq_f32, vcltq_f32, vdivq_f32, vdupq_n_f32, vget_high_f32, vget_lane_f32, vget_low_f32,
    vld1q_f32, vmulq_f32, vst1q_f32, vst1q_u32, vsubq_f32,
};

#[target_feature(enable = "neon")]
#[inline]
unsafe fn hsum_f32_neon(v: float32x4_t) -> f32 {
    let sum2 = vadd_f32(vget_low_f32(v), vget_high_f32(v));
    vget_lane_f32::<0>(sum2) + vget_lane_f32::<1>(sum2)
}

#[inline(always)]
fn phi_scalar(s: f32, max_val: f32, scale: f32) -> f32 {
    if !s.is_finite() {
        return 0.0;
    }
    let delta = if s == max_val { 0.0 } else { max_val - s };
    let u = delta * scale;
    if u < 1.0 {
        let q = (1.0 - u) / (1.0 + u);
        let q2 = q * q;
        let q4 = q2 * q2;
        q4 * q4
    } else {
        0.0
    }
}

#[inline(always)]
fn bwd_elem_scalar(
    s: f32,
    gp: f32,
    m_val: f32,
    inv_l: f32,
    coeff: f32,
    d_val: f32,
    scale: f32,
) -> (f32, f32) {
    if !s.is_finite() {
        return (0.0, 0.0);
    }
    let delta = if s == m_val { 0.0 } else { m_val - s };
    let u = delta * scale;
    if u < 1.0 {
        let inv_1pu = 1.0_f32 / (1.0_f32 + u);
        let q = (1.0_f32 - u) * inv_1pu;
        let q2 = q * q;
        let q4 = q2 * q2;
        let q7 = q * q2 * q4;
        (
            (q4 * q4) * inv_l,
            (coeff * q7 * inv_1pu * inv_1pu) * (gp - d_val),
        )
    } else {
        (0.0, 0.0)
    }
}

#[target_feature(enable = "neon")]
unsafe fn find_max_and_idx_neon(scores: &[f32], eff_len: usize) -> (f32, i64) {
    let chunks = eff_len / 4;
    let mut max_vec = vdupq_n_f32(f32::NEG_INFINITY);
    for c in 0..chunks {
        let v = vld1q_f32(scores.as_ptr().add(c * 4));
        // Ordered greater-than ignores NaN lanes (matches scalar `s > max_val`).
        max_vec = vbslq_f32(vcgtq_f32(v, max_vec), v, max_vec);
    }
    let mut lanes = [f32::NEG_INFINITY; 4];
    vst1q_f32(lanes.as_mut_ptr(), max_vec);
    let mut max_val = f32::NEG_INFINITY;
    for &lane in &lanes {
        if lane > max_val {
            max_val = lane;
        }
    }
    for &s in &scores[(chunks * 4)..eff_len] {
        if s > max_val {
            max_val = s;
        }
    }

    let max_broadcast = vdupq_n_f32(max_val);
    let mut m_idx: i64 = 0;
    let mut found_max = false;
    for c in 0..chunks {
        let v = vld1q_f32(scores.as_ptr().add(c * 4));
        let eq = vceqq_f32(v, max_broadcast);
        if vaddvq_u32(eq) != 0 {
            let mut eq_lanes = [0_u32; 4];
            vst1q_u32(eq_lanes.as_mut_ptr(), eq);
            for (lane_idx, &mask_lane) in eq_lanes.iter().enumerate() {
                if mask_lane != 0 {
                    m_idx = (c * 4 + lane_idx) as i64;
                    found_max = true;
                    break;
                }
            }
            if found_max {
                break;
            }
        }
    }
    if !found_max {
        for (j, &s) in scores[(chunks * 4)..eff_len].iter().enumerate() {
            if s == max_val {
                m_idx = (chunks * 4 + j) as i64;
                break;
            }
        }
    }
    (max_val, m_idx)
}

#[target_feature(enable = "neon")]
#[inline]
unsafe fn eval_phi_vec_neon(
    s: float32x4_t,
    max_v: float32x4_t,
    inf_v: float32x4_t,
    scale_v: float32x4_t,
    one_v: float32x4_t,
    zero_v: float32x4_t,
) -> float32x4_t {
    let finite = vcltq_f32(vabsq_f32(s), inf_v);
    let is_max = vceqq_f32(s, max_v);
    let delta = vbslq_f32(is_max, zero_v, vsubq_f32(max_v, s));
    let u = vmulq_f32(delta, scale_v);
    let active = vandq_u32(finite, vcltq_f32(u, one_v));
    let safe_u = vbslq_f32(active, u, zero_v);
    let q = vdivq_f32(vsubq_f32(one_v, safe_u), vaddq_f32(one_v, safe_u));
    let q2 = vmulq_f32(q, q);
    let q4 = vmulq_f32(q2, q2);
    vbslq_f32(active, vmulq_f32(q4, q4), zero_v)
}

#[target_feature(enable = "neon")]
pub(super) unsafe fn ra_softmax_row_with_stats_neon(
    scores: &[f32],
    output: &mut [f32],
    scale: f32,
    eff_len: usize,
) -> (f32, f32, i64) {
    let (max_val, m_idx) = find_max_and_idx_neon(scores, eff_len);
    let chunks = eff_len / 4;
    let max_v = vdupq_n_f32(max_val);
    let inf_v = vdupq_n_f32(f32::INFINITY);
    let scale_v = vdupq_n_f32(scale);
    let one_v = vdupq_n_f32(1.0_f32);
    let zero_v = vdupq_n_f32(0.0_f32);
    let mut sum_phi_v = zero_v;

    for c in 0..chunks {
        let off = c * 4;
        let s = vld1q_f32(scores.as_ptr().add(off));
        let phi = eval_phi_vec_neon(s, max_v, inf_v, scale_v, one_v, zero_v);
        sum_phi_v = vaddq_f32(sum_phi_v, phi);
        vst1q_f32(output.as_mut_ptr().add(off), phi);
    }

    let mut total_phi = hsum_f32_neon(sum_phi_v);
    for i in (chunks * 4)..eff_len {
        let phi = phi_scalar(scores[i], max_val, scale);
        output[i] = phi;
        total_phi += phi;
    }

    let l_val = total_phi.max(1e-38);
    let inv_sum = 1.0_f32 / l_val;
    let inv_sum_v = vdupq_n_f32(inv_sum);
    for c in 0..chunks {
        let off = c * 4;
        let p = vld1q_f32(output.as_ptr().add(off));
        vst1q_f32(output.as_mut_ptr().add(off), vmulq_f32(p, inv_sum_v));
    }
    for x in output[(chunks * 4)..eff_len].iter_mut() {
        *x *= inv_sum;
    }
    (max_val, l_val, m_idx)
}

#[target_feature(enable = "neon")]
pub(super) unsafe fn ra_softmax_row_with_stats_inplace_neon(
    buf: &mut [f32],
    scale: f32,
    eff_len: usize,
) -> (f32, f32, i64) {
    let (max_val, m_idx) = find_max_and_idx_neon(buf, eff_len);
    let chunks = eff_len / 4;
    let max_v = vdupq_n_f32(max_val);
    let inf_v = vdupq_n_f32(f32::INFINITY);
    let scale_v = vdupq_n_f32(scale);
    let one_v = vdupq_n_f32(1.0_f32);
    let zero_v = vdupq_n_f32(0.0_f32);
    let mut sum_phi_v = zero_v;

    for c in 0..chunks {
        let ptr = buf.as_mut_ptr().add(c * 4);
        let s = vld1q_f32(ptr);
        let phi = eval_phi_vec_neon(s, max_v, inf_v, scale_v, one_v, zero_v);
        sum_phi_v = vaddq_f32(sum_phi_v, phi);
        vst1q_f32(ptr, phi);
    }

    let mut total_phi = hsum_f32_neon(sum_phi_v);
    for x in buf[(chunks * 4)..eff_len].iter_mut() {
        let phi = phi_scalar(*x, max_val, scale);
        *x = phi;
        total_phi += phi;
    }

    let l_val = total_phi.max(1e-38);
    let inv_sum = 1.0_f32 / l_val;
    let inv_sum_v = vdupq_n_f32(inv_sum);
    for c in 0..chunks {
        let ptr = buf.as_mut_ptr().add(c * 4);
        let p = vld1q_f32(ptr);
        vst1q_f32(ptr, vmulq_f32(p, inv_sum_v));
    }
    for x in buf[(chunks * 4)..eff_len].iter_mut() {
        *x *= inv_sum;
    }
    (max_val, l_val, m_idx)
}

#[target_feature(enable = "neon")]
#[inline]
#[allow(clippy::too_many_arguments)]
unsafe fn eval_bwd_vec_neon(
    s: float32x4_t,
    gp: float32x4_t,
    max_v: float32x4_t,
    inv_l_v: float32x4_t,
    coeff_v: float32x4_t,
    d_v: float32x4_t,
    scale_v: float32x4_t,
    one_v: float32x4_t,
    zero_v: float32x4_t,
    inf_v: float32x4_t,
) -> (float32x4_t, float32x4_t) {
    let finite = vcltq_f32(vabsq_f32(s), inf_v);
    let is_max = vceqq_f32(s, max_v);
    let delta = vbslq_f32(is_max, zero_v, vsubq_f32(max_v, s));
    let u = vmulq_f32(delta, scale_v);
    let active = vandq_u32(finite, vcltq_f32(u, one_v));
    let safe_u = vbslq_f32(active, u, zero_v);

    let inv_1pu = vdivq_f32(one_v, vaddq_f32(one_v, safe_u));
    let q = vmulq_f32(vsubq_f32(one_v, safe_u), inv_1pu);
    let q2 = vmulq_f32(q, q);
    let q4 = vmulq_f32(q2, q2);
    let q7 = vmulq_f32(vmulq_f32(q, q2), q4);

    let p_val = vbslq_f32(active, vmulq_f32(vmulq_f32(q4, q4), inv_l_v), zero_v);
    let inv_1pu_sq = vmulq_f32(inv_1pu, inv_1pu);
    let pw = vmulq_f32(vmulq_f32(coeff_v, q7), inv_1pu_sq);
    let ds = vbslq_f32(active, vmulq_f32(pw, vsubq_f32(gp, d_v)), zero_v);
    (p_val, ds)
}

#[target_feature(enable = "neon")]
#[allow(clippy::too_many_arguments)]
pub(super) unsafe fn ra_softmax_row_bwd_neon(
    scores: &[f32],
    grad_p: &[f32],
    out_ds: &mut [f32],
    mut out_p: Option<&mut [f32]>,
    m_val: f32,
    l_val: f32,
    m_idx: i64,
    d_val: f32,
    scale: f32,
    eff_len: usize,
) {
    let chunks = eff_len / 4;
    let inv_l = 1.0_f32 / l_val.max(1e-38);
    let coeff = (16.0_f32 * scale) * inv_l;

    let max_v = vdupq_n_f32(m_val);
    let inv_l_v = vdupq_n_f32(inv_l);
    let coeff_v = vdupq_n_f32(coeff);
    let d_v = vdupq_n_f32(d_val);
    let scale_v = vdupq_n_f32(scale);
    let one_v = vdupq_n_f32(1.0_f32);
    let zero_v = vdupq_n_f32(0.0_f32);
    let inf_v = vdupq_n_f32(f32::INFINITY);
    let mut sum_ds_v = zero_v;

    for c in 0..chunks {
        let off = c * 4;
        let s = vld1q_f32(scores.as_ptr().add(off));
        let gp = vld1q_f32(grad_p.as_ptr().add(off));
        let (p_val, ds) = eval_bwd_vec_neon(
            s, gp, max_v, inv_l_v, coeff_v, d_v, scale_v, one_v, zero_v, inf_v,
        );
        if let Some(ref mut p_buf) = out_p {
            vst1q_f32(p_buf.as_mut_ptr().add(off), p_val);
        }
        vst1q_f32(out_ds.as_mut_ptr().add(off), ds);
        sum_ds_v = vaddq_f32(sum_ds_v, ds);
    }

    let mut sum_ds = hsum_f32_neon(sum_ds_v);
    for j in (chunks * 4)..eff_len {
        let (p_val, ds_val) =
            bwd_elem_scalar(scores[j], grad_p[j], m_val, inv_l, coeff, d_val, scale);
        if let Some(ref mut p_buf) = out_p {
            p_buf[j] = p_val;
        }
        out_ds[j] = ds_val;
        sum_ds += ds_val;
    }

    if let Ok(idx) = usize::try_from(m_idx)
        && idx < eff_len
    {
        out_ds[idx] -= sum_ds;
    }
}

#[target_feature(enable = "neon")]
#[allow(clippy::too_many_arguments)]
pub(super) unsafe fn ra_softmax_row_bwd_inplace_neon(
    scores_to_p: &mut [f32],
    dp_to_ds: &mut [f32],
    m_val: f32,
    l_val: f32,
    m_idx: i64,
    d_val: f32,
    scale: f32,
    eff_len: usize,
) {
    let chunks = eff_len / 4;
    let inv_l = 1.0_f32 / l_val.max(1e-38);
    let coeff = (16.0_f32 * scale) * inv_l;

    let max_v = vdupq_n_f32(m_val);
    let inv_l_v = vdupq_n_f32(inv_l);
    let coeff_v = vdupq_n_f32(coeff);
    let d_v = vdupq_n_f32(d_val);
    let scale_v = vdupq_n_f32(scale);
    let one_v = vdupq_n_f32(1.0_f32);
    let zero_v = vdupq_n_f32(0.0_f32);
    let inf_v = vdupq_n_f32(f32::INFINITY);
    let mut sum_ds_v = zero_v;

    for c in 0..chunks {
        let sp_ptr = scores_to_p.as_mut_ptr().add(c * 4);
        let dd_ptr = dp_to_ds.as_mut_ptr().add(c * 4);
        let (p_val, ds) = eval_bwd_vec_neon(
            vld1q_f32(sp_ptr),
            vld1q_f32(dd_ptr),
            max_v,
            inv_l_v,
            coeff_v,
            d_v,
            scale_v,
            one_v,
            zero_v,
            inf_v,
        );
        vst1q_f32(sp_ptr, p_val);
        vst1q_f32(dd_ptr, ds);
        sum_ds_v = vaddq_f32(sum_ds_v, ds);
    }

    let mut sum_ds = hsum_f32_neon(sum_ds_v);
    for j in (chunks * 4)..eff_len {
        let (p_val, ds_val) = bwd_elem_scalar(
            scores_to_p[j],
            dp_to_ds[j],
            m_val,
            inv_l,
            coeff,
            d_val,
            scale,
        );
        scores_to_p[j] = p_val;
        dp_to_ds[j] = ds_val;
        sum_ds += ds_val;
    }

    if let Ok(idx) = usize::try_from(m_idx)
        && idx < eff_len
    {
        dp_to_ds[idx] -= sum_ds;
    }
}
