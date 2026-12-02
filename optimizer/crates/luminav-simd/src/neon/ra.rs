#[cfg(target_arch = "aarch64")]
use std::arch::aarch64::{
    float32x4_t, vabsq_f32, vadd_f32, vaddq_f32, vbslq_f32, vcgeq_f32, vcgtq_f32, vcltq_f32,
    vdivq_f32, vdupq_n_f32, vdupq_n_u32, vfmaq_f32, vfmsq_f32, vget_high_f32, vget_lane_f32,
    vget_low_f32, vld1q_f32, vmulq_f32, vst1q_f32, vsubq_f32,
};

#[cfg(target_arch = "aarch64")]
use crate::common::ra_norm_terms_neon;
#[cfg(target_arch = "aarch64")]
use crate::ra::{ra_swiglu_gate_scalar, ra_tanh_eval_scalar};
#[cfg(target_arch = "aarch64")]
use crate::ra_act_bwd::{
    ra_glu_bwd_scalar_elem, ra_swiglu_bwd_scalar_elem, ra_tanh_bwd_scalar_elem,
};

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
#[inline]
unsafe fn hsum_f32_neon(v: float32x4_t) -> f32 {
    let sum2 = vadd_f32(vget_low_f32(v), vget_high_f32(v));
    vget_lane_f32::<0>(sum2) + vget_lane_f32::<1>(sum2)
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
pub(crate) unsafe fn ra_norm_slice_neon(
    input: &[f32],
    output: &mut [f32],
    weight: Option<&[f32]>,
    bias: Option<&[f32]>,
    eps: f32,
) {
    let len = input.len();
    let chunks = len / 4;
    let mut sum_vec = vdupq_n_f32(0.0_f32);

    for c in 0..chunks {
        let off = c * 4;
        let v = vld1q_f32(input.as_ptr().add(off));
        sum_vec = vaddq_f32(sum_vec, vabsq_f32(v));
    }

    let mut total_sum = hsum_f32_neon(sum_vec);
    for &x in &input[(chunks * 4)..len] {
        total_sum += x.abs();
    }

    let l1_mean = if total_sum.is_finite() {
        total_sum / (len as f32)
    } else {
        let sum_f64: f64 = input.iter().map(|&x| f64::from(x.abs())).sum();
        (sum_f64 / (len as f64)) as f32
    };
    let inv_scale = 1.0_f32 / (l1_mean + eps);
    let inv_scale_vec = vdupq_n_f32(inv_scale);

    for c in 0..chunks {
        let off = c * 4;
        let x = vld1q_f32(input.as_ptr().add(off));
        let mut scaled = vmulq_f32(x, inv_scale_vec);
        if let Some(w) = weight {
            scaled = vmulq_f32(scaled, vld1q_f32(w.as_ptr().add(off)));
        }
        if let Some(b) = bias {
            scaled = vaddq_f32(scaled, vld1q_f32(b.as_ptr().add(off)));
        }
        vst1q_f32(output.as_mut_ptr().add(off), scaled);
    }

    for i in (chunks * 4)..len {
        let mut val = input[i] * inv_scale;
        if let Some(w) = weight {
            val *= w[i];
        }
        if let Some(b) = bias {
            val += b[i];
        }
        output[i] = val;
    }
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
pub(crate) unsafe fn ra_tanh_slice_neon(input: &[f32], output: &mut [f32], b: f32) {
    let len = input.len();
    let chunks = len / 4;
    let b_vec = vdupq_n_f32(b);
    let one_vec = vdupq_n_f32(1.0_f32);
    let inf_vec = vdupq_n_f32(f32::INFINITY);
    let sign_mask = vdupq_n_u32(0x8000_0000_u32);

    for c in 0..chunks {
        let off = c * 4;
        let x = vld1q_f32(input.as_ptr().add(off));
        let (ub, ua, uz) = ra_norm_terms_neon(x, b_vec, one_vec, inf_vec, sign_mask);
        let ub_plus_ua = vaddq_f32(ub, ua);
        let num = vmulq_f32(vmulq_f32(b_vec, ub_plus_ua), uz);
        let den = vfmaq_f32(vmulq_f32(ub, ub_plus_ua), ua, ua);
        vst1q_f32(output.as_mut_ptr().add(off), vdivq_f32(num, den));
    }
    for i in (chunks * 4)..len {
        output[i] = ra_tanh_eval_scalar(input[i], b);
    }
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
pub(crate) unsafe fn ra_swiglu_slice_neon(gate: &[f32], up: &[f32], output: &mut [f32], b: f32) {
    let len = gate.len();
    let chunks = len / 4;
    let b_vec = vdupq_n_f32(b);
    let half_vec = vdupq_n_f32(0.5_f32);
    let half_b_vec = vdupq_n_f32(0.5_f32 * b);
    let one_vec = vdupq_n_f32(1.0_f32);
    let inf_vec = vdupq_n_f32(f32::INFINITY);
    let zero_vec = vdupq_n_f32(0.0_f32);
    let sign_mask = vdupq_n_u32(0x8000_0000_u32);

    for c in 0..chunks {
        let off = c * 4;
        let z = vld1q_f32(gate.as_ptr().add(off));
        let u = vld1q_f32(up.as_ptr().add(off));
        let (ub, ua, uz) = ra_norm_terms_neon(z, b_vec, one_vec, inf_vec, sign_mask);
        let dn = vfmaq_f32(vmulq_f32(ub, vaddq_f32(ub, ua)), ua, ua);
        let inv_dn = vdivq_f32(one_vec, dn);
        let q = vmulq_f32(vmulq_f32(half_vec, vmulq_f32(ub, ub)), inv_dn);
        let pos_s = vmulq_f32(z, vsubq_f32(one_vec, q));
        let neg_s = vmulq_f32(vmulq_f32(vmulq_f32(half_b_vec, ub), uz), inv_dn);
        let s = vbslq_f32(vcgeq_f32(z, zero_vec), pos_s, neg_s);
        vst1q_f32(output.as_mut_ptr().add(off), vmulq_f32(s, u));
    }
    for i in (chunks * 4)..len {
        output[i] = ra_swiglu_gate_scalar(gate[i], b) * up[i];
    }
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
pub(crate) unsafe fn ra_glu_slice_neon(gate: &[f32], up: &[f32], output: &mut [f32], b: f32) {
    let len = gate.len();
    let chunks = len / 4;
    let b_vec = vdupq_n_f32(b);
    let one_vec = vdupq_n_f32(1.0_f32);
    let inf_vec = vdupq_n_f32(f32::INFINITY);
    let sign_mask = vdupq_n_u32(0x8000_0000_u32);

    for c in 0..chunks {
        let off = c * 4;
        let z = vld1q_f32(gate.as_ptr().add(off));
        let u = vld1q_f32(up.as_ptr().add(off));
        let (ub, ua, uz) = ra_norm_terms_neon(z, b_vec, one_vec, inf_vec, sign_mask);
        let ub_plus_ua = vaddq_f32(ub, ua);
        let num = vmulq_f32(vmulq_f32(b_vec, ub_plus_ua), uz);
        let den = vfmaq_f32(vmulq_f32(ub, ub_plus_ua), ua, ua);
        let ra_t = vdivq_f32(num, den);
        vst1q_f32(output.as_mut_ptr().add(off), vmulq_f32(ra_t, u));
    }
    for i in (chunks * 4)..len {
        output[i] = ra_tanh_eval_scalar(gate[i], b) * up[i];
    }
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
#[allow(clippy::too_many_arguments)]
pub(crate) unsafe fn ra_norm_bwd_row_neon(
    gy: &[f32],
    x: &[f32],
    weight: Option<&[f32]>,
    dx: &mut [f32],
    mut dw_acc: Option<&mut [f32]>,
    mut db_acc: Option<&mut [f32]>,
    eps: f32,
) {
    let len = x.len();
    let chunks = len / 4;
    let zero_vec = vdupq_n_f32(0.0_f32);
    let one_vec = vdupq_n_f32(1.0_f32);

    // Pass 1: accumulate mean(|x|) with inv_len scaling to avoid overflow on large finite |x|.
    let inv_len = 1.0_f32 / (len as f32);
    let inv_len_v = vdupq_n_f32(inv_len);
    let mut mean_abs_v = zero_vec;
    for c in 0..chunks {
        let off = c * 4;
        let xv = vld1q_f32(x.as_ptr().add(off));
        mean_abs_v = vfmaq_f32(mean_abs_v, vabsq_f32(xv), inv_len_v);
    }
    let mut mean_abs = hsum_f32_neon(mean_abs_v);
    for &xi in &x[(chunks * 4)..len] {
        mean_abs += xi.abs() * inv_len;
    }

    let inv_denom = 1.0_f32 / (mean_abs + eps);
    let inv_d_vec = vdupq_n_f32(inv_denom);

    // Pass 2: accumulate mean(dy_w * x_hat) where x_hat = x * inv_denom is O(1).
    let mut c_acc_v = zero_vec;
    for c in 0..chunks {
        let off = c * 4;
        let xv = vld1q_f32(x.as_ptr().add(off));
        let gyv = vld1q_f32(gy.as_ptr().add(off));
        let dyw = match weight {
            Some(w) => vmulq_f32(gyv, vld1q_f32(w.as_ptr().add(off))),
            None => gyv,
        };
        let x_hat = vmulq_f32(xv, inv_d_vec);
        c_acc_v = vfmaq_f32(c_acc_v, dyw, vmulq_f32(x_hat, inv_len_v));
    }
    let mut c_val = hsum_f32_neon(c_acc_v);
    for i in (chunks * 4)..len {
        let dyw = match weight {
            Some(w) => gy[i] * w[i],
            None => gy[i],
        };
        c_val += dyw * (x[i] * inv_denom) * inv_len;
    }
    let c_vec = vdupq_n_f32(c_val);

    for c in 0..chunks {
        let off = c * 4;
        let xv = vld1q_f32(x.as_ptr().add(off));
        let gyv = vld1q_f32(gy.as_ptr().add(off));
        let dyw = match weight {
            Some(w) => vmulq_f32(gyv, vld1q_f32(w.as_ptr().add(off))),
            None => gyv,
        };
        let gt0 = vbslq_f32(vcgtq_f32(xv, zero_vec), one_vec, zero_vec);
        let lt0 = vbslq_f32(vcltq_f32(xv, zero_vec), one_vec, zero_vec);
        let sgn = vsubq_f32(gt0, lt0);
        let dxv = vmulq_f32(inv_d_vec, vfmsq_f32(dyw, sgn, c_vec));
        vst1q_f32(dx.as_mut_ptr().add(off), dxv);

        if let Some(ref mut dw) = dw_acc {
            let x_hat = vmulq_f32(xv, inv_d_vec);
            let cur = vld1q_f32(dw.as_ptr().add(off));
            vst1q_f32(dw.as_mut_ptr().add(off), vfmaq_f32(cur, gyv, x_hat));
        }
        if let Some(ref mut db) = db_acc {
            let cur = vld1q_f32(db.as_ptr().add(off));
            vst1q_f32(db.as_mut_ptr().add(off), vaddq_f32(cur, gyv));
        }
    }
    for i in (chunks * 4)..len {
        let xi = x[i];
        let gyi = gy[i];
        let dyw = match weight {
            Some(w) => gyi * w[i],
            None => gyi,
        };
        let sgn = if xi > 0.0_f32 {
            1.0_f32
        } else if xi < 0.0_f32 {
            -1.0_f32
        } else {
            0.0_f32
        };
        dx[i] = inv_denom * (dyw - sgn * c_val);
        if let Some(ref mut dw) = dw_acc {
            dw[i] += gyi * (xi * inv_denom);
        }
        if let Some(ref mut db) = db_acc {
            db[i] += gyi;
        }
    }
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
pub(crate) unsafe fn ra_tanh_bwd_chunk_neon(
    grad_out: &[f32],
    input: &[f32],
    dx: &mut [f32],
    b: f32,
) {
    let len = input.len();
    let chunks = len / 4;
    let b_vec = vdupq_n_f32(b);
    let one_vec = vdupq_n_f32(1.0_f32);
    let two_vec = vdupq_n_f32(2.0_f32);
    let inf_vec = vdupq_n_f32(f32::INFINITY);
    let sign_mask = vdupq_n_u32(0x8000_0000_u32);

    for c in 0..chunks {
        let off = c * 4;
        let g = vld1q_f32(grad_out.as_ptr().add(off));
        let x = vld1q_f32(input.as_ptr().add(off));
        let (ub, ua, _) = ra_norm_terms_neon(x, b_vec, one_vec, inf_vec, sign_mask);
        let dn = vfmaq_f32(vmulq_f32(ub, vaddq_f32(ub, ua)), ua, ua);
        let inv_dn = vdivq_f32(one_vec, dn);
        let ub2 = vmulq_f32(ub, ub);
        let ub3 = vmulq_f32(ub2, ub);
        let factor = vfmaq_f32(ub, two_vec, ua);
        let inv_dn2 = vmulq_f32(inv_dn, inv_dn);
        let deriv = vmulq_f32(vmulq_f32(ub3, factor), inv_dn2);
        vst1q_f32(dx.as_mut_ptr().add(off), vmulq_f32(g, deriv));
    }
    for i in (chunks * 4)..len {
        dx[i] = ra_tanh_bwd_scalar_elem(grad_out[i], input[i], b);
    }
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
pub(crate) unsafe fn ra_swiglu_bwd_chunk_neon(
    grad_out: &[f32],
    gate: &[f32],
    up: &[f32],
    dgate: &mut [f32],
    dup: &mut [f32],
    b: f32,
) {
    let len = gate.len();
    let chunks = len / 4;
    let b_vec = vdupq_n_f32(b);
    let half_vec = vdupq_n_f32(0.5_f32);
    let half_b_vec = vdupq_n_f32(0.5_f32 * b);
    let one_vec = vdupq_n_f32(1.0_f32);
    let two_vec = vdupq_n_f32(2.0_f32);
    let inf_vec = vdupq_n_f32(f32::INFINITY);
    let zero_vec = vdupq_n_f32(0.0_f32);
    let sign_mask = vdupq_n_u32(0x8000_0000_u32);

    for c in 0..chunks {
        let off = c * 4;
        let g = vld1q_f32(grad_out.as_ptr().add(off));
        let z = vld1q_f32(gate.as_ptr().add(off));
        let u = vld1q_f32(up.as_ptr().add(off));
        let (ub, ua, uz) = ra_norm_terms_neon(z, b_vec, one_vec, inf_vec, sign_mask);
        let ub2 = vmulq_f32(ub, ub);
        let ua2 = vmulq_f32(ua, ua);
        let dn = vfmaq_f32(ua2, ub, vaddq_f32(ub, ua));
        let inv_dn = vdivq_f32(one_vec, dn);
        let q = vmulq_f32(vmulq_f32(half_vec, ub2), inv_dn);
        let sigma_pos = vsubq_f32(one_vec, q);

        let pos_s = vmulq_f32(z, sigma_pos);
        let neg_s = vmulq_f32(vmulq_f32(vmulq_f32(half_b_vec, ub), uz), inv_dn);
        let pos_ds = vfmaq_f32(
            sigma_pos,
            vmulq_f32(vmulq_f32(q, ua), vfmaq_f32(ub, two_vec, ua)),
            inv_dn,
        );
        let neg_ds = vmulq_f32(vmulq_f32(q, vsubq_f32(ub2, ua2)), inv_dn);

        let ge_zero = vcgeq_f32(z, zero_vec);
        let s = vbslq_f32(ge_zero, pos_s, neg_s);
        let ds_dz = vbslq_f32(ge_zero, pos_ds, neg_ds);

        vst1q_f32(
            dgate.as_mut_ptr().add(off),
            vmulq_f32(vmulq_f32(g, u), ds_dz),
        );
        vst1q_f32(dup.as_mut_ptr().add(off), vmulq_f32(g, s));
    }
    for i in (chunks * 4)..len {
        let (dg, du) = ra_swiglu_bwd_scalar_elem(grad_out[i], gate[i], up[i], b);
        dgate[i] = dg;
        dup[i] = du;
    }
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
pub(crate) unsafe fn ra_glu_bwd_chunk_neon(
    grad_out: &[f32],
    gate: &[f32],
    up: &[f32],
    dgate: &mut [f32],
    dup: &mut [f32],
    b: f32,
) {
    let len = gate.len();
    let chunks = len / 4;
    let b_vec = vdupq_n_f32(b);
    let one_vec = vdupq_n_f32(1.0_f32);
    let two_vec = vdupq_n_f32(2.0_f32);
    let inf_vec = vdupq_n_f32(f32::INFINITY);
    let sign_mask = vdupq_n_u32(0x8000_0000_u32);

    for c in 0..chunks {
        let off = c * 4;
        let g = vld1q_f32(grad_out.as_ptr().add(off));
        let z = vld1q_f32(gate.as_ptr().add(off));
        let u = vld1q_f32(up.as_ptr().add(off));
        let (ub, ua, uz) = ra_norm_terms_neon(z, b_vec, one_vec, inf_vec, sign_mask);
        let ub_plus_ua = vaddq_f32(ub, ua);
        let dn = vfmaq_f32(vmulq_f32(ub, ub_plus_ua), ua, ua);
        let inv_dn = vdivq_f32(one_vec, dn);

        let ra_t = vmulq_f32(vmulq_f32(vmulq_f32(b_vec, ub_plus_ua), uz), inv_dn);
        let ub2 = vmulq_f32(ub, ub);
        let ub3 = vmulq_f32(ub2, ub);
        let deriv = vmulq_f32(
            vmulq_f32(ub3, vfmaq_f32(ub, two_vec, ua)),
            vmulq_f32(inv_dn, inv_dn),
        );
        vst1q_f32(
            dgate.as_mut_ptr().add(off),
            vmulq_f32(vmulq_f32(g, u), deriv),
        );
        vst1q_f32(dup.as_mut_ptr().add(off), vmulq_f32(g, ra_t));
    }
    for i in (chunks * 4)..len {
        let (dg, du) = ra_glu_bwd_scalar_elem(grad_out[i], gate[i], up[i], b);
        dgate[i] = dg;
        dup[i] = du;
    }
}

#[cfg(all(test, target_arch = "aarch64"))]
mod tests {
    use super::*;
    use crate::ra::{
        ra_glu_slice_scalar, ra_norm_slice_scalar, ra_swiglu_slice_scalar, ra_tanh_slice_scalar,
    };
    use crate::ra_norm_bwd::ra_norm_bwd_row_scalar;

    fn assert_close_or_both_nan(a: f32, b: f32, tol: f32, label: &str) {
        if a == b || (a.is_nan() && b.is_nan()) {
            return;
        }
        assert!(
            (a - b).abs() <= tol,
            "{label}: neon={a} scalar={b} diff={}",
            (a - b).abs()
        );
    }

    #[test]
    fn test_neon_ra_fwd_and_bwd_match_scalar_including_edges() {
        let mut x = vec![
            -100.0_f32,
            -2.5,
            -0.1,
            0.0,
            0.1,
            2.5,
            100.0,
            f32::INFINITY,
            f32::NEG_INFINITY,
            f32::NAN,
            1.0e20,
            -1.0e20,
            0.75,
        ];
        let u: Vec<f32> = (0..x.len()).map(|i| (i as f32 - 5.0) * 0.3).collect();
        let g: Vec<f32> = (0..x.len()).map(|i| (i as f32 - 6.0) * 0.2).collect();
        let n = x.len();

        let (mut tn, mut ts) = (vec![0.0; n], vec![0.0; n]);
        unsafe { ra_tanh_slice_neon(&x, &mut tn, 1.5) };
        ra_tanh_slice_scalar(&x, &mut ts, 1.5);
        for i in 0..n {
            assert_close_or_both_nan(tn[i], ts[i], 1e-6, "ra_tanh");
        }

        let (mut sn, mut ss) = (vec![0.0; n], vec![0.0; n]);
        unsafe { ra_swiglu_slice_neon(&x, &u, &mut sn, 1.5) };
        ra_swiglu_slice_scalar(&x, &u, &mut ss, 1.5);
        for i in 0..n {
            assert_close_or_both_nan(sn[i], ss[i], 1e-5, "ra_swiglu");
        }

        let (mut gn, mut gs) = (vec![0.0; n], vec![0.0; n]);
        unsafe { ra_glu_slice_neon(&x, &u, &mut gn, 1.5) };
        ra_glu_slice_scalar(&x, &u, &mut gs, 1.5);
        for i in 0..n {
            assert_close_or_both_nan(gn[i], gs[i], 1e-5, "ra_glu");
        }

        let (mut dxn, mut dxs) = (vec![0.0; n], vec![0.0; n]);
        unsafe { ra_tanh_bwd_chunk_neon(&g, &x, &mut dxn, 1.5) };
        for i in 0..n {
            dxs[i] = ra_tanh_bwd_scalar_elem(g[i], x[i], 1.5);
            assert_close_or_both_nan(dxn[i], dxs[i], 1e-6, "ra_tanh_bwd");
        }

        let (mut dgn, mut dun) = (vec![0.0; n], vec![0.0; n]);
        unsafe { ra_swiglu_bwd_chunk_neon(&g, &x, &u, &mut dgn, &mut dun, 1.5) };
        for i in 0..n {
            let (dgs, dus) = ra_swiglu_bwd_scalar_elem(g[i], x[i], u[i], 1.5);
            assert_close_or_both_nan(dgn[i], dgs, 1e-5, "ra_swiglu_bwd_dg");
            assert_close_or_both_nan(dun[i], dus, 1e-5, "ra_swiglu_bwd_du");
        }

        unsafe { ra_glu_bwd_chunk_neon(&g, &x, &u, &mut dgn, &mut dun, 1.5) };
        for i in 0..n {
            let (dgs, dus) = ra_glu_bwd_scalar_elem(g[i], x[i], u[i], 1.5);
            assert_close_or_both_nan(dgn[i], dgs, 1e-5, "ra_glu_bwd_dg");
            assert_close_or_both_nan(dun[i], dus, 1e-5, "ra_glu_bwd_du");
        }

        // Finite non-multiple-of-4 vector for RaNorm forward and backward parity.
        x = (0..19).map(|i| ((i as f32) - 9.0) * 0.4).collect();
        let w: Vec<f32> = (0..19).map(|i| 0.8 + (i % 4) as f32 * 0.1).collect();
        let b: Vec<f32> = (0..19).map(|i| (i as f32) * 0.05).collect();
        let gy: Vec<f32> = (0..19).map(|i| ((i % 7) as f32 - 3.0) * 0.25).collect();
        let (mut nn, mut ns) = (vec![0.0; 19], vec![0.0; 19]);
        unsafe { ra_norm_slice_neon(&x, &mut nn, Some(&w), Some(&b), 1e-6) };
        ra_norm_slice_scalar(&x, &mut ns, Some(&w), Some(&b), 1e-6);
        for i in 0..19 {
            assert_close_or_both_nan(nn[i], ns[i], 1e-5, "ra_norm");
        }

        let (mut dx_n, mut dw_n, mut db_n) = (vec![0.0; 19], vec![0.0; 19], vec![0.0; 19]);
        let (mut dx_s, mut dw_s, mut db_s) = (vec![0.0; 19], vec![0.0; 19], vec![0.0; 19]);
        unsafe {
            ra_norm_bwd_row_neon(
                &gy,
                &x,
                Some(&w),
                &mut dx_n,
                Some(&mut dw_n),
                Some(&mut db_n),
                1e-6,
            );
        }
        ra_norm_bwd_row_scalar(
            &gy,
            &x,
            Some(&w),
            &mut dx_s,
            Some(&mut dw_s),
            Some(&mut db_s),
            1e-6,
        );
        for i in 0..19 {
            assert_close_or_both_nan(dx_n[i], dx_s[i], 1e-5, "ra_norm_bwd_dx");
            assert_close_or_both_nan(dw_n[i], dw_s[i], 1e-5, "ra_norm_bwd_dw");
            assert_close_or_both_nan(db_n[i], db_s[i], 1e-5, "ra_norm_bwd_db");
        }
    }
}
