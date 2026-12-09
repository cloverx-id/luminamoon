use crate::config::{BoundType, DTypeMode, LuminaVConfig};
#[allow(deprecated)]
pub use crate::deprecated::{clamp_defect, tanh_pade_f32, temper_belief_defect};
use crate::state::ScratchBuffer;

#[inline]
pub fn sanitize_gradient(g: f32) -> f32 {
    if g.is_finite() && g.abs() < 1.0e38_f32 {
        g.clamp(-1.0e18_f32, 1.0e18_f32)
    } else {
        0.0_f32
    }
}

#[inline]
pub fn clamp_residual(d: f32) -> f32 {
    d.clamp(-1.0e18_f32, 1.0e18_f32)
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BiasCorrectionCoeffs {
    pub bc1_nes: f32,
    pub bc2: f32,
    pub inv_sqrt_bc2_prev: f32,
    pub c1: f32,
    pub c2: f32,
    pub effective_eps: f32,
}

#[inline]
fn one_minus_pow(base: f64, exp: u64) -> f64 {
    if exp <= (i32::MAX as u64) {
        1.0_f64 - base.powi(exp as i32)
    } else {
        1.0_f64 - base.powf(exp as f64)
    }
}

#[inline]
pub fn compute_bias_correction(
    step: u64,
    beta1: f32,
    beta2: f32,
    eps: f32,
    tau: f32,
    dtype_mode: DTypeMode,
) -> BiasCorrectionCoeffs {
    let safe_step = step.max(1);
    let _ = dtype_mode;
    let effective_eps = eps;
    let bc1_nes_f64 = one_minus_pow(f64::from(beta1), safe_step + 1);
    let bc2_f64 = one_minus_pow(f64::from(beta2), safe_step).max(1.0e-15_f64);
    let tau_f64 = f64::from(tau);
    BiasCorrectionCoeffs {
        bc1_nes: bc1_nes_f64 as f32,
        bc2: bc2_f64 as f32,
        inv_sqrt_bc2_prev: compute_inv_sqrt_bc2_prev(safe_step, beta2),
        c1: ((bc1_nes_f64 * tau_f64) / bc2_f64.sqrt()) as f32,
        c2: (f64::from(effective_eps) * bc1_nes_f64 * tau_f64) as f32,
        effective_eps,
    }
}

#[inline]
pub fn compute_t2_sigma_coeff(step: u64, beta2: f32, lam: f32) -> f32 {
    let bc2 = one_minus_pow(f64::from(beta2), step.max(1)).max(1.0e-15_f64) as f32;
    (0.5_f32 * lam) / bc2.max(1.0e-15_f32).sqrt()
}

#[inline]
pub fn compute_inv_sqrt_bc2_prev(step: u64, beta2: f32) -> f32 {
    if step <= 1 {
        return 0.0_f32;
    }
    (1.0_f64
        / one_minus_pow(f64::from(beta2), step - 1)
            .max(1.0e-15_f64)
            .sqrt()) as f32
}

#[inline]
pub fn temper_residual(
    abs_d: f32,
    v_prev: f32,
    m_prev: f32,
    inv_sqrt_bc2_prev: f32,
    variance_temper: f32,
    eps: f32,
) -> f32 {
    let sigma_prev = v_prev.max(0.0_f32).sqrt() * inv_sqrt_bc2_prev;
    let scale_ref = sigma_prev.max(m_prev.abs());
    apply_rational_bound(abs_d, variance_temper.mul_add(scale_ref, eps))
}

#[inline]
pub fn apply_rpm_pair(
    m0: f32,
    m1: f32,
    g0: f32,
    g1: f32,
    one_minus_beta1: f32,
    eps: f32,
) -> (f32, f32) {
    // Rescale by pair infinity-norms so large finite m*g never overflows to Inf/Inf = NaN.
    let sm = m0.abs().max(m1.abs());
    let sg = g0.abs().max(g1.abs());
    if sm == 0.0_f32 || sg == 0.0_f32 {
        return (m0, m1);
    }
    let eps_scaled = (eps / sm) / sg;
    if !eps_scaled.is_finite() {
        return (m0, m1);
    }
    let nm0 = m0 / sm;
    let nm1 = m1 / sm;
    let ng0 = g0 / sg;
    let ng1 = g1 / sg;
    let c = nm0 * ng1 - nm1 * ng0;
    let d = nm0 * ng0 + nm1 * ng1;
    let s = (one_minus_beta1 * c) / (2.0_f32 * d.abs() + c.abs() + eps_scaled);
    let s2 = s * s;
    let inv = 1.0_f32 / (1.0_f32 + s2);
    let c_rot = (1.0_f32 - s2) * inv;
    let s_rot = (2.0_f32 * s) * inv;
    (m0 * c_rot - m1 * s_rot, m0 * s_rot + m1 * c_rot)
}

#[inline]
pub fn apply_decoupled_weight_decay(
    p_init: f32,
    step_val: f32,
    lr_wd: f32,
    cautious_wd: bool,
) -> f32 {
    if lr_wd == 0.0_f32 {
        p_init
    } else if cautious_wd {
        // Direct sign comparison avoids float32 underflow of step_val * p_init to -0.0 >= 0.0.
        if (step_val >= 0.0_f32 && p_init >= 0.0_f32) || (step_val <= 0.0_f32 && p_init <= 0.0_f32)
        {
            (-lr_wd).mul_add(p_init, p_init)
        } else {
            p_init
        }
    } else {
        (-lr_wd).mul_add(p_init, p_init)
    }
}

// Degree-(13, 6) minimax rational approximation of tanh(x) on [-7.9988117, 7.9988117].
// Adapted from LLVM/MLIR TanhApproximation (Apache-2.0 WITH LLVM-exception); coefficients
// originate from Eigen's generic_fast_tanh_float (see NOTICE).
#[inline]
pub fn tanh_minimax_f32(x_in: f32) -> f32 {
    if x_in.is_nan() {
        return f32::NAN;
    }
    const CLAMP_HI: f32 = 7.998_811_7_f32;
    const CLAMP_LO: f32 = -7.998_811_7_f32;

    const ALPHA_13: f32 = -2.760_768_4e-16_f32;
    const ALPHA_11: f32 = 2.000_188e-13_f32;
    const ALPHA_9: f32 = -8.604_672e-11_f32;
    const ALPHA_7: f32 = 5.122_297e-8_f32;
    const ALPHA_5: f32 = 1.485_722_4e-5_f32;
    const ALPHA_3: f32 = 6.372_619_3e-4_f32;
    const ALPHA_1: f32 = 4.893_524_6e-3_f32;

    const BETA_6: f32 = 1.198_258_4e-6_f32;
    const BETA_4: f32 = 1.185_347_1e-4_f32;
    const BETA_2: f32 = 2.268_434_6e-3_f32;
    const BETA_0: f32 = 4.893_524_6e-3_f32;

    let x = x_in.clamp(CLAMP_LO, CLAMP_HI);
    let x2 = x * x;

    let mut p = ALPHA_13.mul_add(x2, ALPHA_11);
    let mut q = BETA_6.mul_add(x2, BETA_4);
    p = p.mul_add(x2, ALPHA_9);
    q = q.mul_add(x2, BETA_2);
    p = p.mul_add(x2, ALPHA_7);
    q = q.mul_add(x2, BETA_0);
    p = p.mul_add(x2, ALPHA_5);
    p = p.mul_add(x2, ALPHA_3);
    p = p.mul_add(x2, ALPHA_1);

    (x * p) / q
}

#[inline]
pub fn compute_cautious_scale(mask_sum: f32, total_elements: f32, clamp_min: f32) -> f32 {
    let denom = total_elements.max(1.0_f32);
    let m_bar = (mask_sum / denom).clamp(clamp_min, 1.0_f32);
    1.0_f32 / m_bar
}

#[inline]
pub fn compute_slice_l2_norm_f64(slice: &[f32]) -> f64 {
    let mut sum = 0.0_f64;
    for &x in slice {
        let v = f64::from(x);
        sum += v * v;
    }
    sum.sqrt()
}

#[inline]
pub fn compute_radial_bound_scale(
    u_sq_sum: f32,
    p_sq_sum: f32,
    cautious_scale: f32,
    lr: f32,
    bound_ratio: f32,
) -> f32 {
    let norm_p = p_sq_sum.max(0.0_f32).sqrt();
    let norm_delta = u_sq_sum.max(0.0_f32).sqrt() * cautious_scale;
    let r = (lr * norm_delta) / (bound_ratio * norm_p.max(1.0_f32)).max(1.0e-12_f32);
    if !r.is_finite() {
        0.0_f32
    } else if r < 1.0e-4_f32 {
        1.0_f32
    } else {
        tanh_minimax_f32(r) / r.max(1.0e-8_f32)
    }
}

#[inline]
pub fn compute_radial_bound_scale_from_norm_p(
    u_sq_sum: f32,
    norm_p: f64,
    cautious_scale: f32,
    lr: f32,
    bound_ratio: f32,
) -> f32 {
    let norm_delta = f64::from(u_sq_sum.max(0.0_f32).sqrt()) * f64::from(cautious_scale);
    let r = (f64::from(lr) * norm_delta)
        / (f64::from(bound_ratio) * norm_p.max(1.0_f64)).max(1.0e-12_f64);
    if !r.is_finite() {
        0.0_f32
    } else if r < 1.0e-4_f64 {
        1.0_f32
    } else {
        (f64::from(tanh_minimax_f32(r as f32)) / r.max(1.0e-8_f64)) as f32
    }
}

#[inline]
pub fn compute_radial_bound_scale_t2(
    u_sq_sum: f32,
    p_sq_sum: f32,
    cautious_scale: f32,
    lr: f32,
    bound_ratio: f32,
) -> f32 {
    let norm_p = p_sq_sum.max(0.0_f32).sqrt();
    let norm_delta = u_sq_sum.max(0.0_f32).sqrt() * cautious_scale;
    let r = (lr * norm_delta) / (bound_ratio * norm_p.max(1.0_f32)).max(1.0e-12_f32);
    if !r.is_finite() {
        0.0_f32
    } else if r > 1.0e8_f32 {
        1.0_f32 / r
    } else {
        (1.0_f32 + r) / r.mul_add(r, 1.0_f32 + r)
    }
}

#[inline]
pub fn compute_radial_bound_scale_t2_from_norm_p(
    u_sq_sum: f32,
    norm_p: f64,
    cautious_scale: f32,
    lr: f32,
    bound_ratio: f32,
) -> f32 {
    let norm_delta = f64::from(u_sq_sum.max(0.0_f32).sqrt()) * f64::from(cautious_scale);
    let r = (f64::from(lr) * norm_delta)
        / (f64::from(bound_ratio) * norm_p.max(1.0_f64)).max(1.0e-12_f64);
    if !r.is_finite() {
        0.0_f32
    } else if r > 1.0e8_f64 {
        (1.0_f64 / r) as f32
    } else {
        ((1.0_f64 + r) / r.mul_add(r, 1.0_f64 + r)) as f32
    }
}

#[inline]
pub fn apply_rational_bound(step_val: f32, bound: f32) -> f32 {
    if step_val.is_nan() || bound.is_nan() {
        return f32::NAN;
    }
    let b = bound.max(0.0_f32);
    let abs_s = step_val.abs();
    let m = b.min(abs_s);
    let big_m = b.max(abs_s);
    let t = if big_m > 0.0_f32 { m / big_m } else { 0.0_f32 };
    let one_plus_t = 1.0_f32 + t;
    let ratio = one_plus_t / t.mul_add(t, one_plus_t);
    (m * ratio).copysign(step_val)
}

#[inline]
pub fn apply_coordinate_bound(step_val: f32, p_init: f32, bound_ratio: f32) -> f32 {
    let b_i = bound_ratio * p_init.abs().hypot(1.0e-2_f32);
    b_i * tanh_minimax_f32(step_val / b_i.max(1.0e-12_f32))
}

#[inline]
pub fn apply_coordinate_bound_t2(step_val: f32, p_init: f32, bound_ratio: f32) -> f32 {
    let b_i = bound_ratio * (p_init.abs() + 1.0e-2_f32);
    apply_rational_bound(step_val, b_i)
}

#[inline]
pub fn apply_fp16_safety_bound(step_val: f32, p_init: f32) -> f32 {
    let b_safe = (p_init.abs() * 0.01_f32).max(1.5e-4_f32);
    b_safe * tanh_minimax_f32(step_val / b_safe)
}

#[inline]
pub fn apply_fp16_safety_bound_t2(step_val: f32, p_init: f32) -> f32 {
    let b_safe = (p_init.abs() * 0.01_f32).max(1.5e-4_f32);
    apply_rational_bound(step_val, b_safe)
}

#[allow(clippy::too_many_arguments)]
#[inline]
pub fn apply_step_bounds(
    step_val: f32,
    p_init: f32,
    bound_mode: BoundType,
    bound_ratio: f32,
    bound_floor: f32,
    bound_scale: f32,
    dtype_mode: DTypeMode,
    is_triangle: bool,
) -> f32 {
    let is_fp16 = dtype_mode == DTypeMode::Float16;
    let b_safe = (p_init.abs() * 0.01_f32).max(1.5e-4_f32);
    match bound_mode {
        BoundType::Coordinate => {
            let b_coord = if is_triangle {
                bound_ratio * (p_init.abs() + bound_floor)
            } else {
                bound_ratio * p_init.abs().hypot(bound_floor)
            };
            let b_eff = if is_fp16 {
                b_coord.min(b_safe)
            } else {
                b_coord
            };
            if is_triangle {
                apply_rational_bound(step_val, b_eff)
            } else {
                b_eff * tanh_minimax_f32(step_val / b_eff.max(1.0e-12_f32))
            }
        }
        BoundType::Radial | BoundType::None => {
            let val = if bound_mode == BoundType::Radial {
                step_val * bound_scale
            } else {
                step_val
            };
            if is_fp16 {
                if is_triangle {
                    apply_rational_bound(val, b_safe)
                } else {
                    b_safe * tanh_minimax_f32(val / b_safe)
                }
            } else {
                val
            }
        }
    }
}

#[inline]
pub fn update_post_step_ema(
    scratch: &mut ScratchBuffer,
    total_elements: f32,
    config: &LuminaVConfig,
) {
    update_post_step_ema_with_norm_p(scratch, total_elements, config, None);
}

#[inline]
pub fn update_post_step_ema_with_norm_p(
    scratch: &mut ScratchBuffer,
    total_elements: f32,
    config: &LuminaVConfig,
    norm_p_f64: Option<f64>,
) {
    let bound_mode = config.effective_bound_type();
    if config.cautious {
        let target_cautious = compute_cautious_scale(
            scratch.mask_sum(),
            total_elements,
            config.cautious_clamp_min,
        );
        let new_cautious = config.ema_decay.mul_add(
            scratch.cautious_scale(),
            (1.0_f32 - config.ema_decay) * target_cautious,
        );
        scratch.set_cautious_scale(new_cautious);
    }

    if bound_mode == BoundType::Radial {
        let c_scale = if config.cautious {
            scratch.cautious_scale()
        } else {
            1.0_f32
        };
        let (u_sq, lr, br) = (scratch.u_sq_sum(), config.lr, config.bound_ratio);
        let is_tri = config.buffer.is_triangle_family();
        let target_bound = match (norm_p_f64, is_tri) {
            (Some(np), true) => {
                compute_radial_bound_scale_t2_from_norm_p(u_sq, np, c_scale, lr, br)
            }
            (Some(np), false) => compute_radial_bound_scale_from_norm_p(u_sq, np, c_scale, lr, br),
            (None, true) => {
                compute_radial_bound_scale_t2(u_sq, scratch.p_sq_sum(), c_scale, lr, br)
            }
            (None, false) => compute_radial_bound_scale(u_sq, scratch.p_sq_sum(), c_scale, lr, br),
        };
        let old_bound = scratch.bound_scale();
        let gamma_eff = if target_bound < old_bound {
            config.ema_decay.min(0.10_f32)
        } else {
            config.ema_decay
        };
        scratch.set_bound_scale(gamma_eff.mul_add(old_bound, (1.0_f32 - gamma_eff) * target_bound));
    }
    scratch.reset_accumulators();
}

#[inline]
pub fn reduce_sum_16(lanes: &[f32; 16]) -> f32 {
    let s4_0 = (lanes[0] + lanes[8]) + (lanes[4] + lanes[12]);
    let s4_1 = (lanes[1] + lanes[9]) + (lanes[5] + lanes[13]);
    let s4_2 = (lanes[2] + lanes[10]) + (lanes[6] + lanes[14]);
    let s4_3 = (lanes[3] + lanes[11]) + (lanes[7] + lanes[15]);
    (s4_0 + s4_2) + (s4_1 + s4_3)
}
