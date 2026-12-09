use crate::math::{clamp_residual, tanh_minimax_f32, temper_residual};

#[deprecated(since = "2.2.0", note = "Renamed to `clamp_residual`.")]
#[inline]
pub fn clamp_defect(d: f32) -> f32 {
    clamp_residual(d)
}

#[deprecated(since = "2.2.0", note = "Renamed to `temper_residual`.")]
#[inline]
pub fn temper_belief_defect(
    abs_d: f32,
    v_prev: f32,
    m_prev: f32,
    inv_sqrt_bc2_prev: f32,
    variance_temper: f32,
    eps: f32,
) -> f32 {
    temper_residual(
        abs_d,
        v_prev,
        m_prev,
        inv_sqrt_bc2_prev,
        variance_temper,
        eps,
    )
}

#[deprecated(
    since = "2.2.0",
    note = "Renamed to `tanh_minimax_f32` (degree-(13, 6) minimax rational approximation, not Pade)."
)]
#[inline]
pub fn tanh_pade_f32(x_in: f32) -> f32 {
    tanh_minimax_f32(x_in)
}
