use luminav_core::{BiasCorrectionCoeffs, BoundType, DTypeMode, LuminaVConfig};

#[derive(Debug, Clone, Copy, Default)]
pub struct ChunkMetrics {
    pub mask_count: u64,
    pub u_sq_sum: f32,
    pub p_sq_sum: f32,
}

impl ChunkMetrics {
    #[inline]
    pub fn combine(self, other: Self) -> Self {
        Self {
            mask_count: self.mask_count + other.mask_count,
            u_sq_sum: self.u_sq_sum + other.u_sq_sum,
            p_sq_sum: self.p_sq_sum + other.p_sq_sum,
        }
    }
}

#[derive(Debug, Clone, Copy)]
pub(crate) struct DualChunkCtx<'a> {
    pub config: &'a LuminaVConfig,
    pub coeffs: &'a BiasCorrectionCoeffs,
    pub dtype_mode: DTypeMode,
    pub state_dtype_mode: DTypeMode,
    pub chunk_offset: usize,
    pub cautious_scale: f32,
    pub bound_scale: f32,
    pub seed_m: i32,
    pub seed_p: i32,
    pub weyl_m: u32,
    pub weyl_v: u32,
    pub weyl_p: u32,
    pub accumulate_metrics: bool,
}

#[derive(Debug, Clone, Copy)]
pub(crate) struct TdclmChunkCtx<'a> {
    pub config: &'a LuminaVConfig,
    pub dtype_mode: DTypeMode,
    pub state_dtype_mode: DTypeMode,
    pub chunk_offset: usize,
    pub cautious_scale: f32,
    pub bound_scale: f32,
    pub seed_m: i32,
    pub seed_p: i32,
    pub weyl_m: u32,
    pub weyl_p: u32,
}

#[derive(Debug, Clone, Copy)]
pub(crate) struct DualParams {
    pub bound_mode: BoundType,
    pub is_t2: bool,
    pub beta1: f32,
    pub one_minus_beta1: f32,
    pub beta2: f32,
    pub one_minus_beta2: f32,
    pub beta1_sq: f32,
    pub one_minus_beta1_sq: f32,
    pub lam1: f32,
    pub c_sigma: f32,
    pub effective_eps: f32,
    pub lr_wd: f32,
    pub use_rtv: bool,
    pub use_rpm: bool,
    pub variance_temper: f32,
    pub inv_sqrt_bc2_prev: f32,
    pub state_dtype_mode: DTypeMode,
}

impl DualParams {
    #[inline]
    pub fn new(
        config: &LuminaVConfig,
        coeffs: &BiasCorrectionCoeffs,
        _dtype_mode: DTypeMode,
        state_dtype_mode: DTypeMode,
    ) -> Self {
        let (beta1, beta2) = config.betas;
        let beta1_sq = beta1 * beta1;
        let use_rtv = config.uses_rtv() && coeffs.inv_sqrt_bc2_prev > 0.0_f32;
        let effective_state_dtype = if state_dtype_mode == DTypeMode::Float16 {
            DTypeMode::BFloat16
        } else {
            state_dtype_mode
        };
        Self {
            bound_mode: config.effective_bound_type(),
            is_t2: config.buffer.is_triangle_family(),
            beta1,
            one_minus_beta1: 1.0_f32 - beta1,
            beta2,
            one_minus_beta2: 1.0_f32 - beta2,
            beta1_sq,
            one_minus_beta1_sq: 1.0_f32 - beta1_sq,
            lam1: 0.5_f32 * config.lam,
            c_sigma: (0.5_f32 * config.lam) / coeffs.bc2.max(1.0e-15_f32).sqrt(),
            effective_eps: config.eps,
            lr_wd: config.lr * config.weight_decay,
            use_rtv,
            use_rpm: config.uses_rpm(),
            variance_temper: config.variance_temper,
            inv_sqrt_bc2_prev: coeffs.inv_sqrt_bc2_prev,
            state_dtype_mode: effective_state_dtype,
        }
    }
}

#[derive(Debug, Clone, Copy)]
pub(crate) struct TdclmParams {
    pub bound_mode: BoundType,
    pub is_t1: bool,
    pub beta1: f32,
    pub one_minus_beta1: f32,
    pub beta1_sq: f32,
    pub one_minus_beta1_sq: f32,
    pub effective_eps: f32,
    pub lr_wd: f32,
    pub use_rpm: bool,
    pub state_dtype_mode: DTypeMode,
}

impl TdclmParams {
    #[inline]
    pub fn new(config: &LuminaVConfig, state_dtype_mode: DTypeMode) -> Self {
        let beta1 = config.betas.0;
        let beta1_sq = beta1 * beta1;
        let effective_state_dtype = if state_dtype_mode == DTypeMode::Float16 {
            DTypeMode::BFloat16
        } else {
            state_dtype_mode
        };
        Self {
            bound_mode: config.effective_bound_type(),
            is_t1: config.buffer.is_triangle_family(),
            beta1,
            one_minus_beta1: 1.0_f32 - beta1,
            beta1_sq,
            one_minus_beta1_sq: 1.0_f32 - beta1_sq,
            effective_eps: config.eps,
            lr_wd: config.lr * config.weight_decay,
            use_rpm: config.uses_rpm(),
            state_dtype_mode: effective_state_dtype,
        }
    }
}

#[inline(always)]
pub(crate) fn ra_norm_terms_scalar(x: f32, b: f32) -> (f32, f32, f32) {
    let abs_x = x.abs();
    if abs_x.is_infinite() {
        return (0.0_f32, 1.0_f32, 1.0_f32.copysign(x));
    }
    let inv_m = 1.0_f32 / b.max(abs_x);
    (b * inv_m, abs_x * inv_m, x * inv_m)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[inline]
pub(crate) unsafe fn ra_norm_terms_avx2(
    z: std::arch::x86_64::__m256,
    b_vec: std::arch::x86_64::__m256,
    one_vec: std::arch::x86_64::__m256,
    inf_vec: std::arch::x86_64::__m256,
    sign_mask: std::arch::x86_64::__m256,
) -> (
    std::arch::x86_64::__m256,
    std::arch::x86_64::__m256,
    std::arch::x86_64::__m256,
) {
    use std::arch::x86_64::*;
    let abs_z = _mm256_andnot_ps(sign_mask, z);
    let is_inf = _mm256_cmp_ps::<_CMP_EQ_OQ>(abs_z, inf_vec);
    let inv_m = _mm256_div_ps(one_vec, _mm256_max_ps(b_vec, abs_z));
    let ub = _mm256_mul_ps(b_vec, inv_m);
    let ua = _mm256_blendv_ps(_mm256_mul_ps(abs_z, inv_m), one_vec, is_inf);
    let sign_one = _mm256_or_ps(_mm256_and_ps(z, sign_mask), one_vec);
    (
        ub,
        ua,
        _mm256_blendv_ps(_mm256_mul_ps(z, inv_m), sign_one, is_inf),
    )
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,fma")]
#[inline]
pub(crate) unsafe fn ra_norm_terms_avx512(
    z: std::arch::x86_64::__m512,
    b_vec: std::arch::x86_64::__m512,
    one_vec: std::arch::x86_64::__m512,
    inf_vec: std::arch::x86_64::__m512,
    sign_mask_i32: std::arch::x86_64::__m512i,
) -> (
    std::arch::x86_64::__m512,
    std::arch::x86_64::__m512,
    std::arch::x86_64::__m512,
) {
    use std::arch::x86_64::*;
    let abs_z = _mm512_abs_ps(z);
    let is_inf = _mm512_cmp_ps_mask::<_CMP_EQ_OQ>(abs_z, inf_vec);
    let inv_m = _mm512_div_ps(one_vec, _mm512_max_ps(b_vec, abs_z));
    let ub = _mm512_mul_ps(b_vec, inv_m);
    let ua = _mm512_mask_mov_ps(_mm512_mul_ps(abs_z, inv_m), is_inf, one_vec);
    let sign_bits = _mm512_and_si512(_mm512_castps_si512(z), sign_mask_i32);
    let sign_one = _mm512_castsi512_ps(_mm512_or_si512(sign_bits, _mm512_castps_si512(one_vec)));
    let uz = _mm512_mask_mov_ps(_mm512_mul_ps(z, inv_m), is_inf, sign_one);
    (ub, ua, uz)
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
#[inline]
pub(crate) unsafe fn ra_norm_terms_neon(
    z: std::arch::aarch64::float32x4_t,
    b_vec: std::arch::aarch64::float32x4_t,
    one_vec: std::arch::aarch64::float32x4_t,
    inf_vec: std::arch::aarch64::float32x4_t,
    sign_mask: std::arch::aarch64::uint32x4_t,
) -> (
    std::arch::aarch64::float32x4_t,
    std::arch::aarch64::float32x4_t,
    std::arch::aarch64::float32x4_t,
) {
    use std::arch::aarch64::*;
    let abs_z = vabsq_f32(z);
    let is_inf = vceqq_f32(abs_z, inf_vec);
    let inv_m = vdivq_f32(one_vec, vmaxq_f32(b_vec, abs_z));
    let ub = vmulq_f32(b_vec, inv_m);
    let ua = vbslq_f32(is_inf, one_vec, vmulq_f32(abs_z, inv_m));
    let sign_one = vreinterpretq_f32_u32(vorrq_u32(
        vandq_u32(vreinterpretq_u32_f32(z), sign_mask),
        vreinterpretq_u32_f32(one_vec),
    ));
    let uz = vbslq_f32(is_inf, sign_one, vmulq_f32(z, inv_m));
    (ub, ua, uz)
}
