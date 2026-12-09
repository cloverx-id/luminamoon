#![deny(warnings)]

pub mod config;
pub mod deprecated;
pub mod math;
pub mod prng;
pub mod reference_cpu;
pub mod state;

use thiserror::Error;

pub use config::{
    BoundType, BufferMode, DTypeMode, ExecutionMode, LuminaVConfig, LuminaVConfigBuilder,
    MasterWeightMode, MomentumType, VarianceType, levenshtein_distance, suggest_closest,
};
#[allow(deprecated)]
pub use deprecated::{clamp_defect, tanh_pade_f32, temper_belief_defect};
pub use math::{
    BiasCorrectionCoeffs, apply_coordinate_bound, apply_coordinate_bound_t2,
    apply_decoupled_weight_decay, apply_fp16_safety_bound, apply_fp16_safety_bound_t2,
    apply_rational_bound, apply_rpm_pair, apply_step_bounds, clamp_residual,
    compute_bias_correction, compute_cautious_scale, compute_inv_sqrt_bc2_prev,
    compute_radial_bound_scale, compute_radial_bound_scale_from_norm_p,
    compute_radial_bound_scale_t2, compute_radial_bound_scale_t2_from_norm_p,
    compute_slice_l2_norm_f64, compute_t2_sigma_coeff, reduce_sum_16, sanitize_gradient,
    tanh_minimax_f32, temper_residual, update_post_step_ema, update_post_step_ema_with_norm_p,
};
pub use prng::{
    _prng, _prng_weyl, WEYL_C_PHI, WEYL_C_SQRT2, WEYL_C_SQRT3, derive_kernel_seeds,
    derive_spatial_seeds, derive_variance_seed, derive_weyl_step_offsets, f16_bits_to_f32,
    f32_to_f16_bits_rne, quantize_value, quantize_value_weyl, round_to_nearest_bf16,
    round_to_nearest_fp16, stochastic_round_bf16, stochastic_round_bf16_bits,
    stochastic_round_bf16_bits_weyl, stochastic_round_bf16_weyl, stochastic_round_fp16,
    stochastic_round_fp16_bits, stochastic_round_fp16_bits_weyl, stochastic_round_fp16_weyl,
    weyl_top24,
};
pub use reference_cpu::{
    single_step_dual_scalar, single_step_t1_scalar, single_step_t2_scalar, single_step_tdclm_scalar,
};
pub use state::{ParamState, ScratchBuffer, TensorViewMut};

#[derive(Debug, Error, Clone, PartialEq)]
pub enum LuminaError {
    #[error("Invalid learning rate: {0}. Expected a finite value >= 0.0.")]
    InvalidLearningRate(f32),

    #[error("Invalid beta1 parameter: {0}. Expected a value in the range [0.0, 1.0).")]
    InvalidBeta1(f32),

    #[error("Invalid beta2 parameter: {0}. Expected a value in the range [0.0, 1.0).")]
    InvalidBeta2(f32),

    #[error("Invalid epsilon value: {0}. Expected a finite value > 0.0.")]
    InvalidEpsilon(f32),

    #[error("Invalid weight_decay value: {0}. Expected a finite value >= 0.0.")]
    InvalidWeightDecay(f32),

    #[error("Invalid tau parameter: {0}. Expected a finite value > 0.0.")]
    InvalidTau(f32),

    #[error(
        "Invalid lam (L1 residual damping weight) parameter: {0}. Expected a finite value >= 0.0."
    )]
    InvalidLambda(f32),

    #[error("Invalid cautious_clamp_min: {0}. Expected a value in the range (0.0, 1.0].")]
    InvalidCautiousClampMin(f32),

    #[error("Invalid bound_ratio: {0}. Expected a finite value > 0.0.")]
    InvalidBoundRatio(f32),

    #[error("Invalid bound_floor: {0}. Expected a finite value > 0.0.")]
    InvalidBoundFloor(f32),

    #[error("Invalid variance_temper: {0}. Expected a finite value > 0.0.")]
    InvalidVarianceTemper(f32),

    #[error("{0}")]
    InvalidVarianceType(String),

    #[error("{0}")]
    InvalidMomentumType(String),

    #[error("Invalid ema_decay: {0}. Expected 'auto' or a float in the range (0.0, 1.0).")]
    InvalidEmaDecay(f32),

    #[error(
        "Invalid buffer: {0}. Expected 1 (TD-CLM), 2 (Dual CLM), 't1' (Triangle 1-Buffer), or 't2' (Triangle 2-Buffer)."
    )]
    InvalidBufferCount(i64),

    #[error("{0}")]
    InvalidBufferMode(String),

    #[error("{0}")]
    InvalidBoundType(String),

    #[error("{0}")]
    InvalidMasterWeights(String),

    #[error("{0}")]
    InvalidExecutionMode(String),

    #[error("Buffer length mismatch: expected {expected} elements, got {actual}")]
    ShapeMismatch { expected: usize, actual: usize },

    #[error("Dual-buffer mode requires an initialized exp_avg_sq buffer")]
    MissingSecondaryStateBuffer,

    #[error("Master weight mode requires an initialized master_param buffer")]
    MissingMasterParameterBuffer,
}
