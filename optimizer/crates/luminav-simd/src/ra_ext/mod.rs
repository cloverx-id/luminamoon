//! Extended CPU SIMD kernels for Ra-Family activations, Hadamard RaNorm, and E8M0/FP4 quantization.

mod activations;
mod dynamic;
mod hadamard;
mod quant;

pub use activations::{ra_erf_slice, ra_gelu_bwd_slice, ra_gelu_slice};
pub use dynamic::{dynamic_ra_erf_batch_f32, dynamic_ra_tanh_batch_f32};
pub use hadamard::{hadamard_h16_batch_f32, hadamard_ranorm_h16_batch_f32};
pub use quant::{quantize_e8m0_f32, quantize_fp4_2d_f32};
