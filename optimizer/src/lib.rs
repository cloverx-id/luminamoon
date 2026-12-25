#![deny(warnings)]

pub mod optimizer;
pub mod python_ffi;

pub use optimizer::*;

use pyo3::prelude::*;

#[pymodule]
mod _luminamoon_optimizer_rs {
    use pyo3::prelude::*;

    #[pymodule_export]
    use crate::python_ffi::{
        detect_hardware_pyo3, dynamic_ra_erf_f32_pyo3, dynamic_ra_tanh_f32_pyo3,
        exp_compress_bf16_lmz1_pyo3, exp_decompress_bf16_lmz1_pyo3, exp_f2_hash_batch_pyo3,
        exp_h16_inplace_f32_pyo3, exp_t2_l1_fp8_packed16_bf16_step_pyo3,
        exp_tmac_2bit_gemv_f32_pyo3, hadamard_h16_f32_pyo3, hadamard_ranorm_h16_f32_pyo3,
        hnet_ema_scan_bwd_f32_pyo3, hnet_ema_scan_fwd_f32_pyo3, is_cubecl_available_pyo3,
        is_experimental_rust_available_pyo3, pos_ra_gate_f32_pyo3, qrope_f32_pyo3,
        quantize_e8m0_f32_pyo3, quantize_fp4_2d_f32_pyo3, ra_attn_scores_bwd_f32_pyo3,
        ra_attn_weights_fwd_f32_pyo3, ra_erf_f32_pyo3, ra_gated_packed_bwd_f32_pyo3,
        ra_gated_packed_fwd_f32_pyo3, ra_gelu_bwd_f32_pyo3, ra_gelu_f32_pyo3, ra_glu_bwd_f32_pyo3,
        ra_glu_cubecl_f32_pyo3, ra_glu_f32_pyo3, ra_norm_bwd_f32_pyo3, ra_norm_cubecl_f32_pyo3,
        ra_norm_f32_pyo3, ra_softmax_bwd_f32_pyo3, ra_softmax_cubecl_f32_pyo3, ra_softmax_f32_pyo3,
        ra_swiglu_bwd_f32_pyo3, ra_swiglu_cubecl_f32_pyo3, ra_swiglu_f32_pyo3,
        ra_tanh_bwd_f32_pyo3, ra_tanh_cubecl_f32_pyo3, ra_tanh_f32_pyo3, step_pyo3,
        tmac_2bit_gemv_batch_f32_pyo3,
    };

    #[allow(non_upper_case_globals)]
    #[pymodule_export]
    const __version__: &str = env!("CARGO_PKG_VERSION");

    #[pymodule_init]
    fn init(m: &Bound<'_, PyModule>) -> PyResult<()> {
        luminamoon_dataloader::py_bridge::register_dataloader_module(m)
    }
}
