//! Isolated opt-in experimental Rust kernels mirroring `luminamoon.experimental.{nn, optimizer, data}`.
//!
//! Enabled in `luminamoon-optimizer` only when built with `--features experimental`.

pub mod data;
#[cfg(target_arch = "x86_64")]
mod fp8_avx512_codec;
pub mod fp8_simd;
pub mod nn;
pub mod optimizer;
