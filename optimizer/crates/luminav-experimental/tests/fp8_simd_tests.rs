use luminav_experimental::fp8_simd::{
    T2L1Fp8Config, step_t2_l1_fp8_packed16_bf16, step_t2_l1_fp8_packed16_bf16_scalar,
};

fn bf16_to_f32(b: u16) -> f32 {
    f32::from_bits((b as u32) << 16)
}

fn f32_to_bf16(v: f32) -> u16 {
    let bits = v.to_bits();
    let rne_bias = 0x7FFF_u32 + ((bits >> 16) & 1);
    (bits.wrapping_add(rne_bias) >> 16) as u16
}

#[test]
fn avx512_zmm_fp8_packed16_matches_scalar_reference() {
    let n = 1037usize; // tests full 16-lane ZMM blocks + non-aligned tail (13 elems)
    let n_blocks = n.div_ceil(16);
    let w_init: Vec<u16> = (0..n)
        .map(|i| f32_to_bf16(((i as f32) - 500.0) * 1e-3))
        .collect();
    let g: Vec<u16> = (0..n)
        .map(|i| f32_to_bf16((((i * 7) % 101) as f32 - 50.0) * 2e-3))
        .collect();

    for &(use_cautious, use_cwd) in &[(false, false), (true, true)] {
        let mut w_simd = w_init.clone();
        let mut ms_simd = vec![0u16; n];
        let mut em_simd = vec![0i8; n_blocks];
        let mut es_simd = vec![0i8; n_blocks];

        let mut w_ref = w_init.clone();
        let mut ms_ref = vec![0u16; n];
        let mut em_ref = vec![0i8; n_blocks];
        let mut es_ref = vec![0i8; n_blocks];

        for step in 1..=5u64 {
            let cfg = T2L1Fp8Config {
                lr: 3e-3,
                beta1: 0.9,
                beta2: 0.99,
                eps: 1e-8,
                wd: 0.01,
                var_temper: 3.0,
                step_num: step,
                use_rtv: true,
                use_bound: true,
                use_cautious,
                use_cwd,
            };
            step_t2_l1_fp8_packed16_bf16(
                &mut w_simd,
                &g,
                &mut ms_simd,
                &mut em_simd,
                &mut es_simd,
                cfg,
            )
            .unwrap();
            step_t2_l1_fp8_packed16_bf16_scalar(
                &mut w_ref,
                &g,
                &mut ms_ref,
                &mut em_ref,
                &mut es_ref,
                cfg,
            );
        }

        assert_eq!(em_simd, em_ref);
        assert_eq!(es_simd, es_ref);
        for i in 0..n {
            let diff = (bf16_to_f32(w_simd[i]) - bf16_to_f32(w_ref[i])).abs();
            assert!(
                diff <= 2e-2,
                "weight mismatch at {i} (cautious={use_cautious}, cwd={use_cwd}): simd={} ref={}",
                bf16_to_f32(w_simd[i]),
                bf16_to_f32(w_ref[i])
            );
        }
    }
}
