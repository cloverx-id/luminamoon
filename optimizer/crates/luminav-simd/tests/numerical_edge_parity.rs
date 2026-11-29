use luminav_core::{apply_coordinate_bound, compute_radial_bound_scale_t2};
use luminav_simd::{
    ra_glu_bwd_slice, ra_glu_slice, ra_softmax_row, ra_swiglu_bwd_slice, ra_swiglu_slice,
    ra_tanh_bwd_slice, ra_tanh_slice,
};

#[test]
fn test_core_bounds_resist_large_value_overflow() {
    let scale_huge = compute_radial_bound_scale_t2(1.0e38_f32, 1.0_f32, 1.0_f32, 1.0_f32, 0.05_f32);
    assert!(scale_huge.is_finite() && scale_huge >= 0.0);

    let scale_inf =
        compute_radial_bound_scale_t2(f32::INFINITY, 1.0_f32, 1.0_f32, 1.0_f32, 0.05_f32);
    assert_eq!(scale_inf, 0.0_f32);

    let coord_huge = apply_coordinate_bound(1.0_f32, 1.0e30_f32, 0.05_f32);
    assert!(coord_huge.is_finite());
    let coord_zero = apply_coordinate_bound(0.0_f32, 1.0e30_f32, 0.05_f32);
    assert_eq!(coord_zero, 0.0_f32);
}

#[test]
fn test_ra_activations_handle_infinities_without_nan_in_simd_and_scalar() {
    // 11 elements exercise both 8-lane AVX2 chunks and scalar tail.
    let xs = [
        f32::INFINITY,
        f32::NEG_INFINITY,
        0.0_f32,
        2.5_f32,
        -2.5_f32,
        1.0e20_f32,
        -1.0e20_f32,
        f32::NAN,
        f32::INFINITY,
        f32::NEG_INFINITY,
        0.25_f32,
    ];
    let ups = [1.0_f32; 11];
    let grads = [1.0_f32; 11];
    let b = 1.5_f32;

    let mut out_t = [0.0_f32; 11];
    ra_tanh_slice(&xs, &mut out_t, b);
    assert!((out_t[0] - b).abs() < 1e-6);
    assert!((out_t[1] + b).abs() < 1e-6);
    assert!(out_t[7].is_nan());
    assert!((out_t[8] - b).abs() < 1e-6);
    assert!((out_t[9] + b).abs() < 1e-6);

    let mut dx_t = [0.0_f32; 11];
    ra_tanh_bwd_slice(&grads, &xs, &mut dx_t, b);
    assert_eq!(dx_t[0], 0.0_f32);
    assert_eq!(dx_t[1], 0.0_f32);
    assert!(dx_t[7].is_nan());
    assert_eq!(dx_t[8], 0.0_f32);
    assert_eq!(dx_t[9], 0.0_f32);

    let mut out_s = [0.0_f32; 11];
    ra_swiglu_slice(&xs, &ups, &mut out_s, b);
    assert!(out_s[0].is_infinite() && out_s[0].is_sign_positive());
    assert_eq!(out_s[1], 0.0_f32);
    assert!(out_s[7].is_nan());
    assert!(out_s[8].is_infinite() && out_s[8].is_sign_positive());
    assert_eq!(out_s[9], 0.0_f32);

    let mut dg_s = [0.0_f32; 11];
    let mut du_s = [0.0_f32; 11];
    ra_swiglu_bwd_slice(&grads, &xs, &ups, &mut dg_s, &mut du_s, b);
    assert!((dg_s[0] - 1.0_f32).abs() < 1e-6);
    assert_eq!(dg_s[1], 0.0_f32);
    assert_eq!(du_s[1], 0.0_f32);
    assert!(dg_s[7].is_nan());

    let mut out_g = [0.0_f32; 11];
    let mut dg_g = [0.0_f32; 11];
    let mut du_g = [0.0_f32; 11];
    ra_glu_slice(&xs, &ups, &mut out_g, b);
    ra_glu_bwd_slice(&grads, &xs, &ups, &mut dg_g, &mut du_g, b);
    assert!((out_g[0] - b).abs() < 1e-6);
    assert!((out_g[1] + b).abs() < 1e-6);
    assert_eq!(dg_g[0], 0.0_f32);
    assert_eq!(dg_g[1], 0.0_f32);
    assert!((du_g[0] - b).abs() < 1e-6);
    assert!((du_g[1] + b).abs() < 1e-6);
}

#[test]
fn test_ra_softmax_ignores_nan_consistently_across_simd_lanes() {
    // Place NaN in both early and late lanes of a 17-element row (exercises AVX2, AVX-512, and scalar tail).
    let mut scores = [0.0_f32; 17];
    for (i, s) in scores.iter_mut().enumerate() {
        *s = (i as f32) * 0.25;
    }
    scores[3] = f32::NAN;
    scores[15] = f32::NAN;
    let mut out = [0.0_f32; 17];
    ra_softmax_row(&scores, &mut out, 0.0625);

    assert!(out.iter().all(|v| v.is_finite() && *v >= 0.0));
    assert_eq!(out[3], 0.0_f32);
    assert_eq!(out[15], 0.0_f32);
    let sum: f32 = out.iter().sum();
    assert!((sum - 1.0_f32).abs() < 1e-4, "sum was {sum}");
}
