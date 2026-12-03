#[cfg(target_arch = "x86_64")]
mod avx2;
#[cfg(target_arch = "x86_64")]
mod avx512;
mod batch;
#[cfg(target_arch = "aarch64")]
mod neon;
mod scalar;

pub use batch::{
    ra_attn_scores_bwd_batch_f32, ra_attn_scores_bwd_inplace_batch_f32,
    ra_attn_weights_fwd_batch_f32, ra_attn_weights_fwd_inplace_batch_f32, ra_softmax_batch_f32,
    ra_softmax_bwd_batch_f32,
};

#[inline]
pub fn ra_softmax_row(scores: &[f32], output: &mut [f32], scale: f32) {
    let len = scores.len();
    assert_eq!(
        output.len(),
        len,
        "Output slice length mismatch in ra_softmax"
    );
    if len == 0 {
        return;
    }
    let _ = ra_softmax_row_with_stats(scores, output, scale, len);
}

#[inline]
pub fn ra_softmax_row_with_stats(
    scores: &[f32],
    output: &mut [f32],
    scale: f32,
    active_len: usize,
) -> (f32, f32, i64) {
    let len = scores.len();
    assert_eq!(
        output.len(),
        len,
        "Output slice length mismatch in ra_softmax"
    );
    let eff_len = active_len.min(len);
    if eff_len < len {
        output[eff_len..len].fill(0.0);
    }
    if eff_len == 0 {
        return (f32::NEG_INFINITY, 1e-38, 0);
    }

    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx512f")
            && std::arch::is_x86_feature_detected!("avx512vl")
            && std::arch::is_x86_feature_detected!("fma")
        {
            return unsafe {
                avx512::ra_softmax_row_with_stats_avx512(scores, output, scale, eff_len)
            };
        }
        if std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma")
        {
            return unsafe { avx2::ra_softmax_row_with_stats_avx2(scores, output, scale, eff_len) };
        }
    }
    #[cfg(target_arch = "aarch64")]
    if std::arch::is_aarch64_feature_detected!("neon") {
        return unsafe { neon::ra_softmax_row_with_stats_neon(scores, output, scale, eff_len) };
    }
    scalar::ra_softmax_row_with_stats_scalar(scores, output, scale, eff_len)
}

#[inline]
pub fn ra_softmax_row_with_stats_inplace(
    buf: &mut [f32],
    scale: f32,
    active_len: usize,
) -> (f32, f32, i64) {
    let len = buf.len();
    let eff_len = active_len.min(len);
    if eff_len < len {
        buf[eff_len..len].fill(0.0);
    }
    if eff_len == 0 {
        return (f32::NEG_INFINITY, 1e-38, 0);
    }

    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx512f")
            && std::arch::is_x86_feature_detected!("avx512vl")
            && std::arch::is_x86_feature_detected!("fma")
        {
            return unsafe {
                avx512::ra_softmax_row_with_stats_inplace_avx512(buf, scale, eff_len)
            };
        }
        if std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma")
        {
            return unsafe { avx2::ra_softmax_row_with_stats_inplace_avx2(buf, scale, eff_len) };
        }
    }
    #[cfg(target_arch = "aarch64")]
    if std::arch::is_aarch64_feature_detected!("neon") {
        return unsafe { neon::ra_softmax_row_with_stats_inplace_neon(buf, scale, eff_len) };
    }
    scalar::ra_softmax_row_with_stats_inplace_scalar(buf, scale, eff_len)
}

#[inline]
#[allow(clippy::too_many_arguments)]
pub fn ra_softmax_row_bwd_factored(
    scores: &[f32],
    grad_p: &[f32],
    out_ds: &mut [f32],
    mut out_p: Option<&mut [f32]>,
    m_val: f32,
    l_val: f32,
    m_idx: i64,
    d_val: f32,
    scale: f32,
    active_len: usize,
) {
    let len = scores.len();
    assert!(
        grad_p.len() >= len,
        "grad_p slice shorter than scores in ra_softmax_row_bwd_factored"
    );
    assert!(
        out_ds.len() >= len,
        "out_ds slice shorter than scores in ra_softmax_row_bwd_factored"
    );
    if let Some(ref p_buf) = out_p {
        assert!(
            p_buf.len() >= len,
            "out_p slice shorter than scores in ra_softmax_row_bwd_factored"
        );
    }
    let eff_len = active_len.min(len);
    if eff_len < len {
        out_ds[eff_len..len].fill(0.0);
        if let Some(ref mut p_buf) = out_p {
            p_buf[eff_len..len].fill(0.0);
        }
    }
    if eff_len == 0 {
        return;
    }

    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx512f")
            && std::arch::is_x86_feature_detected!("avx512vl")
            && std::arch::is_x86_feature_detected!("fma")
        {
            unsafe {
                avx512::ra_softmax_row_bwd_avx512(
                    scores, grad_p, out_ds, out_p, m_val, l_val, m_idx, d_val, scale, eff_len,
                );
            }
            return;
        }
        if std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma")
        {
            unsafe {
                avx2::ra_softmax_row_bwd_avx2(
                    scores, grad_p, out_ds, out_p, m_val, l_val, m_idx, d_val, scale, eff_len,
                );
            }
            return;
        }
    }
    #[cfg(target_arch = "aarch64")]
    if std::arch::is_aarch64_feature_detected!("neon") {
        unsafe {
            neon::ra_softmax_row_bwd_neon(
                scores, grad_p, out_ds, out_p, m_val, l_val, m_idx, d_val, scale, eff_len,
            );
        }
        return;
    }
    scalar::ra_softmax_row_bwd_scalar(
        scores, grad_p, out_ds, out_p, m_val, l_val, m_idx, d_val, scale, eff_len,
    );
}

#[inline]
#[allow(clippy::too_many_arguments)]
pub fn ra_softmax_row_bwd_inplace_factored(
    scores_to_p: &mut [f32],
    dp_to_ds: &mut [f32],
    m_val: f32,
    l_val: f32,
    m_idx: i64,
    d_val: f32,
    scale: f32,
    active_len: usize,
) {
    let len = scores_to_p.len();
    assert!(
        dp_to_ds.len() >= len,
        "dp_to_ds slice shorter than scores_to_p in ra_softmax_row_bwd_inplace_factored"
    );
    let eff_len = active_len.min(len);
    if eff_len < len {
        scores_to_p[eff_len..len].fill(0.0);
        dp_to_ds[eff_len..len].fill(0.0);
    }
    if eff_len == 0 {
        return;
    }

    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx512f")
            && std::arch::is_x86_feature_detected!("avx512vl")
            && std::arch::is_x86_feature_detected!("fma")
        {
            unsafe {
                avx512::ra_softmax_row_bwd_inplace_avx512(
                    scores_to_p,
                    dp_to_ds,
                    m_val,
                    l_val,
                    m_idx,
                    d_val,
                    scale,
                    eff_len,
                );
            }
            return;
        }
        if std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma")
        {
            unsafe {
                avx2::ra_softmax_row_bwd_inplace_avx2(
                    scores_to_p,
                    dp_to_ds,
                    m_val,
                    l_val,
                    m_idx,
                    d_val,
                    scale,
                    eff_len,
                );
            }
            return;
        }
    }
    #[cfg(target_arch = "aarch64")]
    if std::arch::is_aarch64_feature_detected!("neon") {
        unsafe {
            neon::ra_softmax_row_bwd_inplace_neon(
                scores_to_p,
                dp_to_ds,
                m_val,
                l_val,
                m_idx,
                d_val,
                scale,
                eff_len,
            );
        }
        return;
    }
    scalar::ra_softmax_row_bwd_inplace_scalar(
        scores_to_p,
        dp_to_ds,
        m_val,
        l_val,
        m_idx,
        d_val,
        scale,
        eff_len,
    );
}

#[cfg(all(test, target_arch = "aarch64"))]
mod neon_tests {
    use super::{neon, scalar};

    #[test]
    fn test_neon_ra_softmax_fwd_and_bwd_match_scalar_edges() {
        let scores = vec![
            -25.0_f32,
            f32::NEG_INFINITY,
            0.5,
            2.0,
            f32::NAN,
            1.75,
            2.0,
            -3.0,
            0.25,
            -50.0,
            1.1,
        ];
        let grad_p = vec![
            f32::INFINITY,
            f32::NEG_INFINITY,
            0.3,
            -0.4,
            f32::NAN,
            0.2,
            0.1,
            -0.5,
            0.6,
            f32::INFINITY,
            -0.2,
        ];
        let (n, scale, d_val) = (scores.len(), 0.0625_f32, 0.12_f32);

        let (mut out_n, mut out_s) = (vec![0.0; n], vec![0.0; n]);
        let (mn, ln, idn) =
            unsafe { neon::ra_softmax_row_with_stats_neon(&scores, &mut out_n, scale, n) };
        let (ms, ls, ids) = scalar::ra_softmax_row_with_stats_scalar(&scores, &mut out_s, scale, n);
        assert_eq!((mn, idn), (ms, ids));
        assert!((ln - ls).abs() < 1e-6);
        for i in 0..n {
            assert!((out_n[i] - out_s[i]).abs() < 1e-6);
        }

        let (mut buf_n, mut buf_s) = (scores.clone(), scores.clone());
        let (mni, lni, idni) =
            unsafe { neon::ra_softmax_row_with_stats_inplace_neon(&mut buf_n, scale, n) };
        let (msi, lsi, idsi) =
            scalar::ra_softmax_row_with_stats_inplace_scalar(&mut buf_s, scale, n);
        assert_eq!((mni, idni), (msi, idsi));
        assert!((lni - lsi).abs() < 1e-6);
        for i in 0..n {
            assert!((buf_n[i] - buf_s[i]).abs() < 1e-6);
        }

        let (mut dsn, mut pn, mut dss, mut ps) =
            (vec![0.0; n], vec![0.0; n], vec![0.0; n], vec![0.0; n]);
        unsafe {
            neon::ra_softmax_row_bwd_neon(
                &scores,
                &grad_p,
                &mut dsn,
                Some(&mut pn),
                mn,
                ln,
                idn,
                d_val,
                scale,
                n,
            );
        }
        scalar::ra_softmax_row_bwd_scalar(
            &scores,
            &grad_p,
            &mut dss,
            Some(&mut ps),
            ms,
            ls,
            ids,
            d_val,
            scale,
            n,
        );
        for i in 0..n {
            assert!(
                dsn[i].is_finite()
                    && (dsn[i] - dss[i]).abs() < 1e-5
                    && (pn[i] - ps[i]).abs() < 1e-6
            );
        }

        let (mut sp_n, mut dd_n, mut sp_s, mut dd_s) =
            (scores.clone(), grad_p.clone(), scores, grad_p);
        unsafe {
            neon::ra_softmax_row_bwd_inplace_neon(
                &mut sp_n, &mut dd_n, mn, ln, idn, d_val, scale, n,
            );
        }
        scalar::ra_softmax_row_bwd_inplace_scalar(
            &mut sp_s, &mut dd_s, ms, ls, ids, d_val, scale, n,
        );
        for i in 0..n {
            assert!(
                dd_n[i].is_finite()
                    && (dd_n[i] - dd_s[i]).abs() < 1e-5
                    && (sp_n[i] - sp_s[i]).abs() < 1e-6
            );
        }
    }
}
