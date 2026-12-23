#[cfg(target_arch = "x86_64")]
use crate::qrope::qrope_row_scalar;

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,fma")]
pub(crate) unsafe fn qrope_row_avx512(
    x_row: &[f32],
    out_row: &mut [f32],
    cl_row: &[f32],
    sl_row: &[f32],
    cr_row: &[f32],
    sr_row: &[f32],
    sign: f32,
) {
    use std::arch::x86_64::*;
    let nq = cl_row.len();
    let chunks = nq / 16;
    let sign_v = _mm512_set1_ps(sign);
    // Align trig lanes to the 4-lane in-lane 4x4 transpose order [0,4,8,12 | 1,5,9,13 | 2,6,10,14 | 3,7,11,15].
    let perm = _mm512_setr_epi32(0, 4, 8, 12, 1, 5, 9, 13, 2, 6, 10, 14, 3, 7, 11, 15);

    for c in 0..chunks {
        let q = c * 16;
        let xp = x_row.as_ptr().add(q * 4);
        let (a, b, d0, d1) = (
            _mm512_loadu_ps(xp),
            _mm512_loadu_ps(xp.add(16)),
            _mm512_loadu_ps(xp.add(32)),
            _mm512_loadu_ps(xp.add(48)),
        );
        let (t0, t1, t2, t3) = (
            _mm512_unpacklo_ps(a, b),
            _mm512_unpackhi_ps(a, b),
            _mm512_unpacklo_ps(d0, d1),
            _mm512_unpackhi_ps(d0, d1),
        );
        let (w, i, j, k) = (
            _mm512_shuffle_ps::<0x44>(t0, t2),
            _mm512_shuffle_ps::<0xEE>(t0, t2),
            _mm512_shuffle_ps::<0x44>(t1, t3),
            _mm512_shuffle_ps::<0xEE>(t1, t3),
        );
        let cl = _mm512_permutexvar_ps(perm, _mm512_loadu_ps(cl_row.as_ptr().add(q)));
        let sl = _mm512_mul_ps(
            _mm512_permutexvar_ps(perm, _mm512_loadu_ps(sl_row.as_ptr().add(q))),
            sign_v,
        );
        let cr = _mm512_permutexvar_ps(perm, _mm512_loadu_ps(cr_row.as_ptr().add(q)));
        let sr = _mm512_mul_ps(
            _mm512_permutexvar_ps(perm, _mm512_loadu_ps(sr_row.as_ptr().add(q))),
            sign_v,
        );

        let yw = _mm512_fnmadd_ps(
            sl,
            _mm512_add_ps(_mm512_add_ps(i, j), k),
            _mm512_mul_ps(cl, w),
        );
        let yi = _mm512_fmadd_ps(
            sl,
            _mm512_sub_ps(_mm512_add_ps(w, k), j),
            _mm512_mul_ps(cl, i),
        );
        let yj = _mm512_fmadd_ps(
            sl,
            _mm512_sub_ps(_mm512_add_ps(w, i), k),
            _mm512_mul_ps(cl, j),
        );
        let yk = _mm512_fmadd_ps(
            sl,
            _mm512_sub_ps(_mm512_add_ps(w, j), i),
            _mm512_mul_ps(cl, k),
        );

        let ow = _mm512_fnmadd_ps(sr, _mm512_sub_ps(yi, yj), _mm512_mul_ps(cr, yw));
        let oi = _mm512_fmadd_ps(sr, _mm512_add_ps(yw, yk), _mm512_mul_ps(cr, yi));
        let oj = _mm512_fmadd_ps(sr, _mm512_sub_ps(yk, yw), _mm512_mul_ps(cr, yj));
        let ok = _mm512_fnmadd_ps(sr, _mm512_add_ps(yi, yj), _mm512_mul_ps(cr, yk));

        let (u0, u1, u2, u3) = (
            _mm512_unpacklo_ps(ow, oi),
            _mm512_unpackhi_ps(ow, oi),
            _mm512_unpacklo_ps(oj, ok),
            _mm512_unpackhi_ps(oj, ok),
        );
        let op = out_row.as_mut_ptr().add(q * 4);
        _mm512_storeu_ps(op, _mm512_shuffle_ps::<0x44>(u0, u2));
        _mm512_storeu_ps(op.add(16), _mm512_shuffle_ps::<0xEE>(u0, u2));
        _mm512_storeu_ps(op.add(32), _mm512_shuffle_ps::<0x44>(u1, u3));
        _mm512_storeu_ps(op.add(48), _mm512_shuffle_ps::<0xEE>(u1, u3));
    }

    let rem_q = chunks * 16;
    if rem_q < nq {
        qrope_row_scalar(
            &x_row[rem_q * 4..],
            &mut out_row[rem_q * 4..],
            &cl_row[rem_q..],
            &sl_row[rem_q..],
            &cr_row[rem_q..],
            &sr_row[rem_q..],
            sign,
        );
    }
}
