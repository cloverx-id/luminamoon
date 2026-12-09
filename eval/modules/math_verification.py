try:
    from .common import tanh_minimax_f32
except (ImportError, ValueError):
    from common import tanh_minimax_f32

import math
import numpy as np
import scipy.stats as stats
import sympy as sp


def _murmur3_weyl_prng(seed: int, offsets: np.ndarray, step_offset: int) -> np.ndarray:
    z = (offsets.astype(np.uint32) + np.uint32(seed) - np.uint32(1640531527))
    z = (z ^ (z >> np.uint32(16))) * np.uint32(0x85EB5A6B)
    z = (z ^ (z >> np.uint32(13))) * np.uint32(0xC2B2AE35)
    return ((z ^ (z >> np.uint32(16))) + np.uint32(step_offset)).astype(np.uint32)


def _compute_seeds_and_weyl(seed0: int, step_t: int, idx_param: int) -> tuple[int, int, int, int, int, int]:
    seed_m = (int(seed0) + int(idx_param) * 10007) & 0x7FFFFFFF
    seed_p = (seed_m + 0x55555555) & 0x7FFFFFFF
    seed_v = (seed_m + 0x2A6D365B) & 0x7FFFFFFF
    weyl_m = (int(step_t) * 0x6A09E667) & 0xFFFFFFFF
    weyl_v = (int(step_t) * 0xBB67AE85) & 0xFFFFFFFF
    weyl_p = (int(step_t) * 0x9E3779B9) & 0xFFFFFFFF
    return seed_m, seed_p, seed_v, weyl_m, weyl_v, weyl_p


def _eval_unbiasedness(samples: np.ndarray, target: float, tol: float = 1e-6) -> tuple[float, float, float]:
    arr = samples.astype(np.float64)
    ref = float(target)
    mean_val = float(np.mean(arr))
    bias = abs(mean_val - ref)
    se = float(np.std(arr, ddof=1) / math.sqrt(len(arr)))

    if se == 0.0:
        p_ttest = 1.0 if bias == 0.0 else 0.0
        p_tost = 0.0 if bias < tol else 1.0
    else:
        _, p_ttest = stats.ttest_1samp(arr, ref)
        t_up = (mean_val - ref - tol) / se
        t_lo = (mean_val - ref + tol) / se
        p_tost = max(float(stats.t.cdf(t_up, df=len(arr) - 1)), float(stats.t.sf(t_lo, df=len(arr) - 1)))

    return bias, float(p_ttest), float(p_tost)


def test_rounding():
    seed_m1, seed_p1, seed_v1, weyl_m1, weyl_v1, weyl_p1 = _compute_seeds_and_weyl(1337, 1, 0)
    seed_m2, seed_p2, seed_v2, weyl_m2, weyl_v2, weyl_p2 = _compute_seeds_and_weyl(1337, 1, 0)
    seed_ok = (
        (seed_m1 == seed_m2 and seed_p1 == seed_p2 and seed_v1 == seed_v2)
        and (weyl_m1 == weyl_m2 and weyl_v1 == weyl_v2 and weyl_p1 == weyl_p2)
        and len({seed_m1, seed_p1, seed_v1}) == 3
        and len({weyl_m1, weyl_v1, weyl_p1}) == 3
        and min(seed_m1, seed_p1, seed_v1) >= 0
    )

    n_samples = 200_000
    offsets = np.arange(n_samples, dtype=np.uint32)
    prng_u32 = _murmur3_weyl_prng(seed_p1, offsets, weyl_p1)

    # Include exact BF16 ULP midpoints inside [1e-3, 1e-1] (worst-case f = 0.5 variance)
    normal_vals = [
        np.float32(0.062744140625),
        np.float32(-0.062744140625),
        np.float32(0.12345678),
        np.float32(-0.12345678),
    ]
    subnormal_fp16_vals = [
        np.float32(3.0e-5),
        np.float32(-3.0e-5),
        np.float32(2.0**-25),
        np.float32(-(2.0**-25)),
        np.float32(2.0**-26),
    ]
    all_passed = seed_ok
    max_bias = 0.0
    max_p_tost = 0.0
    z3_min_pval = 0.0027

    for val in normal_vals:
        u_val = int(val.view(np.uint32))
        abs_u32 = np.uint32(u_val & 0x7FFFFFFF)
        sign_bit = np.uint32(u_val & 0x80000000)
        exp_f32 = int((int(abs_u32) >> 23) & 0xFF)

        ulp_bf16 = 2.0 ** (exp_f32 - 127 - 7)
        noise_bf16 = prng_u32 >> np.uint32(16)
        r_abs_bf16 = np.minimum((abs_u32 + noise_bf16) & np.uint32(0xFFFF0000), np.uint32(0x7F7F0000))
        rounded_bf16 = (sign_bit | r_abs_bf16).view(np.float32)
        tol_bf16 = max(1e-6, 6.0e-3 * ulp_bf16)
        bias_bf16, p_val_bf16, p_tost_bf16 = _eval_unbiasedness(rounded_bf16, float(val), tol=tol_bf16)

        sub_shift = int(np.clip(113 - exp_f32, 0, 11))
        total_shift = 13 + sub_shift
        dyn_mask = np.uint32((1 << total_shift) - 1)
        ulp_fp16 = 2.0 ** (exp_f32 - 127 - 10 + sub_shift)
        noise_fp16 = prng_u32 >> np.uint32(32 - total_shift)
        if exp_f32 < 103:
            thresh = (prng_u32 >> np.uint32(8)).astype(np.float32) * np.float32(2.0**-48)
            r_abs_fp16 = np.where(abs(float(val)) > thresh, np.uint32(0x33800000), np.uint32(0))
        else:
            r_abs_fp16 = np.minimum((abs_u32 + noise_fp16) & (~dyn_mask), np.uint32(0x477FE000))
        rounded_fp16 = (sign_bit | r_abs_fp16).view(np.float32).astype(np.float16).astype(np.float32)
        tol_fp16 = max(1e-6, 6.0e-3 * ulp_fp16)
        bias_fp16, p_val_fp16, p_tost_fp16 = _eval_unbiasedness(rounded_fp16, float(val), tol=tol_fp16)

        max_bias = max(max_bias, bias_bf16, bias_fp16)
        max_p_tost = max(max_p_tost, p_tost_bf16, p_tost_fp16)

        bf16_ok = (bias_bf16 < tol_bf16) and (p_tost_bf16 < 0.01) and (p_val_bf16 > z3_min_pval)
        fp16_ok = (bias_fp16 < tol_fp16) and (p_tost_fp16 < 0.01) and (p_val_fp16 > z3_min_pval)
        if not (bf16_ok and fp16_ok):
            all_passed = False

    for sub_val in subnormal_fp16_vals:
        u_val = int(sub_val.view(np.uint32))
        abs_u32 = np.uint32(u_val & 0x7FFFFFFF)
        sign_bit = np.uint32(u_val & 0x80000000)
        exp_f32 = int((int(abs_u32) >> 23) & 0xFF)
        sub_shift = int(np.clip(113 - exp_f32, 0, 11))
        total_shift = 13 + sub_shift
        dyn_mask = np.uint32((1 << total_shift) - 1)
        noise_sub = prng_u32 >> np.uint32(32 - total_shift)
        if exp_f32 < 103:
            thresh = (prng_u32 >> np.uint32(8)).astype(np.float32) * np.float32(2.0**-48)
            r_abs_sub = np.where(abs(float(sub_val)) > thresh, np.uint32(0x33800000), np.uint32(0))
            tol_sub = 0.02 * (2.0**-24)
        else:
            r_abs_sub = np.minimum((abs_u32 + noise_sub) & (~dyn_mask), np.uint32(0x477FE000))
            tol_sub = 1e-6
        rounded_sub = (sign_bit | r_abs_sub).view(np.float32).astype(np.float16).astype(np.float32)
        bias_sub, p_val_sub, p_tost_sub = _eval_unbiasedness(rounded_sub, float(sub_val), tol=tol_sub)

        max_bias = max(max_bias, bias_sub)
        max_p_tost = max(max_p_tost, p_tost_sub)
        sub_ok = (sub_shift > 0) and (bias_sub < tol_sub) and (p_tost_sub < 0.01) and (p_val_sub > z3_min_pval)
        if not sub_ok:
            all_passed = False

    # Verify Bitwise-BF16 state retention inside 16-bit FP16 container (v_t = 1.25e-20)
    v_tiny = np.float32(1.25e-20)
    v_u32 = v_tiny.view(np.uint32)
    lsb = (v_u32 >> np.uint32(16)) & np.uint32(1)
    u16_payload = np.uint16(((v_u32 + np.uint32(0x7FFF) + lsb) >> np.uint32(16)) & np.uint32(0xFFFF))
    decoded_v = float((u16_payload.view(np.float16).view(np.uint16).astype(np.uint32) << np.uint32(16)).view(np.float32))
    if not (decoded_v > 0.0 and abs(decoded_v - float(v_tiny)) / float(v_tiny) < 1e-2):
        all_passed = False

    return all_passed, max_bias, max_p_tost


def test_sub_ulp_stagnation() -> tuple[bool, float, float]:
    """
    S5 Sub-ULP Drift Verification: contrasts deterministic BF16 RTNE stagnation
    against stochastic rounding across M=500 independent vectorized trajectories
    over T=10,000 steps with fixed increment dw = 0.1 * ULP_BF16(w0=1.0).
    """
    w0 = 1.0
    n_traj = 500
    n_steps = 10_000
    dw = np.float32(0.1 * (2.0 ** -7))
    expected_drift = float(n_steps) * float(dw)

    w_rtne = np.float32(w0)
    for _ in range(n_steps):
        x_u32 = np.float32(w_rtne + dw).view(np.uint32)
        lsb = (x_u32 >> np.uint32(16)) & np.uint32(1)
        r_u32 = (x_u32 + np.uint32(0x7FFF) + lsb) & np.uint32(0xFFFF0000)
        w_rtne = r_u32.view(np.float32)
    rtne_drift = abs(float(w_rtne) - w0)

    _, seed_p, _, _, _, _ = _compute_seeds_and_weyl(1337, 1, 0)
    offsets = np.arange(n_traj, dtype=np.uint32)
    w_sr = np.full(n_traj, w0, dtype=np.float32)
    for step_t in range(1, n_steps + 1):
        x = w_sr + dw
        u = x.view(np.uint32)
        abs_u = u & np.uint32(0x7FFFFFFF)
        sign_u = u & np.uint32(0x80000000)
        weyl_t = (step_t * 0x9E3779B9) & 0xFFFFFFFF
        noise = _murmur3_weyl_prng(seed_p, offsets, weyl_t) >> np.uint32(16)
        r_abs = np.minimum((abs_u + noise) & np.uint32(0xFFFF0000), np.uint32(0x7F7F0000))
        w_sr = (sign_u | r_abs).view(np.float32)

    sr_drift = float(np.mean(w_sr.astype(np.float64)) - w0)
    rel_err = abs(sr_drift - expected_drift) / expected_drift
    passed = (rtne_drift == 0.0) and (rel_err <= 0.05)
    return passed, rtne_drift, rel_err


def test_tanh_clamping():
    x_pos = np.linspace(0.0, 8.0, 250_000, dtype=np.float64)
    x = np.concatenate([-x_pos[::-1], x_pos])
    minimax_pos = np.array([tanh_minimax_f32(xi) for xi in x_pos], dtype=np.float64)
    minimax_neg = np.array([tanh_minimax_f32(-xi) for xi in x_pos], dtype=np.float64)
    minimax_outputs = np.concatenate([minimax_neg[::-1], minimax_pos])

    exact_tanh = np.tanh(x)
    max_err = float(np.max(np.abs(minimax_outputs - exact_tanh)))
    odd_sym_ok = float(np.max(np.abs(minimax_neg + minimax_pos))) == 0.0
    nan_ok = math.isnan(tanh_minimax_f32(float("nan")))

    extreme_inputs = np.array([-1e10, -50.0, 50.0, 1e10], dtype=np.float64)
    extreme_outputs = np.array([tanh_minimax_f32(xi) for xi in extreme_inputs], dtype=np.float64)
    no_nan_inf = bool(not np.isnan(extreme_outputs).any() and not np.isinf(extreme_outputs).any())

    return (max_err < 1.5e-6) and odd_sym_ok and nan_ok and no_nan_inf, max_err


def test_radial_boundary():
    r = sp.Symbol("r", positive=True)
    taylor_tanh_over_r = sp.series(sp.tanh(r) / r, r, 0, 4).removeO()

    r_val = 1e-4
    val_taylor = float(taylor_tanh_over_r.subs(r, r_val))
    diff = abs(1.0 - val_taylor)
    fp32_eps = float(np.finfo(np.float32).eps)

    return (diff < fp32_eps), diff, fp32_eps


def test_lr_scheduler():
    total_steps = 100_000
    warmup_steps = 1500
    min_ratio = 0.05
    steps = np.arange(total_steps + 1)

    def get_ratio(s):
        if s < warmup_steps:
            return s / max(1, warmup_steps)
        progress = (s - warmup_steps) / max(1, total_steps - warmup_steps)
        cosine_decay = 0.5 * (1.0 + np.cos(np.pi * progress))
        return (1.0 - min_ratio) * cosine_decay + min_ratio

    ratios = np.array([get_ratio(s) for s in steps])
    warmup_ok = np.isclose(ratios[0], 0.0) and np.isclose(ratios[warmup_steps], 1.0)
    decay_part = ratios[warmup_steps:]
    decay_ok = np.isclose(decay_part[-1], min_ratio) and np.all(np.diff(decay_part) <= 1e-12)

    return (warmup_ok and decay_ok), ratios[0], ratios[warmup_steps], decay_part[-1]


def test_tdclm_large_gradient():
    g = sp.Symbol("g", positive=True)
    m = sp.Symbol("m", real=True)
    lam_s = sp.Symbol("lam", positive=True)
    beta1_s = sp.Symbol("beta1", positive=True)

    beta1 = sp.Rational(9, 10)
    lam = sp.Rational(3, 10)
    eps = sp.Rational(1, 10**8)

    w1 = beta1**2
    w2 = 1 - w1
    clm_m = w1 * m + w2 * g
    clm_env = w1 * sp.Abs(m) + w2 * sp.Abs(g) + lam * sp.Abs(g - m) + eps

    u_expr = clm_m / clm_env
    limit_inf = sp.limit(u_expr, g, sp.oo)
    theoretical_limit = float(w2 / (w2 + lam))
    empirical_limit = float(limit_inf)

    w1_sym = beta1_s**2
    w2_sym = 1 - w1_sym
    lam_star_sol = sp.solve(sp.Eq(w2_sym / (w2_sym + lam_s), (w1_sym - w2_sym) / (1 + 2 * lam_s)), lam_s)[0]
    lam_star_val = float(lam_star_sol.subs(beta1_s, beta1))

    is_valid = (
        (empirical_limit < 1.0)
        and abs(empirical_limit - theoretical_limit) < 1e-12
        and abs(lam_star_val - (2.0 * 0.19**2 / 0.24)) < 1e-12
    )
    return is_valid, empirical_limit, lam_star_val


def test_buffer2_bias_correction():
    beta1, beta2 = 0.9, 0.999
    tau, eps = 0.8, 1e-8
    steps = np.array([1, 10, 100, 1000, 10000, 100000], dtype=np.int64)

    bc1 = 1.0 - beta1**(steps + 1)
    bc2 = np.maximum(1.0 - beta2**steps, 1e-15)
    c1 = (bc1 * tau) / np.sqrt(bc2)
    c2 = eps * bc1 * tau

    all_positive = np.all(c1 > 0) and np.all(c2 > 0)
    converges_to_tau = abs(c1[-1] - tau) < 1e-3

    return all_positive and converges_to_tau, c1[0], c1[-1]


def test_cautious_scale():
    c_min = 0.5
    m_bars = np.linspace(c_min, 1.0, 1000)
    scales = 1.0 / m_bars

    max_scale = float(np.max(scales))
    min_scale = float(np.min(scales))
    bounded = (max_scale <= (1.0 / c_min) + 1e-12) and (min_scale >= 1.0 - 1e-12)

    return bounded, min_scale, max_scale


def test_coordinate_bound():
    x = sp.Symbol("x", real=True)
    B = sp.Symbol("B", positive=True)

    step_expr = B * sp.tanh(x / B)
    d_step = sp.diff(step_expr, x)
    d_at_zero = float(d_step.subs(x, 0))
    d_at_inf = float(sp.limit(d_step, x, sp.oo))

    is_valid = (d_at_zero == 1.0) and (d_at_inf == 0.0)
    return is_valid, d_at_zero, d_at_inf


def test_weight_decay():
    lr_grid = np.array([1e-5, 1e-4, 8e-4, 1e-3, 5e-3])
    wd_grid = np.array([0.01, 0.05, 0.08, 0.1])

    lr_mesh, wd_mesh = np.meshgrid(lr_grid, wd_grid)
    multipliers = 1.0 - lr_mesh * wd_mesh

    strictly_stable = bool(np.all(multipliers > 0.0) and np.all(multipliers < 1.0))
    return strictly_stable, float(np.min(multipliers)), float(np.max(multipliers))


def run_math_verification() -> bool:
    print("\nStage I.2 - I.4: Calculus, Minimax [13/6], and Bitwise Precision Verification")

    p1, b_max, p_tost = test_rounding()
    print(f"1. Stochastic rounding & TOST (S4)  : {'PASSED' if p1 else 'FAILED'} | Max bias: {b_max:.2e}, TOST p: {p_tost:.2e}")

    p2, max_err_tanh = test_tanh_clamping()
    print(f"2. Minimax [13/6] tanh & symmetry (S3) : {'PASSED' if p2 else 'FAILED'} | Max error: {max_err_tanh:.2e}")

    p3, diff_cont, _ = test_radial_boundary()
    print(f"3. Radial boundary continuity (S2)  : {'PASSED' if p3 else 'FAILED'} | Step jump: {diff_cont:.2e}")

    p4, s_start, s_peak, s_end = test_lr_scheduler()
    print(f"4. Learning rate schedule range     : {'PASSED' if p4 else 'FAILED'} | Warmup: {s_start:.1f}->{s_peak:.1f}, Min: {s_end:.2f}")

    p5, lim_val, lam_star = test_tdclm_large_gradient()
    print(f"5. TD-CLM limit & balance (S1)      : {'PASSED' if p5 else 'FAILED'} | u_oo: {lim_val:.4f}, lambda*: {lam_star:.4f}")

    p6, c1_init, c1_inf = test_buffer2_bias_correction()
    print(f"6. Buffer 2 bias correction         : {'PASSED' if p6 else 'FAILED'} | Step 1: {c1_init:.4f}, Step inf: {c1_inf:.4f}")

    p7, min_sc, max_sc = test_cautious_scale()
    print(f"7. Cautious scaling range           : {'PASSED' if p7 else 'FAILED'} | Factor: [{min_sc:.2f}, {max_sc:.2f}]")

    p8, d0, dinf = test_coordinate_bound()
    print(f"8. Coordinate bound derivative      : {'PASSED' if p8 else 'FAILED'} | Derivative range: [{dinf:.1f}, {d0:.1f}]")

    p9, min_decay, max_decay = test_weight_decay()
    print(f"9. Weight decay multiplier          : {'PASSED' if p9 else 'FAILED'} | Range: [{min_decay:.5f}, {max_decay:.5f}]")

    p10, rtne_drift, sr_rel_err = test_sub_ulp_stagnation()
    print(f"10. Sub-ULP drift & stagnation (S5) : {'PASSED' if p10 else 'FAILED'} | RTNE drift: {rtne_drift:.1e}, SR rel err: {sr_rel_err:.2%}")

    return all([p1, p2, p3, p4, p5, p6, p7, p8, p9, p10])



if __name__ == "__main__":
    run_math_verification()
