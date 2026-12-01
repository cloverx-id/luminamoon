//! Local CPU microbenchmark comparing explicit AVX-512 ZMM `fp8_packed16 + RTV` vs T2 BF16 & FP32.
use luminav_experimental::fp8_simd::{T2L1Fp8Config, step_t2_l1_fp8_packed16_bf16};
use std::thread;
use std::time::Instant;

#[inline(always)]
fn bf16_to_f32(b: u16) -> f32 {
    f32::from_bits((b as u32) << 16)
}

#[inline(always)]
fn f32_to_bf16(v: f32) -> u16 {
    (v.to_bits().wrapping_add(0x7FFF) >> 16) as u16
}

fn step_bf16_slice(w: &mut [u16], g: &[u16], m: &mut [u16], s: &mut [u16]) {
    for i in 0..w.len() {
        let gi = bf16_to_f32(g[i]);
        let mp = bf16_to_f32(m[i]);
        let sp = bf16_to_f32(s[i]);
        let mn = 0.9_f32 * mp + 0.1_f32 * gi;
        let ad = (gi - mp).abs();
        let bnd = 3.0_f32 * sp.max(mp.abs()) + 1e-8_f32;
        let dm = ad / (1.0_f32 + ad / bnd);
        let sn = 0.99_f32 * sp + 0.01_f32 * dm;
        let ru = mn / (sn + 1e-8_f32);
        let u = ru / (1.0_f32 + ru.abs());
        w[i] = f32_to_bf16(bf16_to_f32(w[i]) - 1e-3_f32 * u);
        m[i] = f32_to_bf16(mn);
        s[i] = f32_to_bf16(sn);
    }
}

fn step_fp32_slice(w: &mut [f32], g: &[f32], m: &mut [f32], s: &mut [f32]) {
    for i in 0..w.len() {
        let gi = g[i];
        let mp = m[i];
        let sp = s[i];
        let mn = 0.9_f32 * mp + 0.1_f32 * gi;
        let ad = (gi - mp).abs();
        let bnd = 3.0_f32 * sp.max(mp.abs()) + 1e-8_f32;
        let dm = ad / (1.0_f32 + ad / bnd);
        let sn = 0.99_f32 * sp + 0.01_f32 * dm;
        let ru = mn / (sn + 1e-8_f32);
        let u = ru / (1.0_f32 + ru.abs());
        w[i] -= 1e-3_f32 * u;
        m[i] = mn;
        s[i] = sn;
    }
}

fn run_bench(nb_total: usize, threads: usize) {
    let nb = (nb_total / threads) * threads;
    let n = nb * 16;
    let bchunk = nb / threads;
    let chunk = bchunk * 16;

    let mut w32 = vec![0.1_f32; n];
    let g32 = vec![0.01_f32; n];
    let mut m32 = vec![0.005_f32; n];
    let mut s32 = vec![0.02_f32; n];

    let mut w16 = vec![f32_to_bf16(0.1); n];
    let g16 = vec![f32_to_bf16(0.01); n];
    let mut m16 = vec![f32_to_bf16(0.005); n];
    let mut s16 = vec![f32_to_bf16(0.02); n];

    let mut w8 = vec![f32_to_bf16(0.1); n];
    let mut ms8 = vec![0x3838u16; n];
    let mut em8 = vec![-6i8; nb];
    let mut es8 = vec![-6i8; nb];

    let cfg = T2L1Fp8Config {
        lr: 1e-3,
        beta1: 0.9,
        beta2: 0.99,
        eps: 1e-8,
        wd: 0.0,
        var_temper: 3.0,
        step_num: 10,
        use_rtv: true,
        use_bound: true,
        use_cautious: false,
        use_cwd: false,
    };

    let t0 = Instant::now();
    thread::scope(|sc| {
        for (((wc, gc), mc), scs) in w32
            .chunks_mut(chunk)
            .zip(g32.chunks(chunk))
            .zip(m32.chunks_mut(chunk))
            .zip(s32.chunks_mut(chunk))
        {
            sc.spawn(move || step_fp32_slice(wc, gc, mc, scs));
        }
    });
    let ms_f32 = t0.elapsed().as_secs_f64() * 1000.0;

    let t1 = Instant::now();
    thread::scope(|sc| {
        for (((wc, gc), mc), scs) in w16
            .chunks_mut(chunk)
            .zip(g16.chunks(chunk))
            .zip(m16.chunks_mut(chunk))
            .zip(s16.chunks_mut(chunk))
        {
            sc.spawn(move || step_bf16_slice(wc, gc, mc, scs));
        }
    });
    let ms_bf16 = t1.elapsed().as_secs_f64() * 1000.0;

    let t2 = Instant::now();
    thread::scope(|sc| {
        for ((((wc, gc), msc), emc), esc) in w8
            .chunks_mut(chunk)
            .zip(g16.chunks(chunk))
            .zip(ms8.chunks_mut(chunk))
            .zip(em8.chunks_mut(bchunk))
            .zip(es8.chunks_mut(bchunk))
        {
            sc.spawn(move || {
                step_t2_l1_fp8_packed16_bf16(wc, gc, msc, emc, esc, cfg).unwrap();
            });
        }
    });
    let ms_fp8 = t2.elapsed().as_secs_f64() * 1000.0;

    let rw_f32 = (n as f64) * 28.0 / 1e6;
    let rw_bf16 = (n as f64) * 14.0 / 1e6;
    let rw_fp8 = (n as f64) * 10.25 / 1e6;
    println!(
        "=== {} THREAD(S) EXPLICIT AVX-512 ZMM (N={:.2}M params) ===",
        threads,
        n as f64 / 1e6
    );
    println!(
        "T2 FP32             : {:6.2} ms | RW={:6.1} MB | {:5.1} GB/s",
        ms_f32,
        rw_f32,
        rw_f32 / ms_f32
    );
    println!(
        "T2 BF16             : {:6.2} ms | RW={:6.1} MB | {:5.1} GB/s",
        ms_bf16,
        rw_bf16,
        rw_bf16 / ms_bf16
    );
    println!(
        "T2 fp8_packed16 ZMM : {:6.2} ms | RW={:6.1} MB | {:5.1} GB/s | vs FP32={:.2}x | vs BF16={:.2}x",
        ms_fp8,
        rw_fp8,
        rw_fp8 / ms_fp8,
        ms_f32 / ms_fp8,
        ms_bf16 / ms_fp8
    );
}

fn main() {
    let nb_total = 2 * 1024 * 1024; // 33.55M params
    run_bench(nb_total, 1);
    run_bench(nb_total, 12);
}
