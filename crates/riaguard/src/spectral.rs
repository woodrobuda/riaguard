// Copyright 2026 Roy Woods
// SPDX-License-Identifier: Apache-2.0

//! Batch spectral, wavelet and Hilbert tools.
//!
//! These transforms see the whole window they are given, so they are not causal.
//! `rolling_causal` evaluates them only on data available at each step.
//! Analysis only. Not investment advice.

use num_complex::Complex64;
use rustfft::{num_complex::Complex, FftPlanner};

use crate::num::mean;
use crate::wavelet::{wavelet_denoise, wavelet_mra};
use crate::{msg, Result};

pub use crate::wavelet::{wavelet_denoise as denoise, wavelet_mra as mra};

const PI: f64 = std::f64::consts::PI;

fn fft_forward(buf: &mut [Complex64]) {
    let mut planner = FftPlanner::<f64>::new();
    let fft = planner.plan_fft_forward(buf.len());
    let mut tmp: Vec<Complex<f64>> = buf
        .iter()
        .copied()
        .map(|c| Complex::new(c.re, c.im))
        .collect();
    fft.process(&mut tmp);
    for (d, s) in buf.iter_mut().zip(tmp) {
        *d = Complex64::new(s.re, s.im);
    }
}

fn fft_inverse(buf: &mut [Complex64]) {
    let mut planner = FftPlanner::<f64>::new();
    let fft = planner.plan_fft_inverse(buf.len());
    let mut tmp: Vec<Complex<f64>> = buf
        .iter()
        .copied()
        .map(|c| Complex::new(c.re, c.im))
        .collect();
    fft.process(&mut tmp);
    let n = buf.len() as f64;
    for (d, s) in buf.iter_mut().zip(tmp) {
        *d = Complex64::new(s.re / n, s.im / n);
    }
}

fn rfft_power(x: &[f64]) -> Vec<f64> {
    let mut buf: Vec<Complex64> = x.iter().map(|v| Complex64::new(*v, 0.0)).collect();
    fft_forward(&mut buf);
    let nfreq = x.len() / 2 + 1;
    buf.into_iter().take(nfreq).map(|c| c.norm_sqr()).collect()
}

pub fn detrend_linear(y: &[f64]) -> Vec<f64> {
    let n = y.len();
    if n == 0 {
        return vec![];
    }
    let nf = n as f64;
    let mut sum_t = 0.0;
    let mut sum_y = 0.0;
    let mut sum_tt = 0.0;
    let mut sum_ty = 0.0;
    for (i, v) in y.iter().enumerate() {
        let t = (i as f64 + 1.0) / nf;
        sum_t += t;
        sum_y += v;
        sum_tt += t * t;
        sum_ty += t * v;
    }
    let det = sum_tt * nf - sum_t * sum_t;
    let slope = (sum_ty * nf - sum_t * sum_y) / det;
    let intercept = (sum_tt * sum_y - sum_t * sum_ty) / det;
    y.iter()
        .enumerate()
        .map(|(i, v)| {
            let t = (i as f64 + 1.0) / nf;
            v - (slope * t + intercept)
        })
        .collect()
}

fn detrend_constant(y: &[f64]) -> Vec<f64> {
    if y.is_empty() {
        return vec![];
    }
    let m = mean(y);
    y.iter().map(|v| v - m).collect()
}

fn hann_periodic(m: usize) -> Vec<f64> {
    if m == 0 {
        return vec![];
    }
    (0..m)
        .map(|n| 0.5 - 0.5 * (2.0 * PI * n as f64 / m as f64).cos())
        .collect()
}

/// Welch PSD. `nperseg` is clipped to the series length. Overlap is `nperseg/2`
/// unless `noverlap_zero` is set (periodogram).
pub fn welch(
    x: &[f64],
    fs: f64,
    nperseg: usize,
    detrend: &str,
    noverlap_zero: bool,
) -> (Vec<f64>, Vec<f64>) {
    if x.is_empty() {
        return (vec![], vec![]);
    }
    let nperseg = nperseg.min(x.len()).max(1);
    let noverlap = if noverlap_zero { 0 } else { nperseg / 2 };
    let step = (nperseg - noverlap).max(1);
    let win = hann_periodic(nperseg);
    let wsum: f64 = win.iter().map(|w| w * w).sum();
    let scale = 1.0 / (fs * wsum);
    let nfreq = nperseg / 2 + 1;
    let mut acc = vec![0.0; nfreq];
    let mut count = 0.0;
    let mut start = 0usize;
    while start + nperseg <= x.len() {
        let seg = &x[start..start + nperseg];
        let d = if detrend == "constant" {
            detrend_constant(seg)
        } else {
            detrend_linear(seg)
        };
        let windowed: Vec<f64> = d.iter().zip(&win).map(|(v, w)| v * w).collect();
        let mut pxx = rfft_power(&windowed);
        let last = pxx.len().saturating_sub(1);
        if nperseg % 2 == 0 {
            for v in pxx.iter_mut().take(last).skip(1) {
                *v *= 2.0;
            }
        } else {
            for v in pxx.iter_mut().skip(1) {
                *v *= 2.0;
            }
        }
        for (a, p) in acc.iter_mut().zip(&pxx) {
            *a += p * scale;
        }
        count += 1.0;
        start += step;
    }
    if count > 0.0 {
        for a in &mut acc {
            *a /= count;
        }
    }
    let freqs: Vec<f64> = (0..nfreq).map(|k| k as f64 * fs / nperseg as f64).collect();
    (freqs, acc)
}

pub fn periodogram(x: &[f64], fs: f64, detrend: &str) -> (Vec<f64>, Vec<f64>) {
    welch(x, fs, x.len().max(1), detrend, true)
}

pub fn dominant_period(x: &[f64], min_period: f64, max_period: Option<f64>) -> f64 {
    if x.is_empty() {
        return f64::NAN;
    }
    let max_period = max_period.unwrap_or(x.len() as f64 / 2.0);
    let nperseg = x.len().min(256);
    let (f, p) = welch(x, 1.0, nperseg, "linear", false);
    let mut best_i = None;
    let mut best = f64::NEG_INFINITY;
    for i in 0..f.len() {
        if f[i] <= 0.0 {
            continue;
        }
        let per = 1.0 / f[i];
        if per >= min_period && per <= max_period && p[i] > best {
            best = p[i];
            best_i = Some(i);
        }
    }
    match best_i {
        Some(i) => 1.0 / f[i],
        None => f64::NAN,
    }
}

fn convolve(a: &[f64], b: &[f64]) -> Vec<f64> {
    if a.is_empty() || b.is_empty() {
        return vec![];
    }
    let mut out = vec![0.0; a.len() + b.len() - 1];
    for (i, av) in a.iter().enumerate() {
        for (j, bv) in b.iter().enumerate() {
            out[i + j] += av * bv;
        }
    }
    out
}

fn poly_from_roots(roots: &[Complex64]) -> Vec<f64> {
    let mut p = vec![Complex64::new(1.0, 0.0)];
    for r in roots {
        let mut next = vec![Complex64::new(0.0, 0.0); p.len() + 1];
        for i in 0..p.len() {
            next[i] += p[i];
            next[i + 1] += p[i] * (-r);
        }
        p = next;
    }
    p.into_iter().map(|c| c.re).collect()
}

/// Digital Butterworth low-pass. `wn` is normalized to Nyquist, matching `scipy.signal.butter`.
pub fn butter_ba(order: usize, wn: f64) -> Result<(Vec<f64>, Vec<f64>)> {
    if order == 0 || !(wn > 0.0 && wn < 1.0) {
        return Err(msg("butterworth order must be > 0 and 0 < Wn < 1"));
    }
    let fs = 2.0;
    let warped = 2.0 * fs * (PI * wn / fs).tan();
    let mut poles_proto = Vec::new();
    let mut m = -(order as i32) + 1;
    while m < order as i32 {
        let p = -Complex64::from_polar(1.0, PI * (m as f64) / (2.0 * order as f64));
        poles_proto.push(p * warped);
        m += 2;
    }
    let k = warped.powi(order as i32);
    let fs2 = 2.0 * fs;
    let poles_z: Vec<Complex64> = poles_proto.iter().map(|p| (fs2 + p) / (fs2 - p)).collect();
    let zeros_z = vec![Complex64::new(-1.0, 0.0); order];
    let mut den = Complex64::new(1.0, 0.0);
    for p in &poles_proto {
        den *= fs2 - p;
    }
    let k_z = (Complex64::new(k, 0.0) / den).re;
    let mut b = poly_from_roots(&zeros_z);
    for c in &mut b {
        *c *= k_z;
    }
    let a = poly_from_roots(&poles_z);
    Ok((b, a))
}

pub fn butter_lowpass(cutoff_period: f64, order: usize) -> Result<(Vec<f64>, Vec<f64>)> {
    butter_ba(order, 2.0 / cutoff_period)
}

pub fn lfilter_zi(b: &[f64], a: &[f64]) -> Vec<f64> {
    let a0 = if a.first().copied().unwrap_or(1.0) == 0.0 {
        1.0
    } else {
        a[0]
    };
    let mut bb: Vec<f64> = b.iter().map(|v| v / a0).collect();
    let mut aa: Vec<f64> = a.iter().map(|v| v / a0).collect();
    let n = bb.len().max(aa.len());
    bb.resize(n, 0.0);
    aa.resize(n, 0.0);
    let sum_b: f64 = bb.iter().sum();
    let sum_a: f64 = aa.iter().sum();
    if sum_a == 0.0 {
        return vec![0.0; n.saturating_sub(1)];
    }
    let y_inf = sum_b / sum_a;
    let diff: Vec<f64> = bb.iter().zip(&aa).map(|(bv, av)| bv - y_inf * av).collect();
    let mut rev = diff;
    rev.reverse();
    let mut acc = 0.0;
    let mut c = Vec::with_capacity(rev.len());
    for v in rev {
        acc += v;
        c.push(acc);
    }
    c.reverse();
    c.into_iter().skip(1).collect()
}

pub fn lfilter(b: &[f64], a: &[f64], x: &[f64], zi: Option<&[f64]>) -> Vec<f64> {
    let a0 = if a.first().copied().unwrap_or(1.0) == 0.0 {
        1.0
    } else {
        a[0]
    };
    let n = b.len().max(a.len()).saturating_sub(1);
    let mut bb = vec![0.0; n + 1];
    let mut aa = vec![0.0; n + 1];
    for (i, v) in b.iter().enumerate() {
        if i < bb.len() {
            bb[i] = v / a0;
        }
    }
    for (i, v) in a.iter().enumerate() {
        if i < aa.len() {
            aa[i] = v / a0;
        }
    }
    let mut z = vec![0.0; n];
    if let Some(zi) = zi {
        for (d, s) in z.iter_mut().zip(zi) {
            *d = *s;
        }
    }
    let mut y = vec![0.0; x.len()];
    for (i, &xi) in x.iter().enumerate() {
        if n == 0 {
            y[i] = bb[0] * xi;
            continue;
        }
        y[i] = bb[0] * xi + z[0];
        for j in 0..n - 1 {
            z[j] = bb[j + 1] * xi + z[j + 1] - aa[j + 1] * y[i];
        }
        z[n - 1] = bb[n] * xi - aa[n] * y[i];
    }
    y
}

fn odd_ext(x: &[f64], n: usize) -> Vec<f64> {
    let left_end = x[0];
    let mut left = Vec::with_capacity(n);
    for i in (1..=n).rev() {
        left.push(2.0 * left_end - x[i]);
    }
    let right_end = *x.last().unwrap();
    let mut right = Vec::with_capacity(n);
    for k in 0..n {
        let idx = x.len() - 2 - k;
        right.push(2.0 * right_end - x[idx]);
    }
    let mut out = left;
    out.extend_from_slice(x);
    out.extend(right);
    out
}

pub fn zero_phase(x: &[f64], b: &[f64], a: &[f64]) -> Result<Vec<f64>> {
    let ntaps = b.len().max(a.len());
    let edge = ntaps * 3;
    if x.len() <= edge {
        return Err(msg(format!(
            "The length of the input vector x must be greater than padlen, which is {edge}."
        )));
    }
    let ext = odd_ext(x, edge);
    let zi = lfilter_zi(b, a);
    let z0: Vec<f64> = zi.iter().map(|z| z * ext[0]).collect();
    let y = lfilter(b, a, &ext, Some(&z0));
    let y0 = *y.last().unwrap();
    let z1: Vec<f64> = zi.iter().map(|z| z * y0).collect();
    let mut rev = y;
    rev.reverse();
    let mut back = lfilter(b, a, &rev, Some(&z1));
    back.reverse();
    Ok(back[edge..back.len() - edge].to_vec())
}

fn polyval(coeff_high_first: &[f64], z: Complex64) -> Complex64 {
    let mut acc = Complex64::new(0.0, 0.0);
    for v in coeff_high_first {
        acc = acc * z + v;
    }
    acc
}

pub fn group_delay(b: &[f64], a: &[f64], n: usize) -> (Vec<f64>, Vec<f64>) {
    let a0 = if a.is_empty() { 1.0 } else { a[0] };
    let b: Vec<f64> = b.iter().map(|v| v / a0).collect();
    let a: Vec<f64> = if a.is_empty() {
        vec![1.0]
    } else {
        a.iter().map(|v| v / a0).collect()
    };
    let ar: Vec<f64> = a.iter().rev().copied().collect();
    let c = convolve(&b, &ar);
    let cr: Vec<f64> = c.iter().enumerate().map(|(i, v)| v * i as f64).collect();
    let mut w_out = Vec::with_capacity(n);
    let mut gd = Vec::with_capacity(n);
    let cr_rev: Vec<f64> = cr.iter().rev().copied().collect();
    let c_rev: Vec<f64> = c.iter().rev().copied().collect();
    for i in 0..n {
        let w = PI * (i as f64) / (n as f64);
        let z = Complex64::from_polar(1.0, -w);
        let num = polyval(&cr_rev, z);
        let den = polyval(&c_rev, z);
        let mut g = if den.norm() == 0.0 {
            f64::NAN
        } else {
            (num / den).re - a.len() as f64 + 1.0
        };
        if !g.is_finite() {
            g = 0.0;
        }
        w_out.push(w / (2.0 * PI));
        gd.push(g);
    }
    (w_out, gd)
}

pub fn hilbert(x: &[f64]) -> Vec<Complex64> {
    let n = x.len();
    if n == 0 {
        return vec![];
    }
    let mut buf: Vec<Complex64> = x.iter().map(|v| Complex64::new(*v, 0.0)).collect();
    fft_forward(&mut buf);
    if n % 2 == 0 {
        buf[0] *= 1.0;
        buf[n / 2] *= 1.0;
        for c in buf.iter_mut().take(n / 2).skip(1) {
            *c *= 2.0;
        }
        for c in buf.iter_mut().skip(n / 2 + 1) {
            *c = Complex64::new(0.0, 0.0);
        }
    } else {
        let half = (n + 1) / 2;
        for c in buf.iter_mut().take(half).skip(1) {
            *c *= 2.0;
        }
        for c in buf.iter_mut().skip(half) {
            *c = Complex64::new(0.0, 0.0);
        }
    }
    fft_inverse(&mut buf);
    buf
}

pub fn unwrap_phase(p: &[f64]) -> Vec<f64> {
    if p.is_empty() {
        return vec![];
    }
    let mut out = Vec::with_capacity(p.len());
    out.push(p[0]);
    let mut cum = 0.0;
    for i in 1..p.len() {
        let dd = p[i] - p[i - 1];
        let mut ddmod = (dd + PI).rem_euclid(2.0 * PI) - PI;
        if ddmod == -PI && dd > 0.0 {
            ddmod = PI;
        }
        let mut corr = ddmod - dd;
        if dd.abs() < PI {
            corr = 0.0;
        }
        cum += corr;
        out.push(p[i] + cum);
    }
    out
}

pub fn gradient(y: &[f64]) -> Vec<f64> {
    let n = y.len();
    if n == 0 {
        return vec![];
    }
    if n == 1 {
        return vec![0.0];
    }
    let mut g = vec![0.0; n];
    g[0] = y[1] - y[0];
    g[n - 1] = y[n - 1] - y[n - 2];
    for i in 1..n - 1 {
        g[i] = (y[i + 1] - y[i - 1]) / 2.0;
    }
    g
}

pub fn hilbert_phase(x: &[f64]) -> (Vec<f64>, Vec<f64>, Vec<f64>) {
    if x.is_empty() {
        return (vec![], vec![], vec![]);
    }
    let m = mean(x);
    let centered: Vec<f64> = x.iter().map(|v| v - m).collect();
    let z = hilbert(&centered);
    let ang: Vec<f64> = z.iter().map(|c| c.im.atan2(c.re)).collect();
    let ph = unwrap_phase(&ang);
    let g = gradient(&ph);
    let amp: Vec<f64> = z.iter().map(|c| c.norm()).collect();
    let per: Vec<f64> = g
        .iter()
        .map(|dp| {
            let f = dp / (2.0 * PI);
            if f > 0.0 {
                1.0 / f
            } else {
                f64::NAN
            }
        })
        .collect();
    (amp, ph, per)
}

pub fn rolling_causal<F>(x: &[f64], window: usize, min_periods: Option<usize>, mut f: F) -> Vec<f64>
where
    F: FnMut(&[f64]) -> Vec<f64>,
{
    let mp = min_periods.unwrap_or(window).max(1);
    let mut out = vec![f64::NAN; x.len()];
    if x.is_empty() || window == 0 {
        return out;
    }
    for t in (mp - 1)..x.len() {
        let lo = t + 1 - window.min(t + 1);
        let y = f(&x[lo..=t]);
        if let Some(last) = y.last() {
            out[t] = *last;
        }
    }
    out
}

pub fn wavelet_denoise_series(
    x: &[f64],
    wavelet: &str,
    level: Option<usize>,
    mode: &str,
) -> Result<Vec<f64>> {
    wavelet_denoise(x, wavelet, level, mode)
}

pub fn wavelet_mra_series(
    x: &[f64],
    wavelet: &str,
    level: usize,
) -> Result<Vec<(String, Vec<f64>)>> {
    wavelet_mra(x, wavelet, level)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn butterworth_matches_scipy_order2() {
        let (b, a) = butter_ba(2, 0.1).unwrap();
        let be = [
            0.020083365564211232,
            0.040166731128422464,
            0.020083365564211232,
        ];
        let ae = [1.0, -1.5610180758007182, 0.6413515380575631];
        for (g, e) in b.iter().zip(be).chain(a.iter().zip(ae)) {
            assert!((g - e).abs() < 1e-10, "{g} vs {e}");
        }
    }

    #[test]
    fn odd_extension_matches_scipy_example() {
        let x = [1.0, 2.0, 3.0, 4.0, 5.0];
        let y = odd_ext(&x, 2);
        assert_eq!(y, vec![-1.0, 0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0]);
    }
}
