// Copyright 2026 Roy Woods
// SPDX-License-Identifier: Apache-2.0

//! Periodized orthogonal DWT matching PyWavelets `mode="periodization"`.
//! Supported names: `haar`, `db2`, `db4` (the library default). Other PyWavelets
//! families are a documented gap.

use crate::{msg, Result};

#[derive(Clone, Copy)]
pub struct Wavelet {
    pub name: &'static str,
    pub dec_lo: &'static [f64],
    pub dec_hi: &'static [f64],
    pub rec_lo: &'static [f64],
    pub rec_hi: &'static [f64],
}

const HAAR_LO: &[f64] = &[0.70710678118654757, 0.70710678118654757];
const HAAR_HI: &[f64] = &[-0.70710678118654757, 0.70710678118654757];
const HAAR_RLO: &[f64] = &[0.70710678118654757, 0.70710678118654757];
const HAAR_RHI: &[f64] = &[0.70710678118654757, -0.70710678118654757];

const DB2_LO: &[f64] = &[
    -0.12940952255126037,
    0.22414386804201339,
    0.83651630373780794,
    0.48296291314453416,
];
const DB2_HI: &[f64] = &[
    -0.48296291314453416,
    0.83651630373780794,
    -0.22414386804201339,
    -0.12940952255126037,
];
const DB2_RLO: &[f64] = &[
    0.48296291314453416,
    0.83651630373780794,
    0.22414386804201339,
    -0.12940952255126037,
];
const DB2_RHI: &[f64] = &[
    -0.12940952255126037,
    -0.22414386804201339,
    0.83651630373780794,
    -0.48296291314453416,
];

const DB4_LO: &[f64] = &[
    -0.010597401785069032,
    0.032883011666885197,
    0.030841381835560764,
    -0.18703481171909309,
    -0.027983769416859854,
    0.63088076792985892,
    0.71484657055291567,
    0.23037781330889651,
];
const DB4_HI: &[f64] = &[
    -0.23037781330889651,
    0.71484657055291567,
    -0.63088076792985892,
    -0.027983769416859854,
    0.18703481171909309,
    0.030841381835560764,
    -0.032883011666885197,
    -0.010597401785069032,
];
const DB4_RLO: &[f64] = &[
    0.23037781330889651,
    0.71484657055291567,
    0.63088076792985892,
    -0.027983769416859854,
    -0.18703481171909309,
    0.030841381835560764,
    0.032883011666885197,
    -0.010597401785069032,
];
const DB4_RHI: &[f64] = &[
    -0.010597401785069032,
    -0.032883011666885197,
    0.030841381835560764,
    0.18703481171909309,
    -0.027983769416859854,
    -0.63088076792985892,
    0.71484657055291567,
    -0.23037781330889651,
];

pub fn wavelet(name: &str) -> Result<Wavelet> {
    let w = match name {
        "haar" | "db1" => Wavelet {
            name: "haar",
            dec_lo: HAAR_LO,
            dec_hi: HAAR_HI,
            rec_lo: HAAR_RLO,
            rec_hi: HAAR_RHI,
        },
        "db2" => Wavelet {
            name: "db2",
            dec_lo: DB2_LO,
            dec_hi: DB2_HI,
            rec_lo: DB2_RLO,
            rec_hi: DB2_RHI,
        },
        "db4" => Wavelet {
            name: "db4",
            dec_lo: DB4_LO,
            dec_hi: DB4_HI,
            rec_lo: DB4_RLO,
            rec_hi: DB4_RHI,
        },
        other => {
            return Err(msg(format!(
                "unsupported wavelet {other}; this port implements haar, db2 and db4"
            )))
        }
    };
    Ok(w)
}

pub fn dwt_max_level(n: usize, filter_len: usize) -> usize {
    if filter_len <= 1 || n < filter_len - 1 || n < 2 {
        return 0;
    }
    ((n as f64) / (filter_len as f64 - 1.0))
        .log2()
        .floor()
        .max(0.0) as usize
}

fn dwt_period(x: &[f64], dec_lo: &[f64], dec_hi: &[f64]) -> (Vec<f64>, Vec<f64>) {
    let mut data = x.to_vec();
    if data.len() % 2 == 1 {
        let last = *data.last().unwrap_or(&0.0);
        data.push(last);
    }
    let n = data.len();
    let lo: Vec<f64> = dec_lo.iter().rev().copied().collect();
    let hi: Vec<f64> = dec_hi.iter().rev().copied().collect();
    let flen = lo.len();
    let off = 1 - (flen as isize) / 2;
    let out_len = n / 2;
    let mut ca = vec![0.0; out_len];
    let mut cd = vec![0.0; out_len];
    for i in 0..out_len {
        for k in 0..flen {
            let idx = (2 * i as isize + k as isize + off).rem_euclid(n as isize) as usize;
            ca[i] += lo[k] * data[idx];
            cd[i] += hi[k] * data[idx];
        }
    }
    (ca, cd)
}

fn idwt_period(ca: &[f64], cd: &[f64], rec_lo: &[f64], rec_hi: &[f64], out_len: usize) -> Vec<f64> {
    let flen = rec_lo.len();
    let off = 1 - (flen as isize) / 2;
    let m = ca.len();
    let produced = 2 * m;
    let mut y = vec![0.0; produced.max(1)];
    if m == 0 {
        return vec![0.0; out_len];
    }
    for i in 0..m {
        for k in 0..flen {
            let idx = (2 * i as isize + k as isize + off).rem_euclid(produced as isize) as usize;
            y[idx] += rec_lo[k] * ca[i] + rec_hi[k] * cd[i];
        }
    }
    y.truncate(out_len.min(y.len()));
    if y.len() < out_len {
        y.resize(out_len, 0.0);
    }
    y
}

/// Multilevel coefficients: `[approx, detail_level, ..., detail_1]`, same order as `pywt.wavedec`.
pub fn wavedec(x: &[f64], name: &str, level: Option<usize>) -> Result<Vec<Vec<f64>>> {
    let w = wavelet(name)?;
    let max_l = dwt_max_level(x.len(), w.dec_lo.len());
    let level = level.unwrap_or(max_l).min(max_l);
    let mut details = Vec::new();
    let mut lengths = Vec::new();
    let mut a = x.to_vec();
    for _ in 0..level {
        lengths.push(a.len());
        let (ca, cd) = dwt_period(&a, w.dec_lo, w.dec_hi);
        details.push(cd);
        a = ca;
    }
    let mut coeffs = vec![a];
    details.reverse();
    coeffs.append(&mut details);
    let _ = lengths;
    Ok(coeffs)
}

pub fn waverec(coeffs: &[Vec<f64>], name: &str) -> Result<Vec<f64>> {
    if coeffs.is_empty() {
        return Ok(vec![]);
    }
    let w = wavelet(name)?;
    let mut a = coeffs[0].clone();
    let details = &coeffs[1..];
    for (i, cd) in details.iter().enumerate() {
        let produced = 2 * cd.len().max(a.len());
        let next_len = if i + 1 < details.len() {
            details[i + 1].len()
        } else {
            produced
        };
        // Pair lengths can differ by one after an odd pad; crop to the next coefficient's length.
        let mut ca = a;
        if ca.len() != cd.len() {
            let m = ca.len().min(cd.len());
            ca.truncate(m);
        }
        let mut detail = cd.clone();
        detail.truncate(ca.len());
        if detail.len() < ca.len() {
            ca.truncate(detail.len());
        }
        a = idwt_period(&ca, &detail, w.rec_lo, w.rec_hi, next_len);
    }
    Ok(a)
}

pub fn soft_threshold(c: &[f64], thr: f64) -> Vec<f64> {
    c.iter()
        .map(|v| {
            let a = v.abs() - thr;
            if a > 0.0 {
                v.signum() * a
            } else if v.is_nan() {
                f64::NAN
            } else {
                0.0
            }
        })
        .collect()
}

pub fn hard_threshold(c: &[f64], thr: f64) -> Vec<f64> {
    c.iter()
        .map(|v| if v.abs() >= thr { *v } else { 0.0 })
        .collect()
}

pub fn wavelet_denoise(
    x: &[f64],
    name: &str,
    level: Option<usize>,
    mode: &str,
) -> Result<Vec<f64>> {
    let mut coeffs = wavedec(x, name, level)?;
    if coeffs.len() < 2 {
        return Ok(x.to_vec());
    }
    let detail = coeffs.last().unwrap();
    let mut abs: Vec<f64> = detail.iter().map(|v| v.abs()).collect();
    let sigma = crate::num::median_sorted(&mut abs) / 0.6745;
    let thr = sigma * (2.0 * (x.len() as f64).ln()).sqrt();
    for c in coeffs.iter_mut().skip(1) {
        *c = if mode == "hard" {
            hard_threshold(c, thr)
        } else {
            soft_threshold(c, thr)
        };
    }
    let y = waverec(&coeffs, name)?;
    Ok(y.into_iter().take(x.len()).collect())
}

pub fn wavelet_mra(x: &[f64], name: &str, level: usize) -> Result<Vec<(String, Vec<f64>)>> {
    let coeffs = wavedec(x, name, Some(level))?;
    let mut out = Vec::new();
    for i in 0..coeffs.len() {
        let mut keep = Vec::new();
        for (j, c) in coeffs.iter().enumerate() {
            if j == i {
                keep.push(c.clone());
            } else {
                keep.push(vec![0.0; c.len()]);
            }
        }
        let name_i = if i == 0 {
            format!("A{level}")
        } else {
            format!("D{}", level as isize - i as isize + 1)
        };
        let y = waverec(&keep, name)?;
        out.push((name_i, y.into_iter().take(x.len()).collect()));
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mra_sums_to_signal() {
        let x: Vec<f64> = (0..64).map(|i| (i as f64 * 0.2).sin()).collect();
        let parts = wavelet_mra(&x, "db4", 4).unwrap();
        let mut sum = vec![0.0; x.len()];
        for (_, c) in &parts {
            for (s, v) in sum.iter_mut().zip(c) {
                *s += *v;
            }
        }
        for (a, b) in sum.iter().zip(&x) {
            assert!((a - b).abs() < 1e-8, "{a} vs {b}");
        }
    }
}
