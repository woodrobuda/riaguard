// Copyright 2026 Roy Woods
// SPDX-License-Identifier: Apache-2.0

//! Numeric helpers that follow NumPy / pandas / CPython JSON semantics.

use sha2::{Digest, Sha256};

/// NumPy `sign`: zero stays zero, NaN stays NaN. Rust's `f64::signum` does not.
pub fn nsign(x: f64) -> f64 {
    if x.is_nan() {
        f64::NAN
    } else if x > 0.0 {
        1.0
    } else if x < 0.0 {
        -1.0
    } else {
        0.0
    }
}

pub fn nan_to_num(x: f64) -> f64 {
    if x.is_nan() {
        0.0
    } else if x.is_infinite() {
        if x.is_sign_positive() {
            f64::MAX
        } else {
            f64::MIN
        }
    } else {
        x
    }
}

pub fn finite(xs: &[f64]) -> Vec<f64> {
    xs.iter().copied().filter(|v| !v.is_nan()).collect()
}

pub fn mean(xs: &[f64]) -> f64 {
    if xs.is_empty() {
        return f64::NAN;
    }
    xs.iter().sum::<f64>() / xs.len() as f64
}

/// Population variance (NumPy `var`, ddof=0).
pub fn var_pop(xs: &[f64]) -> f64 {
    if xs.is_empty() {
        return f64::NAN;
    }
    let m = mean(xs);
    xs.iter().map(|v| (v - m).powi(2)).sum::<f64>() / xs.len() as f64
}

/// Sample standard deviation (pandas / NumPy `std(ddof=1)`).
pub fn std_sample(xs: &[f64]) -> f64 {
    let n = xs.len();
    if n < 2 {
        return f64::NAN;
    }
    let m = mean(xs);
    let ss = xs.iter().map(|v| (v - m).powi(2)).sum::<f64>();
    (ss / (n as f64 - 1.0)).sqrt()
}

pub fn diff(xs: &[f64]) -> Vec<f64> {
    xs.windows(2).map(|w| w[1] - w[0]).collect()
}

pub fn pct_change(xs: &[f64]) -> Vec<f64> {
    let mut out = vec![f64::NAN; xs.len()];
    for i in 1..xs.len() {
        if xs[i - 1] != 0.0 {
            out[i] = xs[i] / xs[i - 1] - 1.0;
        } else {
            out[i] = f64::INFINITY * nsign(xs[i]);
        }
    }
    out
}

pub fn shift(xs: &[f64], k: isize) -> Vec<f64> {
    let n = xs.len();
    let mut out = vec![f64::NAN; n];
    for i in 0..n {
        let j = i as isize - k;
        if j >= 0 && (j as usize) < n {
            out[i] = xs[j as usize];
        }
    }
    out
}

pub fn cumprod_one_plus(xs: &[f64]) -> Vec<f64> {
    let mut out = Vec::with_capacity(xs.len());
    let mut acc = 1.0;
    for v in xs {
        acc *= 1.0 + v;
        out.push(acc);
    }
    out
}

pub fn cummax(xs: &[f64]) -> Vec<f64> {
    let mut out = Vec::with_capacity(xs.len());
    let mut m = f64::NEG_INFINITY;
    for v in xs {
        if *v > m {
            m = *v;
        }
        out.push(m);
    }
    out
}

/// Biased skewness, matching `scipy.stats.skew` (bias=True).
pub fn skew_bias(xs: &[f64]) -> f64 {
    let n = xs.len();
    if n == 0 {
        return f64::NAN;
    }
    let m = mean(xs);
    let m2 = xs.iter().map(|v| (v - m).powi(2)).sum::<f64>() / n as f64;
    let m3 = xs.iter().map(|v| (v - m).powi(3)).sum::<f64>() / n as f64;
    if m2 == 0.0 {
        return f64::NAN;
    }
    m3 / m2.powf(1.5)
}

/// Pearson kurtosis (not excess), matching `scipy.stats.kurtosis(fisher=False)`.
pub fn kurtosis_pearson(xs: &[f64]) -> f64 {
    let n = xs.len();
    if n == 0 {
        return f64::NAN;
    }
    let m = mean(xs);
    let m2 = xs.iter().map(|v| (v - m).powi(2)).sum::<f64>() / n as f64;
    let m4 = xs.iter().map(|v| (v - m).powi(4)).sum::<f64>() / n as f64;
    if m2 == 0.0 {
        return f64::NAN;
    }
    m4 / m2.powi(2)
}

pub fn median_sorted(vals: &mut [f64]) -> f64 {
    if vals.is_empty() {
        return f64::NAN;
    }
    vals.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let n = vals.len();
    if n % 2 == 1 {
        vals[n / 2]
    } else {
        0.5 * (vals[n / 2 - 1] + vals[n / 2])
    }
}

pub fn rolling_median(xs: &[f64], window: usize, min_periods: usize) -> Vec<f64> {
    let mut out = vec![f64::NAN; xs.len()];
    if window == 0 {
        return out;
    }
    for i in 0..xs.len() {
        let lo = i.saturating_sub(window - 1);
        let mut vals: Vec<f64> = xs[lo..=i].iter().copied().filter(|v| !v.is_nan()).collect();
        if vals.len() >= min_periods {
            out[i] = median_sorted(&mut vals);
        }
    }
    out
}

/// Exponentially weighted variance, `adjust=False`, debias on.
/// Matches `pandas.Series.ewm(span=..., adjust=False).var(bias=False)`.
pub fn ewm_var(xs: &[f64], span: usize, min_periods: usize) -> Vec<f64> {
    let alpha = 2.0 / (span as f64 + 1.0);
    let old_wt_factor = 1.0 - alpha;
    let new_wt = alpha;
    let mut output = vec![f64::NAN; xs.len()];
    let mut mean = f64::NAN;
    let mut cov = 0.0;
    let mut sum_wt = 1.0;
    let mut sum_wt2 = 1.0;
    let mut old_wt = 1.0;
    let mut nobs: usize = 0;
    for i in 0..xs.len() {
        let cur = xs[i];
        let is_obs = !cur.is_nan();
        if mean.is_nan() {
            if is_obs {
                mean = cur;
                cov = 0.0;
                sum_wt = 1.0;
                sum_wt2 = 1.0;
                old_wt = 1.0;
                nobs = 1;
            } else {
                continue;
            }
        } else {
            // pandas default ignore_na=False: a missing point still decays the weights.
            sum_wt *= old_wt_factor;
            sum_wt2 *= old_wt_factor * old_wt_factor;
            old_wt *= old_wt_factor;
            if is_obs {
                let old_mean = mean;
                let denom_w = old_wt + new_wt;
                if mean != cur {
                    mean = (old_wt * old_mean + new_wt * cur) / denom_w;
                }
                cov = (old_wt * (cov + (old_mean - mean) * (old_mean - mean))
                    + new_wt * (cur - mean) * (cur - mean))
                    / denom_w;
                sum_wt += new_wt;
                sum_wt2 += new_wt * new_wt;
                old_wt += new_wt;
                sum_wt /= old_wt;
                sum_wt2 /= old_wt * old_wt;
                old_wt = 1.0;
                nobs += 1;
            }
        }
        if nobs >= min_periods {
            let numerator = sum_wt * sum_wt;
            let denominator = numerator - sum_wt2;
            if denominator > 0.0 {
                output[i] = numerator / denominator * cov;
            }
        }
    }
    output
}

pub fn ewm_std(xs: &[f64], span: usize, min_periods: usize) -> Vec<f64> {
    ewm_var(xs, span, min_periods)
        .into_iter()
        .map(|v| if v.is_nan() { v } else { v.max(0.0).sqrt() })
        .collect()
}

/// CPython `json.dumps` float spelling (shortest round-trip, fixed vs scientific).
pub fn py_json_float(x: f64) -> String {
    if x.is_nan() {
        return "NaN".to_string();
    }
    if x.is_infinite() {
        return if x.is_sign_negative() {
            "-Infinity".to_string()
        } else {
            "Infinity".to_string()
        };
    }
    if x == 0.0 {
        return if x.is_sign_negative() {
            "-0.0".to_string()
        } else {
            "0.0".to_string()
        };
    }
    let neg = x.is_sign_negative();
    let mut buf = ryu::Buffer::new();
    let raw = buf.format_finite(x.abs());
    let (digits, pow) = ryu_to_dec(raw);
    let mut s = format_python_digits(&digits, pow);
    if neg {
        s.insert(0, '-');
    }
    s
}

fn ryu_to_dec(s: &str) -> (String, i32) {
    let (mant, exp10) = match s.split_once(['e', 'E']) {
        Some((m, e)) => (m, e.parse::<i32>().unwrap_or(0)),
        None => (s, 0),
    };
    let mut raw_digits = String::new();
    let mut point: Option<i32> = None;
    for ch in mant.chars() {
        if ch == '.' {
            point = Some(raw_digits.len() as i32);
        } else if ch.is_ascii_digit() {
            raw_digits.push(ch);
        }
    }
    let raw_len = raw_digits.len() as i32;
    let point = point.unwrap_or(raw_len);
    let pow = exp10 - (raw_len - point);
    let lead = raw_digits.bytes().take_while(|b| *b == b'0').count();
    if lead == raw_digits.len() {
        return ("0".to_string(), 0);
    }
    (raw_digits[lead..].to_string(), pow)
}

fn format_python_digits(digits: &str, pow: i32) -> String {
    let len = digits.len() as i32;
    let sci = pow + len - 1;
    if (-4..=15).contains(&sci) {
        if sci >= 0 && sci < len {
            let cut = (sci as usize) + 1;
            let (a, b) = digits.split_at(cut);
            if b.is_empty() {
                format!("{a}.0")
            } else {
                format!("{a}.{b}")
            }
        } else if sci >= len {
            let extra = (sci - (len - 1)) as usize;
            format!("{}{}.0", digits, "0".repeat(extra))
        } else {
            let zeros = (-sci - 1) as usize;
            format!("0.{}{}", "0".repeat(zeros), digits)
        }
    } else {
        let rest = &digits[1..];
        let mant = if rest.is_empty() {
            digits[..1].to_string()
        } else {
            format!("{}.{}", &digits[..1], rest)
        };
        let sign = if sci < 0 { '-' } else { '+' };
        format!("{mant}e{sign}{:02}", sci.abs())
    }
}

pub fn canonical_json(value: &serde_json::Value) -> String {
    canonical_value(value)
}

fn canonical_value(value: &serde_json::Value) -> String {
    use serde_json::Value;
    match value {
        Value::Null => "null".to_string(),
        Value::Bool(true) => "true".to_string(),
        Value::Bool(false) => "false".to_string(),
        Value::Number(n) => {
            if let Some(i) = n.as_i64() {
                // serde_json parses `1.0` as f64, and integers as i64/u64.
                if n.as_f64()
                    .map(|f| {
                        f == i as f64
                            && !n.to_string().contains('.')
                            && !n.to_string().contains('e')
                            && !n.to_string().contains('E')
                    })
                    .unwrap_or(false)
                    || n.is_i64() && !n.to_string().contains('.')
                {
                    return i.to_string();
                }
            }
            if let Some(u) = n.as_u64() {
                if !n.to_string().contains('.') && !n.to_string().contains(['e', 'E']) {
                    return u.to_string();
                }
            }
            if let Some(f) = n.as_f64() {
                py_json_float(f)
            } else {
                n.to_string()
            }
        }
        Value::String(s) => serde_json::to_string(s).unwrap_or_else(|_| "\"\"".to_string()),
        Value::Array(items) => {
            let parts: Vec<String> = items.iter().map(canonical_value).collect();
            format!("[{}]", parts.join(","))
        }
        Value::Object(map) => {
            let mut keys: Vec<&String> = map.keys().collect();
            keys.sort();
            let parts: Vec<String> = keys
                .into_iter()
                .map(|k| {
                    format!(
                        "{}:{}",
                        serde_json::to_string(k).unwrap_or_default(),
                        canonical_value(&map[k])
                    )
                })
                .collect();
            format!("{{{}}}", parts.join(","))
        }
    }
}

pub fn sha256_hex(bytes: &[u8]) -> String {
    hex::encode(Sha256::digest(bytes))
}

pub fn config_hash_canonical(blob: &str) -> String {
    sha256_hex(blob.as_bytes())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn python_float_spellings() {
        assert_eq!(py_json_float(0.0), "0.0");
        assert_eq!(py_json_float(1.0), "1.0");
        assert_eq!(py_json_float(-1.0), "-1.0");
        assert_eq!(py_json_float(0.1), "0.1");
        assert_eq!(py_json_float(1e-4), "0.0001");
        assert_eq!(py_json_float(1e-5), "1e-05");
        assert_eq!(py_json_float(1e-6), "1e-06");
        assert_eq!(py_json_float(1e16), "1e+16");
        assert_eq!(py_json_float(10.0), "10.0");
        assert_eq!(py_json_float(0.02), "0.02");
        assert_eq!(py_json_float(1.0000000000000002), "1.0000000000000002");
        assert_eq!(py_json_float(std::f64::consts::PI), "3.141592653589793");
    }

    #[test]
    fn ewm_std_matches_pandas_golden() {
        let x = [
            0.1257302210933933,
            -0.1321048632913019,
            0.6404226504432821,
            0.10490011715303971,
            -0.535669373161111,
            0.36159505490948474,
            1.3040000451301372,
            0.9470809631292422,
        ];
        let expect = [
            f64::NAN,
            0.18231693659622372,
            0.31062126260841955,
            0.25347017295287905,
            0.3529515934135977,
            0.3306573946666604,
            0.5240489949001543,
            0.5417926685326921,
        ];
        let got = ewm_std(&x, 20, 1);
        for (a, b) in got.iter().zip(expect) {
            if b.is_nan() {
                assert!(a.is_nan());
            } else {
                assert!((a - b).abs() < 1e-12, "{a} vs {b}");
            }
        }
    }
}
