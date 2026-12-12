// Copyright 2026 Roy Woods
// SPDX-License-Identifier: Apache-2.0

//! Causal train/test splits. Index arrays only; nothing here places an order.

use crate::{msg, Result};

pub fn walk_forward_splits(
    n: usize,
    train: usize,
    test: usize,
    step: Option<usize>,
    expanding: bool,
    gap: usize,
) -> Result<Vec<(Vec<usize>, Vec<usize>)>> {
    if train == 0 || test == 0 {
        return Err(msg("train and test must be > 0"));
    }
    let step = step.unwrap_or(test);
    let mut out = Vec::new();
    let mut start = 0usize;
    while start + train + gap < n {
        let tr_lo = if expanding { 0 } else { start };
        let tr: Vec<usize> = (tr_lo..start + train).collect();
        let te_lo = start + train + gap;
        let te_hi = (te_lo + test).min(n);
        if te_lo >= te_hi {
            break;
        }
        let te: Vec<usize> = (te_lo..te_hi).collect();
        out.push((tr, te));
        start += step;
    }
    Ok(out)
}

pub fn purged_kfold(
    n: usize,
    k: usize,
    purge: usize,
    embargo: usize,
) -> Result<Vec<(Vec<usize>, Vec<usize>)>> {
    if k < 2 {
        return Err(msg("k >= 2"));
    }
    let base = n / k;
    let extra = n % k;
    let mut folds = Vec::new();
    let mut start = 0usize;
    for i in 0..k {
        let size = base + usize::from(i < extra);
        folds.push((start..start + size).collect::<Vec<_>>());
        start += size;
    }
    let mut out = Vec::new();
    for te in &folds {
        let lo = te[0];
        let hi = *te.last().unwrap();
        let tr: Vec<usize> = (0..n)
            .filter(|&idx| idx + purge < lo || idx > hi + embargo)
            .collect();
        // idx < lo - purge is the Python form. When purge > lo, idx + purge < lo is never true for idx>=0
        // Python: idx < lo - purge. If lo < purge, lo - purge is negative, idx < negative is false for idx>=0.
        // My filter `idx + purge < lo` equals `idx < lo - purge` when no overflow. Good.
        let _ = hi;
        out.push((tr, te.clone()));
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn walk_forward_known() {
        let f = walk_forward_splits(100, 50, 20, None, false, 0).unwrap();
        let ends: Vec<_> = f
            .iter()
            .map(|(tr, te)| (tr[0], *tr.last().unwrap(), te[0], *te.last().unwrap()))
            .collect();
        assert_eq!(
            ends,
            vec![(0, 49, 50, 69), (20, 69, 70, 89), (40, 89, 90, 99)]
        );
        let g = walk_forward_splits(100, 50, 20, None, true, 5).unwrap();
        for (tr, te) in &g {
            assert_eq!(tr[0], 0);
            assert_eq!(te[0], tr.last().unwrap() + 6);
            assert!(tr.iter().max() < te.iter().min());
        }
    }

    #[test]
    fn purged_known() {
        let folds = purged_kfold(100, 5, 3, 2).unwrap();
        assert_eq!(folds.len(), 5);
        let (tr, te) = &folds[2];
        assert_eq!(te[0], 40);
        assert_eq!(*te.last().unwrap(), 59);
        let banned: std::collections::HashSet<usize> = (37..62).collect();
        assert!(tr.iter().all(|i| !banned.contains(i)));
        assert!(tr.contains(&36) && tr.contains(&62));
    }
}
