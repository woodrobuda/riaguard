// Copyright 2026 Roy Woods
// SPDX-License-Identifier: Apache-2.0

//! Transaction-cost model for simulated positions.
//! Rates are basis points of traded notional. Nothing is executed.

#[derive(Clone, Debug)]
pub struct CostModel {
    pub commission_bps: f64,
    pub half_spread_bps: f64,
    pub slippage_bps: f64,
    pub vol_slippage_k: f64,
    pub borrow_bps_per_year: f64,
    pub periods_per_year: f64,
}

impl Default for CostModel {
    fn default() -> Self {
        Self {
            commission_bps: 1.0,
            half_spread_bps: 1.0,
            slippage_bps: 2.0,
            vol_slippage_k: 0.0,
            borrow_bps_per_year: 0.0,
            periods_per_year: 252.0,
        }
    }
}

impl CostModel {
    pub fn new(
        commission_bps: f64,
        half_spread_bps: f64,
        slippage_bps: f64,
        vol_slippage_k: f64,
        borrow_bps_per_year: f64,
        periods_per_year: f64,
    ) -> Self {
        Self {
            commission_bps,
            half_spread_bps,
            slippage_bps,
            vol_slippage_k,
            borrow_bps_per_year,
            periods_per_year,
        }
    }

    pub fn zero() -> Self {
        Self {
            commission_bps: 0.0,
            half_spread_bps: 0.0,
            slippage_bps: 0.0,
            vol_slippage_k: 0.0,
            borrow_bps_per_year: 0.0,
            periods_per_year: 252.0,
        }
    }

    pub fn per_side_bps(&self) -> f64 {
        self.commission_bps + self.half_spread_bps + self.slippage_bps
    }

    pub fn trade_cost(&self, dpos: &[f64], vol: Option<&[f64]>) -> Vec<f64> {
        let mut bps = vec![self.per_side_bps(); dpos.len()];
        if self.vol_slippage_k != 0.0 {
            if let Some(vol) = vol {
                for (i, b) in bps.iter_mut().enumerate() {
                    let v = vol.get(i).copied().unwrap_or(0.0);
                    let v = if v.is_nan() { 0.0 } else { v };
                    *b += self.vol_slippage_k * v * 1e4;
                }
            }
        }
        dpos.iter()
            .zip(&bps)
            .map(|(d, b)| d.abs() * b / 1e4)
            .collect()
    }

    pub fn holding_cost(&self, pos: &[f64]) -> Vec<f64> {
        if self.borrow_bps_per_year == 0.0 {
            return vec![0.0; pos.len()];
        }
        pos.iter()
            .map(|p| p.min(0.0).abs() * self.borrow_bps_per_year / 1e4 / self.periods_per_year)
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn borrow_and_vol_slippage() {
        let cm = CostModel::new(0.0, 0.0, 0.0, 0.0, 252.0, 252.0);
        let h = cm.holding_cost(&[-1.0, 1.0, -0.5]);
        assert!((h[0] - 1e-4).abs() < 1e-15);
        assert_eq!(h[1], 0.0);
        assert!((h[2] - 0.5e-4).abs() < 1e-15);
        let cm2 = CostModel::new(0.0, 0.0, 0.0, 0.1, 0.0, 252.0);
        let c = cm2.trade_cost(&[1.0, 0.0, 0.0], Some(&[0.01, 0.01, 0.01]));
        assert!((c[0] - 0.001).abs() < 1e-15);
    }
}
