"""Locked transaction-cost models for the four-strategy study.

Analysis, not financial advice.
"""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class SideCost:
    commission_bps: float
    half_spread_bps: float
    slippage_bps: float

    @property
    def per_side_bps(self) -> float:
        return self.commission_bps + self.half_spread_bps + self.slippage_bps

    def scaled(self, mult: float) -> "SideCost":
        return SideCost(self.commission_bps * mult, self.half_spread_bps * mult, self.slippage_bps * mult)

    def charge(self, notional: float) -> float:
        return abs(notional) * self.per_side_bps / 1e4


ETF = SideCost(1.0, 1.0, 2.0)          # SPY / QQQ / GLD / riaguard core
NIKKEI = SideCost(1.0, 4.0, 3.0)
SPX_ORB = SideCost(0.5, 1.0, 1.5)
DAX_ORB = SideCost(0.5, 1.5, 2.0)


@dataclass(frozen=True)
class FxCost:
    spread_pips: float
    slippage_pips: float
    commission_pips: float
    pip_size: float
    stop_extra_pips: float
    funding_bps_night: float

    def scaled(self, mult: float) -> "FxCost":
        return FxCost(
            self.spread_pips * mult,
            self.slippage_pips * mult,
            self.commission_pips * mult,
            self.pip_size,
            self.stop_extra_pips * mult,
            self.funding_bps_night * mult,
        )

    def side_pips(self, stop: bool = False) -> float:
        extra = self.stop_extra_pips if stop else 0.0
        return 0.5 * self.spread_pips + self.slippage_pips + self.commission_pips + extra

    def side_return(self, price: float, stop: bool = False) -> float:
        if price <= 0:
            return 0.0
        return self.side_pips(stop) * self.pip_size / price


USDJPY = FxCost(1.0, 0.3, 0.2, 0.01, 0.3, 1.0)
EURUSD = FxCost(0.8, 0.2, 0.2, 0.0001, 0.2, 0.6)

COST_MULTIPLIERS = (0.0, 1.0, 2.0)
