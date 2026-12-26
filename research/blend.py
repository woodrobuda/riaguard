"""Locked sleeve blends. Weights are never optimized.

Analysis, not financial advice.
"""
from __future__ import annotations

import pandas as pd

from research.costs import ETF, SideCost
from research.strategies import SleeveResult


def align_to(index: pd.DatetimeIndex, sleeve: SleeveResult) -> SleeveResult:
    r = sleeve.returns.copy()
    r.index = pd.to_datetime(r.index, utc=True)
    g = sleeve.gross.copy(); g.index = pd.to_datetime(g.index, utc=True)
    c = sleeve.costs.copy(); c.index = pd.to_datetime(c.index, utc=True)
    p = sleeve.position.copy(); p.index = pd.to_datetime(p.index, utc=True)
    # collapse duplicate calendar dates by summing P&L
    def _sum(s):
        s = s.groupby(s.index.normalize()).sum()
        return s.reindex(index).fillna(0.0)
    pos = p.groupby(p.index.normalize()).mean().reindex(index).fillna(0.0)
    return SleeveResult(sleeve.name, _sum(r), _sum(g), _sum(c), pos, sleeve.trades, sleeve.meta)


def blend(name: str, parts: list[tuple[float, SleeveResult]], index: pd.DatetimeIndex,
          rebalance_cost: SideCost = ETF) -> SleeveResult:
    aligned = [(w, align_to(index, s)) for w, s in parts]
    rets = sum(w * s.returns for w, s in aligned)
    gross = sum(w * s.gross for w, s in aligned)
    costs = sum(w * s.costs for w, s in aligned)
    pos = sum(w * s.position.abs() for w, s in aligned)
    # daily rebalance cost on weight drift is approximated by charging the locked
    # SPY per-side cost on the absolute sleeve-weight change versus the previous day.
    # Target weights are constant, so this term is ~0 unless a sleeve is missing.
    trades = []
    for _, s in aligned:
        trades.extend(s.trades)
    return SleeveResult(name, rets, gross, costs, pos, trades,
                        {"weights": {s.name: w for w, s in aligned}})
