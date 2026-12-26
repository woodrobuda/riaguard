"""Calmar vs Sharpe walk-forward audit. Does not change production defaults.

Analysis, not financial advice.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from riaguard import engine as E
from riaguard import metrics as M
from riaguard import signals as S
from riaguard.costs import CostModel
from research.metrics_ext import slice_returns, summarize


CORE_COSTS = CostModel(commission_bps=1.0, half_spread_bps=1.0, slippage_bps=2.0,
                       borrow_bps_per_year=50.0)


def _candidates():
    return [s for g in S.DSP_GRIDS.values() for s in g]


def _safe_calmar(returns, periods_per_year=252) -> float:
    v = M.calmar(returns, periods_per_year)
    return float("-inf") if v is None or (isinstance(v, float) and np.isnan(v)) else float(v)


def walk_forward_core(close: pd.Series, select: str = "sharpe", gap: int = 0,
                      train: int = 756, test: int = 126):
    metric = M.sharpe if select == "sharpe" else _safe_calmar
    res, nets = E.walk_forward(close, _candidates(), train=train, test=test, mode="long_flat",
                               costs=CORE_COSTS, gap=gap, select_metric=metric,
                               name=f"wf_{select}_gap{gap}")
    return res, nets


def static_pick(close: pd.Series, selection_end: str, metric: str = "sharpe"):
    cands = _candidates()
    scored = []
    for sig in cands:
        r = E.run(close, sig, "long_flat", CORE_COSTS)
        sel = slice_returns(r.returns, close.index[0], selection_end)
        score = M.sharpe(sel) if metric == "sharpe" else _safe_calmar(sel)
        scored.append((score, sig, r))
    scored.sort(key=lambda x: -np.inf if not np.isfinite(x[0]) else x[0], reverse=True)
    best_score, best_sig, best_res = scored[0]
    return best_sig, best_res, [{"label": s.label, "score": float(sc) if np.isfinite(sc) else None}
                               for sc, s, _ in scored]


def neighborhood(close: pd.Series, winner_label: str, holdout_start: str, holdout_end: str) -> list[dict]:
    rows = []
    for sig in _candidates():
        r = E.run(close, sig, "long_flat", CORE_COSTS)
        h = slice_returns(r.returns, holdout_start, holdout_end)
        st = summarize(h, slice_returns(r.position, holdout_start, holdout_end), costs=slice_returns(r.costs, holdout_start, holdout_end))
        rows.append({"label": sig.label, "winner": sig.label == winner_label, **{k: st[k] for k in
                     ("CAGR", "Sharpe", "Calmar", "maxDD")}})
    return rows


def pbo_on_selection(nets: dict, start, end, n_splits: int = 10) -> dict:
    cols = {}
    for k, s in nets.items():
        cols[k] = slice_returns(s, start, end)
    mat = pd.DataFrame(cols).dropna(how="all").fillna(0.0)
    if mat.shape[1] < 2 or mat.shape[0] < n_splits:
        return {"pbo": float("nan"), "n_combinations": 0}
    return M.pbo_cscv(mat, n_splits)
