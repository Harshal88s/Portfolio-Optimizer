"""Walk-forward (out-of-sample) backtest of allocation rules.

At each rebalance date the rule sees only the trailing ``lookback`` days of
returns, chooses weights, and those weights are then held (and allowed to
drift with prices) until the next rebalance. This removes the look-ahead
bias of judging a max-Sharpe portfolio on the same data it was fitted to.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
import pandas as pd

WeightRule = Callable[[pd.DataFrame], np.ndarray]


@dataclass
class BacktestResult:
    returns: pd.Series  # daily net portfolio returns
    weights: pd.DataFrame  # target weights at each rebalance date
    turnover: pd.Series  # one-way turnover at each rebalance


def walk_forward(
    asset_returns: pd.DataFrame,
    rule: WeightRule,
    lookback: int = 252,
    rebalance_every: int = 63,
    cost_bps: float = 10.0,
) -> BacktestResult:
    if len(asset_returns) <= lookback:
        raise ValueError("Not enough history for the chosen lookback window.")

    n_assets = asset_returns.shape[1]
    current = np.zeros(n_assets)  # start in cash
    daily, target_rows, turnover_rows = [], [], []

    for start in range(lookback, len(asset_returns), rebalance_every):
        window = asset_returns.iloc[start - lookback : start]
        target = np.asarray(rule(window), dtype=float)
        date = asset_returns.index[start]
        traded = float(np.abs(target - current).sum())  # buys + sells, fraction of NAV
        cost = traded * cost_bps / 10_000  # every rupee traded pays cost_bps
        trade = traded / 2  # one-way turnover, reported
        target_rows.append(pd.Series(target, index=asset_returns.columns, name=date))
        turnover_rows.append(pd.Series({date: trade}))

        holding = asset_returns.iloc[start : start + rebalance_every].to_numpy()
        w = target.copy()
        for i, r in enumerate(holding):
            port_r = float(w @ r)
            if i == 0:
                port_r -= cost
            daily.append(port_r)
            w = w * (1 + r)
            w = w / w.sum()  # weights drift with prices
        current = w

    index = asset_returns.index[lookback : lookback + len(daily)]
    return BacktestResult(
        returns=pd.Series(daily, index=index),
        weights=pd.DataFrame(target_rows),
        turnover=pd.concat(turnover_rows),
    )
