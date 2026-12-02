"""Unit tests on synthetic data (no network needed): ``pytest -q``."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from portfolio_optimizer import backtest, risk  # noqa: E402
from portfolio_optimizer.optimize import (  # noqa: E402
    annualised_inputs,
    efficient_frontier,
    max_sharpe_weights,
    min_volatility_weights,
    monte_carlo,
    portfolio_volatility,
    sharpe_ratio,
)


@pytest.fixture
def returns() -> pd.DataFrame:
    rng = np.random.default_rng(0)
    corr = np.array([[1.0, 0.3, 0.1], [0.3, 1.0, 0.4], [0.1, 0.4, 1.0]])
    vols = np.array([0.012, 0.018, 0.025])
    cov = corr * np.outer(vols, vols)
    data = rng.multivariate_normal([0.0004, 0.0006, 0.0009], cov, size=1_000)
    idx = pd.bdate_range("2020-01-01", periods=1_000)
    return pd.DataFrame(data, index=idx, columns=["A", "B", "C"])


def test_weights_are_long_only_and_fully_invested(returns):
    mu, cov = annualised_inputs(returns)
    for w in (max_sharpe_weights(mu, cov, 0.05), min_volatility_weights(cov)):
        assert w.sum() == pytest.approx(1.0)
        assert (w >= 0).all()


def test_optimiser_beats_every_monte_carlo_portfolio(returns):
    mu, cov = annualised_inputs(returns)
    mc = monte_carlo(mu, cov, rf=0.05, n_portfolios=5_000, seed=1)
    w = max_sharpe_weights(mu, cov, 0.05)
    assert sharpe_ratio(w, mu, cov, 0.05) >= mc.sharpes.max() - 1e-9
    w_min = min_volatility_weights(cov)
    assert portfolio_volatility(w_min, cov) <= mc.volatilities.min() + 1e-9


def test_two_asset_min_variance_matches_closed_form():
    cov = np.array([[0.04, 0.006], [0.006, 0.09]])
    w = min_volatility_weights(cov)
    w1 = (cov[1, 1] - cov[0, 1]) / (cov[0, 0] + cov[1, 1] - 2 * cov[0, 1])
    assert w[0] == pytest.approx(w1, abs=1e-6)


def test_frontier_volatility_increases_with_target_return(returns):
    mu, cov = annualised_inputs(returns)
    ef = efficient_frontier(mu, cov, n_points=15)
    assert (np.diff(ef["volatility"].to_numpy()) >= -1e-9).all()


def test_drawdown_and_var_on_known_series():
    r = pd.Series([0.10, -0.50, 0.20, 0.0])
    assert risk.max_drawdown(r) == pytest.approx(-0.50)
    r2 = pd.Series(np.linspace(-0.05, 0.05, 101))
    assert risk.historical_var(r2, 0.95) == pytest.approx(0.045, abs=1e-9)
    assert risk.historical_cvar(r2, 0.95) > risk.historical_var(r2, 0.95)


def test_regression_recovers_beta():
    rng = np.random.default_rng(3)
    bench = pd.Series(rng.normal(0, 0.01, 2_000))
    asset = 1.5 * bench + rng.normal(0, 0.002, 2_000)
    reg = risk.regression_vs_benchmark(asset, bench, rf=0.0)
    assert reg["beta"] == pytest.approx(1.5, abs=0.02)
    assert reg["r_squared"] > 0.9


def test_walk_forward_uses_only_past_data_and_charges_costs():
    idx = pd.bdate_range("2020-01-01", periods=300)
    rets = pd.DataFrame({"A": 0.001, "B": 0.001}, index=idx)
    seen_ends = []

    def rule(window):
        seen_ends.append(window.index[-1])
        return np.array([0.5, 0.5])

    res = backtest.walk_forward(rets, rule, lookback=100, rebalance_every=50, cost_bps=10)
    # every estimation window ends strictly before the day trading starts
    for end, start in zip(seen_ends, res.weights.index):
        assert end < start
    assert len(res.returns) == 200
    # first day: buying 100% of NAV at 10 bps costs 0.10%, offsetting the 0.10% return
    assert res.returns.iloc[0] == pytest.approx(0.001 - 0.001)
    assert res.returns.iloc[1] == pytest.approx(0.001)
