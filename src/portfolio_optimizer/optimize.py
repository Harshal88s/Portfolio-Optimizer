"""Mean-variance optimisation: Monte Carlo search and exact (SLSQP) solutions.

All inputs are annualised: ``mu`` is the vector of expected annual returns
(arithmetic mean daily return x 252) and ``cov`` the annualised covariance
matrix (daily covariance x 252). Portfolios are long-only and fully invested
unless other bounds are given.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.optimize import minimize

TRADING_DAYS = 252


def annualised_inputs(daily_returns: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    mu = daily_returns.mean().to_numpy() * TRADING_DAYS
    cov = daily_returns.cov().to_numpy() * TRADING_DAYS
    return mu, cov


def portfolio_return(w: np.ndarray, mu: np.ndarray) -> float:
    return float(w @ mu)


def portfolio_volatility(w: np.ndarray, cov: np.ndarray) -> float:
    return float(np.sqrt(w @ cov @ w))


def sharpe_ratio(w: np.ndarray, mu: np.ndarray, cov: np.ndarray, rf: float) -> float:
    return (portfolio_return(w, mu) - rf) / portfolio_volatility(w, cov)


@dataclass
class MonteCarloResult:
    weights: np.ndarray  # shape (n_portfolios, n_assets)
    returns: np.ndarray
    volatilities: np.ndarray
    sharpes: np.ndarray

    @property
    def max_sharpe_idx(self) -> int:
        return int(np.argmax(self.sharpes))

    @property
    def min_vol_idx(self) -> int:
        return int(np.argmin(self.volatilities))


def monte_carlo(
    mu: np.ndarray, cov: np.ndarray, rf: float, n_portfolios: int = 25_000, seed: int = 777
) -> MonteCarloResult:
    """Sample random long-only portfolios.

    Weights are drawn uniformly on [0, 1) and normalised to sum to 1 (the
    same scheme as the original notebook). This does not sample the simplex
    uniformly, which is one reason the exact optimiser below is preferred for
    the final answer; the simulation is kept to visualise the feasible set.
    """
    rng = np.random.default_rng(seed)
    w = rng.random((n_portfolios, len(mu)))
    w /= w.sum(axis=1, keepdims=True)
    rets = w @ mu
    vols = np.sqrt(np.einsum("ij,jk,ik->i", w, cov, w))
    return MonteCarloResult(w, rets, vols, (rets - rf) / vols)


def _solve(objective, n_assets: int, bounds, extra_constraints=()) -> np.ndarray:
    constraints = [{"type": "eq", "fun": lambda w: np.sum(w) - 1.0}, *extra_constraints]
    x0 = np.full(n_assets, 1.0 / n_assets)
    res = minimize(
        objective,
        x0,
        method="SLSQP",
        bounds=[bounds] * n_assets,
        constraints=constraints,
        options={"ftol": 1e-12, "maxiter": 1_000},
    )
    if not res.success:
        raise RuntimeError(f"Optimisation failed: {res.message}")
    w = res.x
    if bounds[0] is not None and bounds[0] >= 0:
        w = np.clip(w, 0.0, None)  # remove tiny negative solver noise
    return w / w.sum()


def max_sharpe_weights(
    mu: np.ndarray, cov: np.ndarray, rf: float, bounds: tuple[float, float] = (0.0, 1.0)
) -> np.ndarray:
    return _solve(lambda w: -sharpe_ratio(w, mu, cov, rf), len(mu), bounds)


def min_volatility_weights(
    cov: np.ndarray, bounds: tuple[float, float] = (0.0, 1.0)
) -> np.ndarray:
    return _solve(lambda w: portfolio_volatility(w, cov), cov.shape[0], bounds)


def efficient_frontier(
    mu: np.ndarray,
    cov: np.ndarray,
    n_points: int = 40,
    bounds: tuple[float, float] = (0.0, 1.0),
) -> pd.DataFrame:
    """Minimum-volatility portfolio for each target return between the
    minimum-variance portfolio's return and the highest single-asset return."""
    w_min = min_volatility_weights(cov, bounds)
    targets = np.linspace(portfolio_return(w_min, mu), mu.max(), n_points)
    rows = []
    for target in targets:
        cons = ({"type": "eq", "fun": lambda w, t=target: portfolio_return(w, mu) - t},)
        try:
            w = _solve(lambda w: portfolio_volatility(w, cov), len(mu), bounds, cons)
        except RuntimeError:
            continue
        rows.append({"return": target, "volatility": portfolio_volatility(w, cov), "weights": w})
    return pd.DataFrame(rows)


def equal_weights(n_assets: int) -> np.ndarray:
    return np.full(n_assets, 1.0 / n_assets)
