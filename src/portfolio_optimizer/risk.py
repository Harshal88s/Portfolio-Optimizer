"""Risk and performance statistics for a daily return series."""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import norm

TRADING_DAYS = 252


def cagr(returns: pd.Series) -> float:
    growth = float((1 + returns).prod())
    years = len(returns) / TRADING_DAYS
    return growth ** (1 / years) - 1


def annualised_volatility(returns: pd.Series) -> float:
    return float(returns.std(ddof=1) * np.sqrt(TRADING_DAYS))


def sharpe(returns: pd.Series, rf: float) -> float:
    """Annualised arithmetic excess return divided by annualised volatility,
    the same definition the optimiser uses."""
    excess = returns.mean() * TRADING_DAYS - rf
    return float(excess / annualised_volatility(returns))


def sortino(returns: pd.Series, rf: float) -> float:
    daily_rf = rf / TRADING_DAYS
    downside = np.minimum(returns - daily_rf, 0.0)
    downside_dev = np.sqrt((downside**2).mean()) * np.sqrt(TRADING_DAYS)
    return float((returns.mean() * TRADING_DAYS - rf) / downside_dev)


def drawdown_series(returns: pd.Series) -> pd.Series:
    wealth = (1 + returns).cumprod()
    return wealth / wealth.cummax() - 1


def max_drawdown(returns: pd.Series) -> float:
    return float(drawdown_series(returns).min())


def historical_var(returns: pd.Series, level: float = 0.95) -> float:
    """One-day Value at Risk as a positive loss fraction (empirical quantile)."""
    return float(-np.quantile(returns, 1 - level))


def historical_cvar(returns: pd.Series, level: float = 0.95) -> float:
    """Expected shortfall: mean loss on days at or beyond the VaR threshold."""
    threshold = np.quantile(returns, 1 - level)
    return float(-returns[returns <= threshold].mean())


def parametric_var(returns: pd.Series, level: float = 0.95) -> float:
    """One-day Gaussian VaR. Usually understates tail risk for equities."""
    return float(-(returns.mean() + norm.ppf(1 - level) * returns.std(ddof=1)))


def regression_vs_benchmark(
    returns: pd.Series, benchmark: pd.Series, rf: float
) -> dict[str, float]:
    """OLS of daily excess returns on benchmark excess returns (CAPM form).

    Returns annualised alpha, beta and R-squared.
    """
    daily_rf = rf / TRADING_DAYS
    joined = pd.concat([returns, benchmark], axis=1, join="inner").dropna()
    y = joined.iloc[:, 0].to_numpy() - daily_rf
    x = joined.iloc[:, 1].to_numpy() - daily_rf
    X = np.column_stack([np.ones_like(x), x])
    (alpha, beta), *_ = np.linalg.lstsq(X, y, rcond=None)
    fitted = X @ np.array([alpha, beta])
    ss_res = float(((y - fitted) ** 2).sum())
    ss_tot = float(((y - y.mean()) ** 2).sum())
    return {
        "alpha_ann": float(alpha * TRADING_DAYS),
        "beta": float(beta),
        "r_squared": 1 - ss_res / ss_tot,
    }


def summary(
    returns: pd.Series, rf: float, benchmark: pd.Series | None = None
) -> dict[str, float]:
    out = {
        "CAGR": cagr(returns),
        "Ann. volatility": annualised_volatility(returns),
        "Sharpe": sharpe(returns, rf),
        "Sortino": sortino(returns, rf),
        "Max drawdown": max_drawdown(returns),
        "1-day VaR 95% (hist.)": historical_var(returns),
        "1-day CVaR 95% (hist.)": historical_cvar(returns),
        "1-day VaR 95% (normal)": parametric_var(returns),
    }
    if benchmark is not None:
        reg = regression_vs_benchmark(returns, benchmark, rf)
        out["Beta vs benchmark"] = reg["beta"]
        out["Alpha (ann.)"] = reg["alpha_ann"]
        out["R-squared"] = reg["r_squared"]
    return out
