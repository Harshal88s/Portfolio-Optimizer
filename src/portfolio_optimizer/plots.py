"""Charts written to the results folder."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from .optimize import MonteCarloResult, portfolio_return, portfolio_volatility  # noqa: E402
from .risk import drawdown_series  # noqa: E402

COLORS = {
    "Max Sharpe": "#1E3A8A",
    "Min volatility": "#15803D",
    "Equal weight": "#B45309",
    "Nifty 50": "#6B7280",
}


def _save(fig, path: Path) -> None:
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def normalised_prices(prices: pd.DataFrame, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(10, 5))
    (prices / prices.iloc[0] * 100).plot(ax=ax, lw=1.5)
    ax.set_ylabel("Value of ₹100 invested")
    ax.set_title("Adjusted prices, rebased to 100")
    ax.grid(alpha=0.3)
    _save(fig, path)


def frontier(
    mc: MonteCarloResult,
    frontier_df: pd.DataFrame,
    portfolios: dict[str, np.ndarray],
    mu: np.ndarray,
    cov: np.ndarray,
    names: list[str],
    path: Path,
) -> None:
    fig, ax = plt.subplots(figsize=(10, 7))
    sc = ax.scatter(mc.volatilities, mc.returns, c=mc.sharpes, cmap="viridis", s=4, alpha=0.4)
    fig.colorbar(sc, ax=ax, label="Sharpe ratio")
    ax.plot(frontier_df["volatility"], frontier_df["return"], "k--", lw=1.5, label="Efficient frontier")
    for label, w in portfolios.items():
        ax.scatter(
            portfolio_volatility(w, cov), portfolio_return(w, mu),
            marker="*", s=350, color=COLORS.get(label, "red"), edgecolor="white", label=label, zorder=5,
        )
    asset_vol = np.sqrt(np.diag(cov))
    ax.scatter(asset_vol, mu, marker="o", s=60, color="black", zorder=4)
    for name, x, y in zip(names, asset_vol, mu):
        right_edge = x == asset_vol.max()  # keep the right-most label inside the axes
        ax.annotate(name, (x, y), xytext=(-8 if right_edge else 6, 0), textcoords="offset points",
                    fontsize=9, ha="right" if right_edge else "left", va="center")
    ax.set_xlabel("Annualised volatility")
    ax.set_ylabel("Annualised return")
    ax.set_title(f"{len(mc.sharpes):,} simulated portfolios and the efficient frontier (in-sample)")
    ax.legend(loc="lower right")
    ax.grid(alpha=0.3)
    _save(fig, path)


def wealth_and_drawdown(returns: pd.DataFrame, path: Path) -> None:
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 7), sharex=True, height_ratios=[2, 1])
    for col in returns:
        ax1.plot((1 + returns[col]).cumprod() * 100, lw=1.6, label=col, color=COLORS.get(col))
        ax2.plot(drawdown_series(returns[col]) * 100, lw=1.2, color=COLORS.get(col))
    ax1.set_ylabel("Value of ₹100")
    ax1.set_title("Walk-forward (out-of-sample) performance")
    ax1.legend()
    ax1.grid(alpha=0.3)
    ax2.set_ylabel("Drawdown (%)")
    ax2.grid(alpha=0.3)
    _save(fig, path)


def weights_over_time(weights: pd.DataFrame, title: str, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(10, 4.5))
    ax.stackplot(weights.index, weights.T.to_numpy(), labels=weights.columns, step="post", alpha=0.85)
    ax.set_ylim(0, 1)
    ax.set_ylabel("Weight")
    ax.set_title(title)
    ax.legend(loc="upper left", fontsize=8, ncols=len(weights.columns))
    _save(fig, path)
