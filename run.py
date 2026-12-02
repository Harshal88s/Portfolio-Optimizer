"""Run the full analysis and write tables and charts to ``results/``.

Examples
--------
    python run.py                                   # cached sample data, default settings
    python run.py --refresh                         # re-download prices from Yahoo Finance
    python run.py --tickers TCS.NS INFY.NS ITC.NS --start 2019-01-01 --end 2024-12-31
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from portfolio_optimizer import backtest, plots, risk  # noqa: E402
from portfolio_optimizer.data import (  # noqa: E402
    BENCHMARK,
    BENCHMARK_NAME,
    DEFAULT_TICKERS,
    get_prices,
    to_returns,
)
from portfolio_optimizer.optimize import (  # noqa: E402
    annualised_inputs,
    efficient_frontier,
    equal_weights,
    max_sharpe_weights,
    min_volatility_weights,
    monte_carlo,
    portfolio_return,
    portfolio_volatility,
    sharpe_ratio,
)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--tickers", nargs="+", default=list(DEFAULT_TICKERS), help="Yahoo Finance symbols")
    p.add_argument("--start", default="2020-11-18")
    p.add_argument("--end", default="2025-11-18", help="exclusive end date")
    p.add_argument("--rf", type=float, default=0.055, help="annual risk-free rate (default 5.5%%)")
    p.add_argument("--simulations", type=int, default=25_000)
    p.add_argument("--seed", type=int, default=777)
    p.add_argument("--lookback", type=int, default=252, help="walk-forward estimation window (days)")
    p.add_argument("--rebalance", type=int, default=63, help="walk-forward holding period (days)")
    p.add_argument("--cost-bps", type=float, default=10.0, help="transaction cost per side, basis points")
    p.add_argument("--data", type=Path, default=ROOT / "data" / "prices.csv", help="price cache CSV")
    p.add_argument("--out", type=Path, default=ROOT / "results")
    p.add_argument("--refresh", action="store_true", help="ignore the cache and download again")
    return p.parse_args()


def pct(x: float) -> str:
    return f"{x * 100:.2f}%"


def fmt_table(df: pd.DataFrame, pct_cols=(), num_cols=()) -> str:
    out = df.copy()
    for c in out.columns:
        if c in pct_cols:
            out[c] = out[c].map(lambda v: "–" if pd.isna(v) else pct(v))
        elif c in num_cols:
            out[c] = out[c].map(lambda v: "–" if pd.isna(v) else f"{v:.2f}")
    return out.to_markdown()


def main() -> None:
    args = parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    tickers = args.tickers
    all_prices = get_prices(tickers + [BENCHMARK], args.start, args.end, args.data, args.refresh)
    names = [DEFAULT_TICKERS.get(t, t) for t in tickers]
    prices = all_prices[tickers].rename(columns=dict(zip(tickers, names)))
    rets_all = to_returns(all_prices.rename(columns=dict(zip(tickers, names))))
    rets = rets_all[names]
    bench = rets_all[BENCHMARK].rename(BENCHMARK_NAME)

    # ------------------------------------------------------------------
    # 1. In-sample mean-variance analysis over the full window
    # ------------------------------------------------------------------
    mu, cov = annualised_inputs(rets)
    mc = monte_carlo(mu, cov, args.rf, args.simulations, args.seed)
    w_mc = mc.weights[mc.max_sharpe_idx]
    w_ms = max_sharpe_weights(mu, cov, args.rf)
    w_mv = min_volatility_weights(cov)
    w_ew = equal_weights(len(names))
    frontier_df = efficient_frontier(mu, cov)

    insample = {
        "Max Sharpe (Monte Carlo best)": w_mc,
        "Max Sharpe (SLSQP optimiser)": w_ms,
        "Min volatility (SLSQP)": w_mv,
        "Equal weight": w_ew,
    }
    rows = []
    for label, w in insample.items():
        row = {"Exp. return": portfolio_return(w, mu), "Volatility": portfolio_volatility(w, cov),
               "Sharpe": sharpe_ratio(w, mu, cov, args.rf)}
        row.update({n: wi for n, wi in zip(names, w)})
        rows.append(pd.Series(row, name=label))
    insample_df = pd.DataFrame(rows)

    asset_df = pd.DataFrame(
        {"Ann. return": mu, "Ann. volatility": np.sqrt(np.diag(cov)),
         "Sharpe": (mu - args.rf) / np.sqrt(np.diag(cov))}, index=names)

    # ------------------------------------------------------------------
    # 2. Walk-forward out-of-sample test
    # ------------------------------------------------------------------
    rules = {
        "Max Sharpe": lambda win: max_sharpe_weights(*annualised_inputs(win), args.rf),
        "Min volatility": lambda win: min_volatility_weights(annualised_inputs(win)[1]),
        "Equal weight": lambda win: equal_weights(win.shape[1]),
    }
    bt = {name: backtest.walk_forward(rets, rule, args.lookback, args.rebalance, args.cost_bps)
          for name, rule in rules.items()}
    oos = pd.DataFrame({name: res.returns for name, res in bt.items()})
    oos[BENCHMARK_NAME] = bench.loc[oos.index]

    oos_rows = {}
    for col in oos:
        stats = risk.summary(oos[col], args.rf, None if col == BENCHMARK_NAME else oos[BENCHMARK_NAME])
        if col in bt:
            stats["Avg. one-way turnover / rebalance"] = float(bt[col].turnover.mean())
        oos_rows[col] = stats
    oos_df = pd.DataFrame(oos_rows).T

    # ------------------------------------------------------------------
    # 3. Charts
    # ------------------------------------------------------------------
    plots.normalised_prices(prices.dropna(), args.out / "prices.png")
    plots.frontier(mc, frontier_df, {"Max Sharpe": w_ms, "Min volatility": w_mv, "Equal weight": w_ew},
                   mu, cov, names, args.out / "efficient_frontier.png")
    plots.wealth_and_drawdown(oos, args.out / "walk_forward.png")
    plots.weights_over_time(bt["Max Sharpe"].weights, "Walk-forward max-Sharpe weights at each rebalance",
                            args.out / "max_sharpe_weights.png")

    # ------------------------------------------------------------------
    # 4. Written report
    # ------------------------------------------------------------------
    oos_start, oos_end = oos.index[0].date(), oos.index[-1].date()
    pct_in = ["Exp. return", "Volatility", *names]
    pct_oos = ["CAGR", "Ann. volatility", "Max drawdown", "1-day VaR 95% (hist.)",
               "1-day CVaR 95% (hist.)", "1-day VaR 95% (normal)", "Alpha (ann.)",
               "Avg. one-way turnover / rebalance"]
    lines = [
        "# Results",
        "",
        f"Generated by `python run.py` with: tickers {', '.join(tickers)}; window {rets.index[0].date()} "
        f"to {rets.index[-1].date()} ({len(rets)} trading days of returns); risk-free rate {pct(args.rf)}; "
        f"{args.simulations:,} Monte Carlo portfolios (seed {args.seed}); long-only, fully invested.",
        "",
        "## 1. Individual stocks (full window)",
        "",
        fmt_table(asset_df, pct_cols=["Ann. return", "Ann. volatility"], num_cols=["Sharpe"]),
        "",
        "## 2. In-sample optimal portfolios (full window)",
        "",
        "These weights are fitted and evaluated on the same data, so their Sharpe ratios are optimistic.",
        "",
        fmt_table(insample_df, pct_cols=pct_in, num_cols=["Sharpe"]),
        "",
        "## 3. Walk-forward out-of-sample test",
        "",
        f"Weights are re-estimated every {args.rebalance} trading days from the previous {args.lookback} days "
        f"only, then held. Transaction cost {args.cost_bps:g} bps per side. Test period {oos_start} to {oos_end}.",
        "",
        fmt_table(oos_df, pct_cols=pct_oos,
                  num_cols=["Sharpe", "Sortino", "Beta vs benchmark", "R-squared"]),
        "",
        "## 4. Correlation of daily returns (full window)",
        "",
        rets_all.rename(columns={BENCHMARK: BENCHMARK_NAME}).corr().round(2).to_markdown(),
        "",
    ]
    (args.out / "summary.md").write_text("\n".join(lines), encoding="utf-8")

    metrics = {
        "settings": {
            k: (str(v.relative_to(ROOT)) if isinstance(v, Path) and v.is_relative_to(ROOT) else
                str(v) if isinstance(v, Path) else v)
            for k, v in vars(args).items()
        },
        "in_sample": insample_df.to_dict(orient="index"),
        "out_of_sample": oos_df.to_dict(orient="index"),
    }
    (args.out / "metrics.json").write_text(json.dumps(metrics, indent=2, default=float), encoding="utf-8")

    print("\n".join(lines))
    print(f"\nCharts and tables written to {args.out}")


if __name__ == "__main__":
    main()
