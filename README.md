# Portfolio Optimisation Engine (NSE equities)

> **Superseded.** This is the first version (four stocks, 2020 to 2025, quarterly rebalancing, risk-free 5.5%). The newer [portfolio-optimisation-engine](https://github.com/Harshal88s/portfolio-optimisation-engine) uses ten stocks, a monthly walk-forward test with transaction costs, and compares expected against delivered Sharpe. The two are not like-for-like, so their results should not be compared directly. This repository is kept for its exact SLSQP frontier and risk report.

Mean-variance portfolio optimisation for Indian stocks in Python, with a Monte Carlo search, an exact optimiser, a risk report (VaR, CVaR, drawdown, beta) and a walk-forward backtest that checks whether the "optimal" weights hold up on data they were not fitted to.

![Efficient frontier](results/efficient_frontier.png)

## Problem and motivation

Markowitz optimisation is the textbook way to size positions, but the weights it produces are fitted to historical means and covariances. A portfolio that looks best on past data can be the worst choice going forward because expected returns are estimated with large error. This project builds the standard optimiser and then tests that weakness directly.

## Objectives

1. Find the maximum-Sharpe and minimum-volatility long-only portfolios for a basket of NSE stocks.
2. Compare a 25,000-portfolio Monte Carlo search with an exact constrained optimiser.
3. Report the risk of each portfolio: volatility, Sharpe, Sortino, maximum drawdown, historical and parametric VaR/CVaR, and CAPM beta/alpha against the Nifty 50.
4. Measure out-of-sample performance with a walk-forward backtest that includes transaction costs.

## Tools

Python 3.10+, NumPy, pandas, SciPy (SLSQP optimiser, normal quantiles), Matplotlib, yfinance (data), pytest.

## Workflow

```mermaid
flowchart LR
    A[Yahoo Finance<br/>adjusted closes] --> B[data/prices.csv cache]
    B --> C[Daily returns]
    C --> D[Annualised mean and covariance]
    D --> E[Monte Carlo: 25,000 portfolios]
    D --> F[SLSQP: max Sharpe, min volatility, frontier]
    C --> G[Walk-forward backtest<br/>252-day lookback, 63-day rebalance]
    F --> G
    G --> H[Risk report: VaR, CVaR, drawdown, beta]
    E --> I[results/: charts, summary.md, metrics.json]
    F --> I
    H --> I
```

## Methodology

| Step | Detail |
|---|---|
| Data | Dividend- and split-adjusted daily closes from Yahoo Finance, 18 Nov 2020 to 17 Nov 2025 (1,234 daily returns). Default universe: Intense Technologies, TCS, HDFC Bank, Infosys; benchmark Nifty 50 (`^NSEI`). |
| Inputs | Expected return = mean daily return x 252; covariance = daily covariance x 252. |
| Risk-free rate | 5.5% a year by default. This is an assumption, roughly the level of Indian 91-day T-bill yields over 2021-2025; change it with `--rf`. |
| Monte Carlo | 25,000 random long-only weight vectors (seed 777), used to visualise the feasible set. |
| Exact optimiser | SciPy SLSQP with weights in [0, 1] summing to 1, for max Sharpe, min volatility and each point on the frontier. |
| Walk-forward test | Every 63 trading days, estimate inputs from the previous 252 days only, set weights, hold them (weights drift with prices) until the next rebalance. 10 bps cost on every rupee traded. |
| Risk metrics | CAGR, annualised volatility, Sharpe, Sortino, max drawdown, 1-day 95% VaR and CVaR (historical) and VaR (normal), OLS beta, alpha and R² against the Nifty 50. |

## Project structure

```
.
├── run.py                         # command-line entry point; writes results/
├── src/portfolio_optimizer/
│   ├── data.py                    # download, cache and load prices
│   ├── optimize.py                # Monte Carlo, max Sharpe, min volatility, frontier
│   ├── risk.py                    # performance and risk statistics, CAPM regression
│   ├── backtest.py                # walk-forward backtest with drifting weights and costs
│   └── plots.py                   # charts
├── tests/test_portfolio.py        # unit tests on synthetic data
├── data/prices.csv                # cached prices so results reproduce offline
├── results/                       # generated charts and tables
└── legacy/original_colab_script.py  # the first version of this project, kept for reference
```

## Installation

```bash
git clone https://github.com/Harshal88s/Portfolio-Optimizer.git
cd Portfolio-Optimizer
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Usage

```bash
python run.py                    # reproduce the results below from data/prices.csv
python run.py --refresh          # download fresh prices first
python run.py --tickers TCS.NS INFY.NS ITC.NS SBIN.NS --start 2019-01-01 --end 2024-12-31
python run.py --rf 0.065 --rebalance 21 --cost-bps 20
pytest -q                        # 7 unit tests, no network needed
```

`python run.py --help` lists every option. Outputs go to `results/`: `summary.md`, `metrics.json` and four charts.

## Results (default settings)

All figures below come from `results/summary.md` generated by `python run.py`.

**In-sample, full five-year window**

| Portfolio | Exp. return | Volatility | Sharpe | Intense | TCS | HDFC Bank | Infosys |
|---|---|---|---|---|---|---|---|
| Max Sharpe, Monte Carlo best of 25,000 | 28.95% | 32.76% | 0.72 | 52.5% | 0.3% | 22.9% | 24.3% |
| Max Sharpe, SLSQP | 28.53% | 32.16% | 0.72 | 51.2% | 0.0% | 23.7% | 25.1% |
| Min volatility, SLSQP | 10.62% | 16.40% | 0.31 | 3.3% | 43.1% | 45.0% | 8.7% |
| Equal weight | 18.81% | 20.92% | 0.64 | 25% | 25% | 25% | 25% |

**Walk-forward, out of sample (29 Nov 2021 to 17 Nov 2025)**

| Strategy | CAGR | Volatility | Sharpe | Max drawdown | 1-day VaR 95% | 1-day CVaR 95% | Beta | Avg. turnover |
|---|---|---|---|---|---|---|---|---|
| Max Sharpe | 4.67% | 28.77% | 0.11 | -34.71% | 2.57% | 3.76% | 1.02 | 38.9% |
| Min volatility | 5.11% | 16.46% | 0.05 | -22.22% | 1.61% | 2.33% | 0.95 | 9.1% |
| Equal weight | 9.26% | 21.47% | 0.26 | -26.34% | 1.91% | 2.69% | 1.03 | 6.7% |
| Nifty 50 | 11.49% | 13.74% | 0.46 | -16.47% | 1.35% | 1.95% | – | – |

![Walk-forward performance](results/walk_forward.png)

## Key findings

- **In sample, optimisation adds little over equal weighting here.** The max-Sharpe portfolio reaches 0.72 against 0.64 for equal weight, and it gets there by putting about half the money in one small-cap stock (Intense Technologies) whose 45% annual return over the window dominates the estimate.
- **The Monte Carlo search lands close to the exact answer** (Sharpe 0.72 both ways), but the optimiser finds it directly and also produces the full frontier.
- **Out of sample the ranking reverses.** Re-estimated every quarter on the prior year, max Sharpe delivered a 0.11 Sharpe with a 35% drawdown and about 39% one-way turnover per rebalance. Equal weight (0.26) beat both optimised portfolios, and none of the three beat simply holding the Nifty 50 (0.46) over this period.
- **VaR alone understates bad-day losses.** At 95%, the normal-distribution VaR is in fact slightly above the historical VaR for every strategy, but the historical CVaR (average loss beyond VaR) is 41-46% larger than the historical VaR, so the typical loss on a tail day is much worse than the VaR number.

The practical lesson is the well-documented one: sample mean returns are too noisy for unconstrained mean-variance weights to be trusted on their own.

## Limitations

- Four stocks is a small universe; the results describe this basket and window, not a general rule.
- Expected returns are plain historical means, the noisiest input to the model.
- Sharpe ratios use arithmetic annualised returns; CAGR in the walk-forward table is geometric.
- Yahoo Finance adjusted prices can be revised; `data/prices.csv` pins the data used for the published results.
- No taxes, slippage beyond the flat cost, or liquidity limits (relevant for a small cap such as Intense Technologies).

## Possible extensions

- Shrinkage covariance (Ledoit-Wolf) and shrunk or equilibrium (Black-Litterman) expected returns.
- Position caps (for example 30% per stock) and sector limits.
- Risk-parity and hierarchical risk parity as further benchmarks.
- A larger universe, such as Nifty 50 constituents, with point-in-time membership.

## Related work

[NSE Equity Research Toolkit](https://github.com/Harshal88s/nse-equity-research-toolkit): five years of financial statements in SQLite, ROE/ROCE/cash-conversion and valuation ratios computed in SQL, an eight-test forensic red-flag screen and a peer report on Indian IT services.

## Data note

Price data is downloaded from Yahoo Finance through `yfinance` and is included only so the analysis can be reproduced. It is not investment advice.
