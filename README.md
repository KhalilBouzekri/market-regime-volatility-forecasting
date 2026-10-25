# Market Regime Detection & Volatility Forecasting

A quantitative time-series project on SPY (S&P 500 ETF) daily returns,
2005–2026: from exploratory analysis to asymmetric volatility models,
market regime detection and Value-at-Risk backtesting.

Every model is evaluated **out of sample** on the same chronological test
period (April 2022 – August 2026, 1,090 trading days), with parameters
estimated on the training period only and strict one-step-ahead forecasts.

## Key results

- **Asymmetric volatility models win.** EGARCH and GJR-GARCH beat every symmetric
  model out of sample. QLIKE falls from 0.892 (GARCH) to **0.840** (EGARCH, -5.8%)
  and MSE from 14.16 to **13.14** (GJR-GARCH, -7.2%). The improvement is
  statistically significant (Diebold–Mariano test, p < 0.001).
- **Strong leverage effect.** Negative shocks raise future volatility much more than
  positive shocks of the same size: GJR-GARCH gamma ≈ 0.26 with alpha ≈ 0, and
  EGARCH gamma ≈ -0.19.
- **Market regimes.** A Markov-switching model identifies a calm regime
  (about 11% annualized volatility) and a turbulent regime (about 33%). The turbulent
  episodes match 2008, 2011, 2018, 2020, 2022 and 2025 without any external data.
  With real-time filtering, the COVID-19 crash was detected one trading day late.
- **Regimes help for tail risk, not for variance forecasts.** Markov switching
  forecasts variance worse than asymmetric GARCH, but gives the best 99% VaR coverage:
  12 violations against 11 expected (Kupiec p = 0.74). All Gaussian GARCH VaRs
  are rejected.
- **In-sample fit is not forecast quality.** Student-t models have the best AIC/BIC,
  but Normal models forecast variance just as well. Fat tails pay off for VaR,
  not for point forecasts.

![Out-of-sample volatility forecasts](results/week5_oos_volatility_forecasts.png)

## Project structure

```
├── data/
│   └── spy_log_returns_pct.csv       # frozen return series used by notebooks 06–07
├── notebooks/
│   ├── 01_financial_time_series_eda.ipynb
│   ├── 02_stationarity_autocorrelation.ipynb
│   ├── 03_arima_mean_forecasting.ipynb
│   ├── 04_garch_volatility_forecasting.ipynb
│   ├── 05_asymmetric_volatility_models.ipynb
│   ├── 06_market_regime_detection.ipynb
│   └── 07_regime_aware_forecasting_and_var.ipynb
├── results/                          # figures and result tables
├── requirements.txt
└── README.md
```

## Methodology

**Data.** SPY adjusted closing prices from Yahoo Finance (2005-01-03 to 2026-08-31),
converted to daily log returns in percentage points (5,448 observations).
The split is chronological: the first 80% for training (2005–2022) and the last 20%
for testing (2022–2026). The data is never shuffled.

**No look-ahead bias.**
- parameters are estimated on the training sample only
- each forecast for day *t* uses information up to *t−1* only
- regime forecasts use **filtered** probabilities, never smoothed ones
- forecast combinations use fixed equal weights, not weights tuned on the test set

**Evaluation.**
- variance forecasts: MSE and QLIKE against the squared-return proxy, plus
  Diebold–Mariano tests with Newey–West standard errors
- VaR: Kupiec (unconditional coverage) and Christoffersen (independence) tests

## Notebooks

### 1. Exploratory data analysis
Returns, distribution, Q-Q plot, rolling volatility, drawdowns and extreme moves.
Returns have fat tails (excess kurtosis ≈ 14.7), negative skewness (-0.30)
and strong volatility clustering. Annualized volatility is about 18.9%.

### 2. Stationarity and autocorrelation
ADF and KPSS tests show that prices are non-stationary and returns are stationary.
Ljung–Box tests on absolute and squared returns, and the ARCH LM test
(LM = 1491, p ≈ 0), give overwhelming evidence of conditional heteroskedasticity.

### 3. Conditional mean forecasting (ARMA)
An ARMA grid search with AIC/BIC selection, then walk-forward evaluation.
The best model barely beats a zero forecast (RMSE 1.072 vs 1.076), and directional
accuracy is about 51%. **Mean returns are essentially unpredictable**, which
motivates modelling the variance instead.

### 4. GARCH volatility forecasting
GARCH(1,1) with Normal and Student-t innovations (persistence ≈ 0.98, ν ≈ 5.3),
residual diagnostics and out-of-sample comparison with EWMA and historical variance.

| Model | MSE | QLIKE |
|---|---|---|
| GARCH(1,1) Normal | 14.16 | 0.892 |
| GARCH(1,1) Student-t | 14.37 | 0.898 |
| EWMA (λ = 0.94) | 14.37 | 0.925 |
| Historical variance | 15.20 | 1.173 |

### 5. Asymmetric volatility: GJR-GARCH and EGARCH
Estimation, news impact curves and an out-of-sample comparison of six GARCH-family
models, with Diebold–Mariano tests.

| Model | MSE | QLIKE |
|---|---|---|
| **EGARCH Normal** | 13.28 | **0.840** |
| GJR-GARCH Normal | 13.16 | 0.845 |
| EGARCH Student-t | 13.20 | 0.848 |
| **GJR-GARCH Student-t** | **13.14** | 0.852 |
| GARCH(1,1) Normal | 14.16 | 0.892 |
| GARCH(1,1) Student-t | 14.37 | 0.898 |

![News impact curves](results/news_impact_curves.png)

In April 2025, symmetric GARCH raised its volatility forecast from 2.6% to 4.5% after the
+10% tariff-pause rally. The asymmetric models lowered theirs, and had reacted
earlier and more strongly to the -5% and -6% sell-off days before it.

### 6. Market regime detection
A rolling-volatility rule benchmark, then 2- and 3-regime Markov-switching models
(Hamilton filter), episode dating, and filtered versus smoothed probabilities.

| | Calm | Turbulent |
|---|---|---|
| Annualized volatility | 10.7% | 32.7% |
| Annualized mean return | +24.9% | -32.4% |
| Expected duration | 64 days | 21 days |
| Share of days | 76% | 24% |

BIC strongly prefers three regimes. The third regime isolates crisis days
(6.5% of the sample, about 51% volatility), and the market never jumps directly
between the calm and crisis regimes.

![Regimes](results/regimes_2_state_price_and_probability.png)

### 7. Regime-aware forecasting and Value-at-Risk
Real-time Markov-switching variance forecasts (Gaussian mixture), an equal-weight
combination with GJR-GARCH, performance by regime, and 1-day 99% VaR backtests.

| VaR model | Violations (expected 10.9) | Kupiec p | Christoffersen p |
|---|---|---|---|
| Markov switching (2 regimes) | 12 | **0.74** | 0.12 |
| GJR-GARCH Student-t | 17 | 0.09 | 0.46 |
| GJR-GARCH Normal | 19 | 0.03 | 0.41 |
| GARCH(1,1) Normal | 19 | 0.03 | 0.34 |
| EWMA Normal | 20 | 0.01 | 0.38 |
| Historical simulation | 7 | 0.20 | **0.03** |

![VaR backtest](results/week7_var_backtest.png)

## Limitations and extensions

- Parameters are estimated once; rolling re-estimation could adapt to structural change.
- Squared daily returns are a noisy volatility proxy; intraday realized volatility
  would sharpen the comparisons.
- A Markov-switching GARCH would combine continuous and regime dynamics in a single model.
- Expected Shortfall and multi-day horizons would complete the risk analysis.

## How to run

```bash
python -m venv .venv
.venv\Scripts\activate        # Windows  (source .venv/bin/activate on macOS/Linux)
pip install -r requirements.txt
jupyter lab
```

Run the notebooks in order. Notebook 05 saves the return series to `data/`,
and notebooks 06 and 07 read it, so all results use identical data.

**Tools:** Python, pandas, NumPy, SciPy, statsmodels, arch, matplotlib, yfinance.
