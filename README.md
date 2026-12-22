# Quantitative Monte Carlo Stock Simulator (Vercel Cloud Edition)

A fast, statistically grounded Monte Carlo stock simulator ready to deploy directly to **Vercel** with live market data from Yahoo Finance — zero database, zero API keys, zero `npm install` bloat.

## Cloud Architecture

- **`public/index.html`** — Complete interactive frontend (HTML5 Canvas charts, tooltips, dark/light theme, CSV export, SIP/target calculator, and walk-forward backtester).
- **`api/stock.js`** — Vercel Serverless Function (`GET /api/stock?ticker=AAPL&range=5y`) that fetches split- and dividend-adjusted historical close prices from Yahoo Finance with 15-minute edge caching (`s-maxage=900`).
- **`vercel.json`** — Explicitly configures static output (`public/`), disables framework auto-detection (`"framework": null`), and sets security & API cache headers.
- **`.vercelignore`** — Excludes the optional local Python version (`python_app/`) from CLI uploads.

## Deploy to Vercel in 2 Minutes

### Option A: GitHub → Vercel (Recommended)
1. Push this folder to a GitHub repository.
2. Go to [vercel.com/new](https://vercel.com/new) and import that repository.
3. Keep the default settings (no build command needed) and click **Deploy**.
4. You'll get a live URL (e.g., `https://your-project.vercel.app`) where any ticker (`AAPL`, `NVDA`, `SPY`, `RELIANCE.NS`, `^NSEI`, `BTC-USD`, etc.) loads real live history automatically.

### Option B: Vercel CLI
```bash
npx vercel --prod
```

## Stochastic Models Included
1. **GARCH(1,1) + Student-t Volatility** *(default)* — dynamic volatility clustering + fat tails.
2. **Student-t Fat-Tailed GBM** — variance-scaled heavy tails (adjustable ν).
3. **Merton Jump-Diffusion** — sudden gap jumps with exact drift compensation and total-variance matching.
4. **Stationary Block Bootstrap** — empirical block resampling of real historical returns (auto-enabled on live data or CSV upload).
5. **Geometric Brownian Motion (Baseline)** — classic benchmark for comparison.

Plus: **Empirical-Bayes drift shrinkage**, **EWMA recent-regime volatility**, **antithetic variates**, **SIP / portfolio tracking**, **VaR / CVaR / Max Drawdown**, **convergence plots**, and **out-of-sample holdout backtesting**.

*(Optional Python/Streamlit research version is preserved in `python_app/` so it doesn't trigger Vercel Python auto-detection.)*

> *Disclaimer: Educational and analytical tool only — not financial advice.*
