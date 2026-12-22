"""Interactive Quantitative Monte Carlo Stock Simulator (Streamlit + Plotly)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots
from scipy import stats

from src.backtest import compare_models, run_holdout_backtest
from src.calibration import TRADING_DAYS, calibrate_all
from src.data import currency_symbol, fetch_market_data, generate_future_business_dates
from src.simulator import (
    MODEL_LABELS,
    MODEL_SHORT_LABELS,
    SimulationParams,
    run_simulation,
)

st.set_page_config(
    page_title="Monte Carlo Stock Simulator",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Clean minimal styling
st.markdown(
    """
    <style>
    .block-container { padding-top: 1.5rem; padding-bottom: 2rem; }
    div[data-testid="stMetric"] {
        background: rgba(128, 128, 128, 0.08);
        border: 1px solid rgba(128, 128, 128, 0.18);
        border-radius: 10px;
        padding: 12px 14px;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_data(ttl=900, show_spinner=False)
def cached_fetch(ticker: str, period: str):
    return fetch_market_data(ticker, period=period)


@st.cache_data(show_spinner=False)
def cached_compare(
    start_price: float,
    prices_tuple: tuple[float, ...],
    horizon_days: int,
    n_paths: int,
    drift_mode: str,
    vol_mode: str,
    custom_mu: float | None,
    custom_sigma: float | None,
    risk_free_rate: float,
    prior_mu: float,
    prior_tau: float,
    seed: int,
    antithetic: bool,
    initial_investment: float,
    periodic_contribution: float,
    contribution_every_days: int,
    block_size: int,
    center_bootstrap: bool,
):
    arr = np.asarray(prices_tuple, dtype=float)
    cal = calibrate_all(arr, risk_free_rate=risk_free_rate, prior_mu=prior_mu, prior_tau=prior_tau)
    base_params = SimulationParams.from_calibration(
        start_price=start_price,
        cal=cal,
        model="garch",
        drift_mode=drift_mode,
        vol_mode=vol_mode,
        custom_mu=custom_mu,
        custom_sigma=custom_sigma,
        horizon_days=horizon_days,
        n_paths=n_paths,
        seed=seed,
        antithetic=antithetic,
        risk_free_rate=risk_free_rate,
        initial_investment=initial_investment,
        periodic_contribution=periodic_contribution,
        contribution_every_days=contribution_every_days,
        block_size=block_size,
        center_bootstrap_to_mu=center_bootstrap,
    )
    return compare_models(
        base_params=base_params,
        cal=cal,
        drift_mode=drift_mode,
        vol_mode=vol_mode,
        custom_mu=custom_mu,
        custom_sigma=custom_sigma,
        n_paths=min(n_paths, 5000),
        seed=seed,
        block_size=block_size,
        center_bootstrap_to_mu=center_bootstrap,
    )


def _fmt_money(val: float, sym: str) -> str:
    return f"{sym}{val:,.2f}"


def _build_fan_chart(
    hist_dates: pd.DatetimeIndex | None,
    hist_prices: np.ndarray | None,
    future_dates: pd.DatetimeIndex,
    bands: dict[str, np.ndarray],
    sample_paths: np.ndarray,
    sym: str,
    title: str,
    target_price: float | None = None,
    show_history_days: int = 126,
    realized_dates: pd.DatetimeIndex | None = None,
    realized_prices: np.ndarray | None = None,
) -> go.Figure:
    fig = go.Figure()

    if hist_dates is not None and hist_prices is not None and hist_prices.size > 0:
        n_show = min(show_history_days, hist_prices.size)
        fig.add_trace(
            go.Scatter(
                x=hist_dates[-n_show:],
                y=hist_prices[-n_show:],
                mode="lines",
                name="Historical Price",
                line=dict(color="#64748b", width=2),
            )
        )

    # Shaded confidence bands
    fig.add_trace(
        go.Scatter(
            x=future_dates,
            y=bands["p95"],
            mode="lines",
            line=dict(width=0),
            showlegend=False,
            hoverinfo="skip",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=future_dates,
            y=bands["p5"],
            mode="lines",
            line=dict(width=0),
            fill="tonexty",
            fillcolor="rgba(59, 130, 246, 0.14)",
            name="P5–P95 (90% Range)",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=future_dates,
            y=bands["p75"],
            mode="lines",
            line=dict(width=0),
            showlegend=False,
            hoverinfo="skip",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=future_dates,
            y=bands["p25"],
            mode="lines",
            line=dict(width=0),
            fill="tonexty",
            fillcolor="rgba(59, 130, 246, 0.26)",
            name="P25–P75 (50% Range)",
        )
    )

    # Sample individual trajectories
    for i in range(sample_paths.shape[0]):
        fig.add_trace(
            go.Scatter(
                x=future_dates,
                y=sample_paths[i],
                mode="lines",
                line=dict(width=0.8, color="rgba(148, 163, 184, 0.28)"),
                hoverinfo="skip",
                showlegend=(i == 0),
                name="Sample Paths" if i == 0 else None,
            )
        )

    # Median & outer percentile outlines
    fig.add_trace(
        go.Scatter(
            x=future_dates,
            y=bands["p50"],
            mode="lines",
            name="Median (P50)",
            line=dict(color="#2563eb", width=2.8),
        )
    )

    if target_price is not None and target_price > 0:
        fig.add_hline(
            y=target_price,
            line_dash="dash",
            line_color="#10b981",
            line_width=1.8,
            annotation_text=f"Target: {sym}{target_price:,.2f}",
            annotation_position="top left",
        )

    if realized_dates is not None and realized_prices is not None:
        fig.add_trace(
            go.Scatter(
                x=realized_dates,
                y=realized_prices,
                mode="lines",
                name="Actual Realized",
                line=dict(color="#ef4444", width=2.6),
            )
        )

    fig.update_layout(
        title=title,
        xaxis_title="Date" if isinstance(future_dates, pd.DatetimeIndex) else "Trading Day",
        yaxis_title=f"Value ({sym.strip()})",
        hovermode="x unified",
        template="plotly_dark",
        height=470,
        margin=dict(l=20, r=20, t=48, b=20),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
    )
    return fig


def _build_terminal_histogram(
    finals: np.ndarray,
    ref_value: float,
    median_val: float,
    var_95_val: float,
    cvar_95_val: float,
    sym: str,
    title: str,
    target_price: float | None = None,
) -> go.Figure:
    fig = go.Figure()
    fig.add_trace(
        go.Histogram(
            x=finals,
            nbinsx=70,
            histnorm="probability density",
            name="Simulated Distribution",
            marker=dict(color="rgba(59, 130, 246, 0.58)", line=dict(color="rgba(255,255,255,0.12)", width=0.5)),
        )
    )

    # Smooth KDE curve if data has variance
    if np.std(finals) > 1e-8 and finals.size >= 20:
        x_lo, x_hi = np.percentile(finals, [0.5, 99.5])
        if x_hi > x_lo:
            grid = np.linspace(x_lo, x_hi, 250)
            try:
                kde = stats.gaussian_kde(finals)
                fig.add_trace(
                    go.Scatter(
                        x=grid,
                        y=kde(grid),
                        mode="lines",
                        name="Density (KDE)",
                        line=dict(color="#93c5fd", width=2.2),
                    )
                )
            except Exception:
                pass

    fig.add_vline(
        x=ref_value,
        line_dash="dot",
        line_color="#e2e8f0",
        annotation_text=f"Start/Cost {sym}{ref_value:,.0f}",
        annotation_position="top",
    )
    fig.add_vline(
        x=median_val,
        line_dash="solid",
        line_color="#3b82f6",
        annotation_text=f"Median {sym}{median_val:,.0f}",
        annotation_position="top right",
    )
    fig.add_vline(
        x=var_95_val,
        line_dash="dash",
        line_color="#f59e0b",
        annotation_text=f"P5 {sym}{var_95_val:,.0f}",
        annotation_position="bottom left",
    )
    fig.add_vline(
        x=cvar_95_val,
        line_dash="dash",
        line_color="#ef4444",
        annotation_text=f"CVaR95 {sym}{cvar_95_val:,.0f}",
        annotation_position="top left",
    )
    if target_price is not None and target_price > 0:
        fig.add_vline(
            x=target_price,
            line_dash="dash",
            line_color="#10b981",
            annotation_text=f"Target {sym}{target_price:,.0f}",
            annotation_position="bottom right",
        )

    fig.update_layout(
        title=title,
        xaxis_title=f"Ending Value ({sym.strip()})",
        yaxis_title="Density",
        template="plotly_dark",
        height=390,
        margin=dict(l=20, r=20, t=48, b=20),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
    )
    return fig


def _build_return_fit_chart(log_returns: np.ndarray, df_t: float, loc_t: float, scale_t: float) -> go.Figure:
    """Compare empirical daily log returns against Normal vs Student-t fit."""
    r_pct = log_returns * 100.0
    mu = float(np.mean(r_pct))
    sd = float(np.std(r_pct, ddof=1))
    x_lo, x_hi = np.percentile(r_pct, [0.2, 99.8])
    grid = np.linspace(x_lo, x_hi, 300)

    fig = go.Figure()
    fig.add_trace(
        go.Histogram(
            x=r_pct,
            nbinsx=70,
            histnorm="probability density",
            name="Empirical Daily Log Returns",
            marker=dict(color="rgba(148, 163, 184, 0.45)"),
        )
    )
    if sd > 0:
        fig.add_trace(
            go.Scatter(
                x=grid,
                y=stats.norm.pdf(grid, loc=mu, scale=sd),
                mode="lines",
                name="Normal (GBM assumption)",
                line=dict(color="#f59e0b", width=2.2, dash="dash"),
            )
        )
        fig.add_trace(
            go.Scatter(
                x=grid,
                y=stats.t.pdf(grid, df=df_t, loc=loc_t * 100.0, scale=scale_t * 100.0),
                mode="lines",
                name=f"Student-t Fit (df={df_t:.1f})",
                line=dict(color="#38bdf8", width=2.4),
            )
        )
    fig.update_layout(
        title="Empirical Daily Return Distribution: Normal vs. Fat-Tailed Student-t",
        xaxis_title="Daily Log Return (%)",
        yaxis_title="Density",
        template="plotly_dark",
        height=380,
        margin=dict(l=20, r=20, t=48, b=20),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
    )
    return fig


def main() -> None:
    st.title("Monte Carlo Stock Simulator")
    st.caption(
        "Quantitative forecasting with GARCH(1,1) volatility clustering, Student-t fat tails, "
        "Empirical-Bayes drift shrinkage, stationary block bootstrap, jump-diffusion, and walk-forward backtesting."
    )

    # ── Sidebar Controls ────────────────────────────────────────────────────────
    with st.sidebar:
        st.header("1. Data Source")
        data_source = st.radio(
            "Input mode",
            options=["Live Ticker (yfinance)", "Manual Parameters"],
            index=0,
        )

        market_data = None
        cal = None
        sym = "$"

        if data_source == "Live Ticker (yfinance)":
            ticker = st.text_input("Ticker symbol", value="AAPL", help="Examples: AAPL, MSFT, SPY, NVDA, RELIANCE.NS")
            period = st.selectbox("Historical lookback", options=["1y", "2y", "3y", "5y", "10y"], index=3)
            try:
                with st.spinner(f"Fetching {ticker.upper()}..."):
                    market_data = cached_fetch(ticker, period)
                sym = currency_symbol(market_data.currency)
                start_price = float(market_data.prices.iloc[-1])
            except Exception as exc:
                st.error(str(exc))
                st.stop()
        else:
            start_price = float(st.number_input("Starting price", min_value=0.01, value=100.0, step=1.0))
            manual_mu_pct = st.slider("Expected annual return μ (%)", -30.0, 50.0, 8.0, 0.5)
            manual_sigma_pct = st.slider("Annual volatility σ (%)", 1.0, 120.0, 22.0, 0.5)
            manual_df = st.slider("Student-t tail df (lower = fatter tails)", 3.0, 60.0, 6.0, 0.5)

        st.header("2. Model & Accuracy")
        model_options = list(MODEL_LABELS.keys())
        if data_source == "Manual Parameters":
            model_options = ["gbm", "student_t", "merton"]

        selected_model = st.selectbox(
            "Stochastic model",
            options=model_options,
            index=0,
            format_func=lambda k: MODEL_LABELS[k],
            help=(
                "GARCH-t captures volatility clustering & fat tails. "
                "Block Bootstrap resamples real historical chunks with zero normality assumptions. "
                "GBM is the classic constant-volatility textbook baseline."
            ),
        )

        risk_free_pct = st.number_input("Risk-free rate (%)", min_value=0.0, max_value=20.0, value=4.0, step=0.25)
        risk_free = risk_free_pct / 100.0

        drift_mode = "custom"
        vol_mode = "custom"
        prior_mu = 0.08
        prior_tau = 0.08
        custom_mu = None
        custom_sigma = None
        block_size = 10
        center_bootstrap = True

        if market_data is not None:
            drift_mode = st.selectbox(
                "Drift estimation (μ)",
                options=["shrunk", "mle", "risk_free", "custom"],
                index=0,
                format_func=lambda k: {
                    "shrunk": "Empirical-Bayes Shrinkage (Recommended)",
                    "mle": "Raw Historical Mean (Noisy)",
                    "risk_free": "Risk-Free Baseline (Neutral)",
                    "custom": "Custom Manual μ",
                }[k],
                help="Raw historical stock drift has huge estimation error. Shrinkage pulls extreme estimates toward a realistic long-run prior.",
            )
            if drift_mode == "shrunk":
                c1, c2 = st.columns(2)
                prior_mu = c1.number_input("Prior μ (%)", -10.0, 25.0, 8.0, 0.5) / 100.0
                prior_tau = c2.number_input("Prior τ (%)", 2.0, 25.0, 8.0, 0.5) / 100.0
            elif drift_mode == "custom":
                custom_mu = st.slider("Custom annual μ (%)", -30.0, 50.0, 8.0, 0.5) / 100.0

            vol_mode = st.selectbox(
                "Volatility estimation (σ)",
                options=["ewma", "historical", "custom"],
                index=0,
                format_func=lambda k: {
                    "ewma": "EWMA Recent Regime (λ=0.94)",
                    "historical": "Full-Sample Equal Weight",
                    "custom": "Custom Manual σ",
                }[k],
            )
            if vol_mode == "custom":
                custom_sigma = st.slider("Custom annual σ (%)", 1.0, 120.0, 22.0, 0.5) / 100.0

            if selected_model == "block_bootstrap":
                block_size = int(st.slider("Avg bootstrap block length (days)", 3, 40, 10, 1))
                center_bootstrap = st.checkbox("Re-center bootstrap mean to selected μ", value=True)

            cal = calibrate_all(
                market_data.prices.to_numpy(dtype=float),
                risk_free_rate=risk_free,
                prior_mu=prior_mu,
                prior_tau=prior_tau,
            )

        st.header("3. Horizon & Precision")
        horizon_days = int(
            st.select_slider(
                "Forecast horizon (trading days)",
                options=[21, 63, 126, 189, 252, 504, 756, 1260],
                value=252,
                format_func=lambda d: f"{d}d ({d / TRADING_DAYS:.2g}y)",
            )
        )
        n_paths = int(st.select_slider("Monte Carlo paths", options=[1000, 2500, 5000, 10000, 20000], value=5000))
        antithetic = st.checkbox("Antithetic variates (variance reduction)", value=True)
        use_seed = st.checkbox("Fix random seed (reproducible)", value=True)
        seed = int(st.number_input("Seed", value=42, step=1)) if use_seed else None

        with st.expander("4. Portfolio, SIP & Target Price", expanded=False):
            initial_investment = float(
                st.number_input(
                    f"Initial investment ({sym.strip()})",
                    min_value=1.0,
                    value=round(start_price, 2),
                    step=100.0,
                    help="Defaults to 1 share price. Change this (e.g. 10000) to simulate a full position.",
                )
            )
            periodic_contribution = float(
                st.number_input(
                    f"Recurring SIP contribution ({sym.strip()})",
                    min_value=0.0,
                    value=0.0,
                    step=50.0,
                )
            )
            contribution_every = int(
                st.selectbox(
                    "Contribution cadence",
                    options=[5, 21, 63],
                    index=1,
                    format_func=lambda d: {5: "Weekly (5d)", 21: "Monthly (21d)", 63: "Quarterly (63d)"}[d],
                )
            )
            use_target = st.checkbox("Set target share price", value=True)
            target_price = (
                float(
                    st.number_input(
                        f"Target share price ({sym.strip()})",
                        min_value=0.01,
                        value=round(start_price * 1.15, 2),
                        step=1.0,
                    )
                )
                if use_target
                else None
            )

        with st.expander("Display options", expanded=False):
            n_sample_paths = int(st.slider("Overlay sample paths", 0, 100, 35, 5))
            show_history_days = int(st.slider("Historical context window (days)", 21, 504, 126, 21))

    # ── Build SimulationParams & Run ────────────────────────────────────────────
    if cal is not None:
        params = SimulationParams.from_calibration(
            start_price=start_price,
            cal=cal,
            model=selected_model,
            drift_mode=drift_mode,
            vol_mode=vol_mode,
            custom_mu=custom_mu,
            custom_sigma=custom_sigma,
            horizon_days=horizon_days,
            n_paths=n_paths,
            seed=seed,
            antithetic=antithetic,
            risk_free_rate=risk_free,
            target_price=target_price,
            initial_investment=initial_investment,
            periodic_contribution=periodic_contribution,
            contribution_every_days=contribution_every,
            block_size=block_size,
            center_bootstrap_to_mu=center_bootstrap,
        )
    else:
        params = SimulationParams(
            start_price=start_price,
            horizon_days=horizon_days,
            n_paths=n_paths,
            model=selected_model,
            mu=manual_mu_pct / 100.0,
            sigma=manual_sigma_pct / 100.0,
            seed=seed,
            antithetic=antithetic,
            risk_free_rate=risk_free,
            target_price=target_price,
            initial_shares=initial_investment / start_price,
            periodic_contribution=periodic_contribution,
            contribution_every_days=contribution_every,
            df_t=manual_df,
            diff_sigma=manual_sigma_pct / 100.0 * 0.9,
            jump_lambda=1.5,
            jump_mu=-0.03,
            jump_sigma=0.04,
        )

    result = run_simulation(params)
    m = result.metrics
    is_portfolio_mode = (periodic_contribution > 0) or (abs(initial_investment - start_price) > 1e-6)

    # ── Top Asset Summary Banner ────────────────────────────────────────────────
    if market_data is not None and cal is not None:
        d = cal.diagnostics
        st.subheader(f"{market_data.name} ({market_data.ticker}) — {_fmt_money(start_price, sym)}")
        info_parts = [
            f"Model: **{MODEL_SHORT_LABELS[selected_model]}**",
            f"Calibrated μ: **{params.mu * 100:.2f}%** (raw MLE: {cal.drift.mu_mle * 100:.1f}% ± {cal.drift.drift_std_error * 100:.1f}%)",
            f"σ: **{params.sigma * 100:.2f}%** (hist: {d.annualized_vol * 100:.1f}%, EWMA: {d.ewma_vol * 100:.1f}%)",
            f"GARCH forecast σ: **{cal.garch.forecast_vol_ann * 100:.1f}%**",
            f"Obs: **{d.n_obs:,}** days ({d.n_years:.1f}y)",
        ]
        st.markdown(" · ".join(info_parts))

        warnings = []
        if not d.is_normal_5pct:
            warnings.append(
                f"non-normal fat tails (excess kurtosis **{d.excess_kurtosis:.2f}**, Jarque-Bera p={d.jarque_bera_pvalue:.1e})"
            )
        if d.has_vol_clustering:
            warnings.append(
                f"volatility clustering (lag-1 sq-return autocorr **{d.lag1_sq_return_autocorr:.2f}**)"
            )
        if warnings:
            st.info(
                "Empirical check detected "
                + " and ".join(warnings)
                + ". Standard GBM ignores this — **GARCH-t**, **Student-t**, or **Block Bootstrap** will capture tail risk more accurately."
            )
    else:
        st.subheader(f"Manual Simulation — {_fmt_money(start_price, sym)}")
        st.markdown(
            f"Model: **{MODEL_SHORT_LABELS[selected_model]}** · μ: **{params.mu * 100:.2f}%** · σ: **{params.sigma * 100:.2f}%** · Horizon: **{horizon_days} days**"
        )

    # ── KPI Row ─────────────────────────────────────────────────────────────────
    k1, k2, k3, k4, k5, k6 = st.columns(6)
    k1.metric(
        "Expected Ending" if is_portfolio_mode else "Expected Price",
        _fmt_money(m.expected_value, sym),
        delta=f"{m.expected_return_pct * 100:+.1f}% vs invested",
    )
    k2.metric(
        "Median Ending (P50)",
        _fmt_money(m.median_value, sym),
        delta=f"{m.cagr_median_pct * 100:+.1f}% ann. CAGR",
    )
    k3.metric(
        "Probability of Profit",
        f"{m.prob_profit * 100:.1f}%",
        delta=(f"Hit target: {m.prob_touch_target * 100:.1f}%" if m.prob_touch_target is not None else None),
    )
    k4.metric(
        "VaR 95% (Loss)",
        f"{m.var_95_pct * 100:.1f}%",
        delta=f"-{_fmt_money(max(m.var_95_dollar, 0.0), sym)}",
        delta_color="inverse",
    )
    k5.metric(
        "CVaR 95% (Tail Avg)",
        f"{m.cvar_95_pct * 100:.1f}%",
        delta=f"-{_fmt_money(max(m.cvar_95_dollar, 0.0), sym)}",
        delta_color="inverse",
    )
    k6.metric(
        "Median Max Drawdown",
        f"{m.median_max_drawdown_pct * 100:.1f}%",
        delta=f"Worst 5%: {m.worst_5pct_drawdown_pct * 100:.1f}%",
        delta_color="inverse",
    )

    # ── Main Tabs ───────────────────────────────────────────────────────────────
    tab_proj, tab_risk, tab_compare, tab_diag = st.tabs(
        [
            "Projection & Paths",
            "Risk & Convergence",
            "Model Comparison",
            "Diagnostics & Backtest",
        ]
    )

    # Tab 1: Projection & Paths
    with tab_proj:
        if market_data is not None:
            future_dates = generate_future_business_dates(market_data.prices.index[-1], horizon_days)
            hist_dates = pd.DatetimeIndex(market_data.prices.index)
            hist_prices = market_data.prices.to_numpy(dtype=float)
        else:
            future_dates = pd.RangeIndex(0, horizon_days + 1)
            hist_dates = None
            hist_prices = None

        sample_idx = np.linspace(0, n_paths - 1, min(n_sample_paths, n_paths), dtype=int) if n_sample_paths > 0 else np.array([], dtype=int)
        active_bands = result.portfolio_bands if is_portfolio_mode else result.percentile_bands
        active_samples = result.portfolio_paths[sample_idx] if (is_portfolio_mode and sample_idx.size) else (result.price_paths[sample_idx] if sample_idx.size else np.empty((0, horizon_days + 1)))

        fan_fig = _build_fan_chart(
            hist_dates=None if is_portfolio_mode else hist_dates,
            hist_prices=None if is_portfolio_mode else hist_prices,
            future_dates=future_dates,
            bands=active_bands,
            sample_paths=active_samples,
            sym=sym,
            title="Simulated Portfolio Value Trajectory" if is_portfolio_mode else "Simulated Stock Price Trajectory",
            target_price=None if is_portfolio_mode else target_price,
            show_history_days=show_history_days,
        )
        st.plotly_chart(fan_fig, width="stretch")

        finals = result.portfolio_paths[:, -1] if is_portfolio_mode else result.price_paths[:, -1]
        var_line_val = float(np.percentile(finals, 5))
        tail_vals = finals[finals <= var_line_val]
        cvar_line_val = float(np.mean(tail_vals)) if tail_vals.size > 0 else var_line_val
        hist_fig = _build_terminal_histogram(
            finals=finals,
            ref_value=m.total_invested,
            median_val=m.median_value,
            var_95_val=var_line_val,
            cvar_95_val=cvar_line_val,
            sym=sym,
            title=f"Terminal Distribution ({horizon_days} Trading Days, {n_paths:,} Paths)",
            target_price=None if is_portfolio_mode else target_price,
        )
        st.plotly_chart(hist_fig, width="stretch")

        c_left, c_right = st.columns([1.3, 1.0])
        with c_left:
            st.markdown("##### Terminal Percentile Breakdown")
            pct_rows = []
            for p_key in ["p1", "p5", "p10", "p25", "p50", "p75", "p90", "p95", "p99"]:
                val = m.percentiles_value[p_key]
                ret = (val / max(m.total_invested, 1e-9) - 1.0) * 100.0
                row = {
                    "Percentile": p_key.upper(),
                    "Ending Value": _fmt_money(val, sym),
                    "Return vs Invested": f"{ret:+.1f}%",
                }
                if is_portfolio_mode:
                    row["Share Price"] = _fmt_money(m.percentiles_price[p_key], sym)
                pct_rows.append(row)
            st.dataframe(pd.DataFrame(pct_rows), hide_index=True, width="stretch")

        with c_right:
            st.markdown("##### Export Simulation Data")
            summary_df = pd.DataFrame(
                [
                    ("Model", MODEL_LABELS[selected_model]),
                    ("Start Price", round(start_price, 4)),
                    ("Horizon (days)", horizon_days),
                    ("Paths", n_paths),
                    ("Antithetic Variates", antithetic),
                    ("Drift mu (%)", round(params.mu * 100, 4)),
                    ("Volatility sigma (%)", round(params.sigma * 100, 4)),
                    ("Total Invested", round(m.total_invested, 2)),
                    ("Expected Ending", round(m.expected_value, 2)),
                    ("Median Ending (P50)", round(m.median_value, 2)),
                    ("Probability of Profit (%)", round(m.prob_profit * 100, 2)),
                    ("VaR 95% (%)", round(m.var_95_pct * 100, 2)),
                    ("CVaR 95% (%)", round(m.cvar_95_pct * 100, 2)),
                    ("Median Max Drawdown (%)", round(m.median_max_drawdown_pct * 100, 2)),
                    ("MC Std Error (Price)", round(m.mc_std_error_price, 4)),
                ],
                columns=["Metric", "Value"],
            )
            st.download_button(
                "Download Summary CSV",
                data=summary_df.to_csv(index=False),
                file_name="mc_summary.csv",
                mime="text/csv",
                width="stretch",
            )
            bands_df = pd.DataFrame({"step": np.arange(horizon_days + 1), "date": future_dates})
            for k, v in active_bands.items():
                bands_df[k.upper()] = np.round(v, 4)
            st.download_button(
                "Download Percentile Bands CSV",
                data=bands_df.to_csv(index=False),
                file_name="mc_percentile_bands.csv",
                mime="text/csv",
                width="stretch",
            )
            if m.prob_target is not None:
                st.caption(
                    f"Target {_fmt_money(target_price, sym)}: "
                    f"**{m.prob_target * 100:.1f}%** chance ending ≥ target · "
                    f"**{m.prob_touch_target * 100:.1f}%** chance touching target at any point."
                )

    # Tab 2: Risk & Convergence
    with tab_risk:
        r1, r2, r3, r4 = st.columns(4)
        r1.metric("Chance of ≥10% Drawdown", f"{m.prob_dd_10 * 100:.1f}%")
        r2.metric("Chance of ≥20% Drawdown", f"{m.prob_dd_20 * 100:.1f}%")
        r3.metric("Chance of ≥30% Drawdown", f"{m.prob_dd_30 * 100:.1f}%")
        r4.metric("MC Std Error (Price)", f"±{sym}{m.mc_std_error_price:,.2f}")

        dd_fig = go.Figure()
        dd_fig.add_trace(
            go.Histogram(
                x=result.max_drawdowns * 100.0,
                nbinsx=60,
                name="Max Drawdown %",
                marker=dict(color="rgba(239, 68, 68, 0.65)"),
            )
        )
        dd_fig.add_vline(
            x=m.median_max_drawdown_pct * 100.0,
            line_color="#e2e8f0",
            line_dash="solid",
            annotation_text=f"Median {m.median_max_drawdown_pct * 100:.1f}%",
        )
        dd_fig.add_vline(
            x=m.worst_5pct_drawdown_pct * 100.0,
            line_color="#f59e0b",
            line_dash="dash",
            annotation_text=f"Worst 5% ({m.worst_5pct_drawdown_pct * 100:.1f}%)",
        )
        dd_fig.update_layout(
            title="Maximum Peak-to-Trough Drawdown Distribution Across All Paths",
            xaxis_title="Maximum Drawdown (%)",
            yaxis_title="Number of Paths",
            template="plotly_dark",
            height=360,
            margin=dict(l=20, r=20, t=48, b=20),
        )
        st.plotly_chart(dd_fig, width="stretch")

        conv_fig = make_subplots(
            rows=1,
            cols=2,
            subplot_titles=("Convergence of Expected Final Price", "Convergence of 5th Percentile (VaR Tail)"),
        )
        conv_fig.add_trace(
            go.Scatter(x=result.convergence_n, y=result.convergence_mean, mode="lines+markers", name="Running Mean", line=dict(color="#3b82f6")),
            row=1,
            col=1,
        )
        if selected_model in ("gbm", "merton"):
            conv_fig.add_hline(
                y=m.theoretical_mean_price,
                line_dash="dash",
                line_color="#10b981",
                annotation_text=f"Theoretical {sym}{m.theoretical_mean_price:,.2f}",
                row=1,
                col=1,
            )
        conv_fig.add_trace(
            go.Scatter(x=result.convergence_n, y=result.convergence_p5, mode="lines+markers", name="Running P5", line=dict(color="#f59e0b")),
            row=1,
            col=2,
        )
        conv_fig.update_layout(
            template="plotly_dark",
            height=360,
            margin=dict(l=20, r=20, t=48, b=20),
            showlegend=False,
        )
        conv_fig.update_xaxes(title_text="Number of Paths (N)")
        conv_fig.update_yaxes(title_text=f"Price ({sym.strip()})")
        st.plotly_chart(conv_fig, width="stretch")

        cvar_col1, cvar_col2 = st.columns(2)
        cvar_col1.info(
            f"**Tail Risk Summary:** VaR 99% = **{m.var_99_pct * 100:.1f}%** · "
            f"CVaR 99% = **{m.cvar_99_pct * 100:.1f}%** · "
            f"Terminal Skew = **{m.terminal_skewness:.2f}** · "
            f"Terminal Excess Kurtosis = **{m.terminal_excess_kurtosis:.2f}**"
        )
        cvar_col2.info(
            f"**Precision Check:** Theoretical GBM mean = **{_fmt_money(m.theoretical_mean_price, sym)}** · "
            f"Simulated mean price = **{_fmt_money(float(np.mean(result.price_paths[:, -1])), sym)}** · "
            f"Antithetic variates = **{'ON' if antithetic else 'OFF'}**"
        )

    # Tab 3: Model Comparison
    with tab_compare:
        if market_data is None or cal is None:
            st.warning("Switch to **Live Ticker (yfinance)** in the sidebar to compare all 5 calibrated models side by side.")
        else:
            st.markdown(
                "Compare how **all five stochastic models** behave under identical drift, horizon, and seed settings. "
                "Watch how **CVaR 95%** and **terminal kurtosis** increase once fat tails, jumps, and volatility clustering are turned on."
            )
            with st.spinner("Running all 5 models..."):
                comp_rows = cached_compare(
                    start_price=start_price,
                    prices_tuple=tuple(float(x) for x in market_data.prices.to_numpy(dtype=float)),
                    horizon_days=horizon_days,
                    n_paths=n_paths,
                    drift_mode=drift_mode,
                    vol_mode=vol_mode,
                    custom_mu=custom_mu,
                    custom_sigma=custom_sigma,
                    risk_free_rate=risk_free,
                    prior_mu=prior_mu,
                    prior_tau=prior_tau,
                    seed=seed or 42,
                    antithetic=antithetic,
                    initial_investment=initial_investment,
                    periodic_contribution=periodic_contribution,
                    contribution_every_days=contribution_every,
                    block_size=block_size,
                    center_bootstrap=center_bootstrap,
                )

            comp_df = pd.DataFrame(
                [
                    {
                        "Model": r.model_name,
                        "Median Price": round(r.median_price, 2),
                        "Expected Price": round(r.expected_price, 2),
                        "P5 Price": round(r.p5_price, 2),
                        "P95 Price": round(r.p95_price, 2),
                        "Prob Profit (%)": round(r.prob_profit_pct, 1),
                        "VaR 95% (%)": round(r.var_95_pct, 1),
                        "CVaR 95% (%)": round(r.cvar_95_pct, 1),
                        "Median Max DD (%)": round(r.median_max_dd_pct, 1),
                        "Terminal Kurtosis": round(r.terminal_kurtosis, 2),
                    }
                    for r in comp_rows
                ]
            )
            st.dataframe(comp_df, hide_index=True, width="stretch")

            bar_fig = make_subplots(
                rows=1,
                cols=2,
                subplot_titles=("Downside Tail Risk: VaR 95% vs CVaR 95% (%)", "90% Price Interval Spread (P5 to P95)"),
            )
            names = [r.model_name for r in comp_rows]
            bar_fig.add_trace(
                go.Bar(name="VaR 95% (%)", x=names, y=[r.var_95_pct for r in comp_rows], marker_color="#f59e0b"),
                row=1,
                col=1,
            )
            bar_fig.add_trace(
                go.Bar(name="CVaR 95% (%)", x=names, y=[r.cvar_95_pct for r in comp_rows], marker_color="#ef4444"),
                row=1,
                col=1,
            )
            bar_fig.add_trace(
                go.Bar(name="P5 Price", x=names, y=[r.p5_price for r in comp_rows], marker_color="#64748b"),
                row=1,
                col=2,
            )
            bar_fig.add_trace(
                go.Bar(name="P95 Price", x=names, y=[r.p95_price for r in comp_rows], marker_color="#3b82f6"),
                row=1,
                col=2,
            )
            bar_fig.update_layout(
                barmode="group",
                template="plotly_dark",
                height=390,
                margin=dict(l=20, r=20, t=48, b=20),
                legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
            )
            st.plotly_chart(bar_fig, width="stretch")

    # Tab 4: Diagnostics & Out-of-Sample Backtest
    with tab_diag:
        if market_data is None or cal is None:
            st.warning("Switch to **Live Ticker (yfinance)** in the sidebar to inspect empirical fit diagnostics and run walk-forward backtests.")
        else:
            d = cal.diagnostics
            g = cal.garch
            j = cal.merton
            st.markdown("##### Empirical Return & Calibration Diagnostics")
            diag_df = pd.DataFrame(
                [
                    ("Drift MLE vs. Shrunk", f"{cal.drift.mu_mle * 100:.2f}% → {cal.drift.mu_shrunk * 100:.2f}% (weight={cal.drift.shrinkage_weight:.2f})"),
                    ("Drift 95% Confidence Interval", f"[{cal.drift.ci_95_low * 100:.1f}%, {cal.drift.ci_95_high * 100:.1f}%] — shows why raw MLE is noisy"),
                    ("Annualized Vol (Full vs EWMA)", f"{d.annualized_vol * 100:.2f}% vs {d.ewma_vol * 100:.2f}%"),
                    ("Skewness / Excess Kurtosis", f"{d.skewness:.3f} / {d.excess_kurtosis:.3f} (Normal = 0 / 0)"),
                    ("Jarque-Bera Normality Test", f"stat={d.jarque_bera_stat:.1f}, p={d.jarque_bera_pvalue:.2e} ({'Normal' if d.is_normal_5pct else 'Non-Normal'})"),
                    ("Volatility Clustering (sq-ret lag-1 AC)", f"{d.lag1_sq_return_autocorr:.3f} ({'Significant' if d.has_vol_clustering else 'Weak'})"),
                    ("Student-t MLE Fit", f"df = {cal.student_t.df:.2f} (lower = fatter tails)"),
                    ("GARCH(1,1) Fit", f"α={g.alpha:.3f}, β={g.beta:.3f}, persist={g.persistence:.3f}, forecast σ={g.forecast_vol_ann * 100:.1f}%, innov df={g.innovations_df:.1f}"),
                    ("Merton Jump Calibration", f"{j.n_jumps_detected} jumps ({j.jump_lambda_ann:.2f}/yr), avg={j.jump_mu * 100:.2f}%, σ_J={j.jump_sigma * 100:.2f}%"),
                    ("Historical Max Drawdown", f"{d.hist_max_drawdown * 100:.1f}%"),
                    ("Historical Daily VaR / CVaR (95%)", f"{d.hist_var_95_daily * 100:.2f}% / {d.hist_cvar_95_daily * 100:.2f}%"),
                    ("Historical Sharpe Estimate", f"{d.sharpe_estimate:.2f}"),
                ],
                columns=["Diagnostic", "Value"],
            )
            st.dataframe(diag_df, hide_index=True, width="stretch")

            st.plotly_chart(
                _build_return_fit_chart(cal.log_returns, cal.student_t.df, cal.student_t.loc, cal.student_t.scale),
                width="stretch",
            )

            st.divider()
            st.markdown("##### Walk-Forward Out-of-Sample Backtest (No Look-Ahead Bias)")
            st.caption(
                "Hides the most recent trading window, calibrates every model strictly on earlier history, "
                "and scores predicted intervals against what actually happened — plus a multi-window rolling calibration test."
            )
            bc1, bc2, bc3 = st.columns([1, 1, 1])
            bt_horizon = int(bc1.selectbox("Holdout test window", options=[63, 126, 252], index=1, format_func=lambda x: f"{x} trading days"))
            bt_windows = int(bc2.slider("Rolling test origins", 3, 10, 6))
            bt_model_view = bc3.selectbox(
                "Plot model forecast",
                options=["garch", "student_t", "block_bootstrap", "merton", "gbm"],
                index=0,
                format_func=lambda k: MODEL_SHORT_LABELS[k],
            )

            if st.button("Run Out-of-Sample Backtest", type="primary"):
                try:
                    with st.spinner("Running walk-forward backtest across all 5 models..."):
                        report = run_holdout_backtest(
                            prices_series=market_data.prices,
                            horizon_days=bt_horizon,
                            drift_mode="shrunk" if drift_mode == "custom" else drift_mode,
                            vol_mode="ewma" if vol_mode == "custom" else vol_mode,
                            risk_free_rate=risk_free,
                            prior_mu=prior_mu,
                            n_paths=3000,
                            n_rolling_windows=bt_windows,
                            seed=seed or 42,
                        )
                    st.session_state["last_backtest"] = report
                except Exception as exc:
                    st.error(str(exc))

            if "last_backtest" in st.session_state:
                report = st.session_state["last_backtest"]
                if report.horizon_days == bt_horizon:
                    chosen = next((r for r in report.results if r.model_key == bt_model_view), report.results[0])
                    bt_fig = _build_fan_chart(
                        hist_dates=report.train_dates,
                        hist_prices=report.train_prices,
                        future_dates=report.test_dates,
                        bands=chosen.predicted_bands,
                        sample_paths=np.empty((0, bt_horizon + 1)),
                        sym=sym,
                        title=f"Holdout Backtest: {chosen.model_name} Forecast vs Actual Realized Price",
                        show_history_days=126,
                        realized_dates=report.test_dates,
                        realized_prices=report.test_prices,
                    )
                    st.plotly_chart(bt_fig, width="stretch")

                    st.markdown("###### Single Holdout Window Scorecard")
                    single_df = pd.DataFrame(
                        [
                            {
                                "Model": r.model_name,
                                "Pred Median End": round(r.predicted_median_end, 2),
                                "Actual End": round(r.realized_end_price, 2),
                                "CRPS % (lower better)": round(r.crps_pct, 2),
                                "PIT % (ideal ~50%)": round(r.pit_percentile, 1),
                                "Path in 50% CI (%)": round(r.path_coverage_50, 1),
                                "Path in 90% CI (%)": round(r.path_coverage_90, 1),
                            }
                            for r in report.results
                        ]
                    ).sort_values("CRPS % (lower better)")
                    st.dataframe(single_df, hide_index=True, width="stretch")

                    if report.rolling_summary is not None:
                        st.markdown("###### Multi-Window Rolling Calibration Summary")
                        st.dataframe(report.rolling_summary, hide_index=True, width="stretch")
                else:
                    st.info("Holdout window changed — click **Run Out-of-Sample Backtest** to refresh.")

    st.divider()
    st.caption(
        "Educational & analytical tool only — not financial advice. "
        "All stochastic models rely on historical behavior and cannot foresee regime shifts, black-swan events, or company-specific news."
    )


if __name__ == "__main__":
    main()
