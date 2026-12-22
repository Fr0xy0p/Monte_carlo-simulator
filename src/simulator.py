"""Vectorized Monte Carlo stock simulation engine with accuracy enhancements."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

import numpy as np
from scipy import stats

from .calibration import TRADING_DAYS, ModelCalibration

ModelName = Literal["gbm", "student_t", "block_bootstrap", "merton", "garch"]

MODEL_LABELS: dict[str, str] = {
    "garch": "GARCH(1,1) + Student-t Volatility",
    "student_t": "Student-t Fat-Tailed GBM",
    "block_bootstrap": "Stationary Block Bootstrap (Empirical)",
    "merton": "Merton Jump-Diffusion",
    "gbm": "Geometric Brownian Motion (Baseline)",
}

MODEL_SHORT_LABELS: dict[str, str] = {
    "garch": "GARCH-t",
    "student_t": "Student-t",
    "block_bootstrap": "Block Bootstrap",
    "merton": "Merton Jump",
    "gbm": "GBM",
}


@dataclass(frozen=True)
class SimulationParams:
    """Parameters controlling a Monte Carlo simulation run."""

    start_price: float
    horizon_days: int = 252
    n_paths: int = 5000
    model: ModelName = "garch"
    mu: float = 0.08  # Annualized expected arithmetic return
    sigma: float = 0.25  # Annualized volatility
    seed: int | None = 42
    antithetic: bool = True
    risk_free_rate: float = 0.04
    target_price: float | None = None
    initial_shares: float = 1.0
    periodic_contribution: float = 0.0
    contribution_every_days: int = 21
    trading_days: int = TRADING_DAYS

    # Student-t parameters
    df_t: float = 6.0

    # GARCH(1,1) parameters (daily decimal variance units)
    garch_omega: float = 1e-5
    garch_alpha: float = 0.07
    garch_beta: float = 0.88
    garch_init_var: float = 0.00025
    garch_df: float = 8.0

    # Merton Jump-Diffusion parameters
    diff_sigma: float = 0.22
    jump_lambda: float = 2.0  # jumps per year
    jump_mu: float = -0.02
    jump_sigma: float = 0.04

    # Block Bootstrap parameters
    historical_returns: np.ndarray | None = field(default=None, repr=False)
    block_size: int = 10
    center_bootstrap_to_mu: bool = True

    @classmethod
    def from_calibration(
        cls,
        start_price: float,
        cal: ModelCalibration,
        *,
        model: ModelName = "garch",
        drift_mode: str = "shrunk",
        vol_mode: str = "ewma",
        custom_mu: float | None = None,
        custom_sigma: float | None = None,
        horizon_days: int = 252,
        n_paths: int = 5000,
        seed: int | None = 42,
        antithetic: bool = True,
        risk_free_rate: float = 0.04,
        target_price: float | None = None,
        initial_investment: float | None = None,
        periodic_contribution: float = 0.0,
        contribution_every_days: int = 21,
        block_size: int = 10,
        center_bootstrap_to_mu: bool = True,
    ) -> SimulationParams:
        """Build SimulationParams directly from a calibrated ModelCalibration bundle."""
        if drift_mode == "mle":
            mu = cal.drift.mu_mle
        elif drift_mode == "shrunk":
            mu = cal.drift.mu_shrunk
        elif drift_mode == "risk_free":
            mu = risk_free_rate
        elif drift_mode == "custom" and custom_mu is not None:
            mu = float(custom_mu)
        else:
            mu = cal.drift.mu_shrunk

        if vol_mode == "ewma":
            sigma = cal.diagnostics.ewma_vol
        elif vol_mode == "historical":
            sigma = cal.diagnostics.annualized_vol
        elif vol_mode == "custom" and custom_sigma is not None:
            sigma = float(custom_sigma)
        else:
            sigma = cal.diagnostics.ewma_vol

        # Scale Merton diffusive vol proportionally if user overrides total vol
        hist_vol = max(cal.diagnostics.annualized_vol, 1e-8)
        diff_ratio = np.clip(cal.merton.diff_sigma_ann / hist_vol, 0.2, 1.0)
        diff_sigma = sigma * float(diff_ratio) if vol_mode == "custom" else cal.merton.diff_sigma_ann

        # Scale GARCH forecast vol cleanly if user overrides total vol manually
        if vol_mode == "custom":
            garch_init_var = (sigma**2) / TRADING_DAYS
            scale_ratio = (sigma / max(cal.garch.unconditional_vol_ann, 1e-8)) ** 2
            garch_omega = cal.garch.omega * float(scale_ratio)
        else:
            garch_init_var = cal.garch.forecast_var_daily
            garch_omega = cal.garch.omega

        shares = 1.0 if initial_investment is None else float(initial_investment) / float(start_price)

        return cls(
            start_price=float(start_price),
            horizon_days=int(horizon_days),
            n_paths=int(n_paths),
            model=model,
            mu=float(mu),
            sigma=float(max(sigma, 0.0)),
            seed=seed,
            antithetic=bool(antithetic),
            risk_free_rate=float(risk_free_rate),
            target_price=target_price,
            initial_shares=shares,
            periodic_contribution=float(max(periodic_contribution, 0.0)),
            contribution_every_days=int(max(contribution_every_days, 1)),
            df_t=cal.student_t.df,
            garch_omega=garch_omega,
            garch_alpha=cal.garch.alpha,
            garch_beta=cal.garch.beta,
            garch_init_var=garch_init_var,
            garch_df=cal.garch.innovations_df,
            diff_sigma=float(max(diff_sigma, 0.0)),
            jump_lambda=cal.merton.jump_lambda_ann,
            jump_mu=cal.merton.jump_mu,
            jump_sigma=cal.merton.jump_sigma,
            historical_returns=cal.log_returns,
            block_size=int(max(block_size, 1)),
            center_bootstrap_to_mu=bool(center_bootstrap_to_mu),
        )


@dataclass(frozen=True)
class SimulationMetrics:
    """Risk, return, and convergence diagnostics for a simulation run."""

    expected_value: float
    median_value: float
    std_value: float
    min_value: float
    max_value: float
    total_invested: float
    expected_return_pct: float
    median_return_pct: float
    cagr_median_pct: float
    percentiles_value: dict[str, float]
    percentiles_price: dict[str, float]
    prob_profit: float
    prob_target: float | None
    prob_touch_target: float | None
    var_95_dollar: float
    var_95_pct: float
    cvar_95_dollar: float
    cvar_95_pct: float
    var_99_pct: float
    cvar_99_pct: float
    mean_max_drawdown_pct: float
    median_max_drawdown_pct: float
    worst_5pct_drawdown_pct: float
    prob_dd_10: float
    prob_dd_20: float
    prob_dd_30: float
    mc_std_error_price: float
    theoretical_mean_price: float
    terminal_skewness: float
    terminal_excess_kurtosis: float
    sharpe_sim: float


@dataclass(frozen=True)
class SimulationResult:
    """Full output of a Monte Carlo simulation."""

    params: SimulationParams
    price_paths: np.ndarray  # shape: (n_paths, horizon_days + 1)
    portfolio_paths: np.ndarray  # shape: (n_paths, horizon_days + 1)
    max_drawdowns: np.ndarray  # shape: (n_paths,), negative fractions e.g. -0.22
    percentile_bands: dict[str, np.ndarray]  # bands for price_paths
    portfolio_bands: dict[str, np.ndarray]  # bands for portfolio_paths
    convergence_n: np.ndarray
    convergence_mean: np.ndarray
    convergence_p5: np.ndarray
    metrics: SimulationMetrics


def _draw_normals(
    rng: np.random.Generator,
    n_paths: int,
    horizon_days: int,
    antithetic: bool,
) -> np.ndarray:
    if not antithetic or n_paths < 2:
        return rng.standard_normal((n_paths, horizon_days))
    half = n_paths // 2
    z = rng.standard_normal((half, horizon_days))
    paired = np.concatenate((z, -z), axis=0)
    if n_paths % 2 == 1:
        extra = rng.standard_normal((1, horizon_days))
        paired = np.concatenate((paired, extra), axis=0)
    return paired


def _draw_unit_student_t(
    rng: np.random.Generator,
    n_paths: int,
    horizon_days: int,
    df: float,
    antithetic: bool,
) -> np.ndarray:
    safe_df = max(float(df), 2.5)
    scale_factor = float(np.sqrt((safe_df - 2.0) / safe_df))
    if not antithetic or n_paths < 2:
        raw = rng.standard_t(safe_df, size=(n_paths, horizon_days))
    else:
        half = n_paths // 2
        z = rng.standard_t(safe_df, size=(half, horizon_days))
        raw = np.concatenate((z, -z), axis=0)
        if n_paths % 2 == 1:
            extra = rng.standard_t(safe_df, size=(1, horizon_days))
            raw = np.concatenate((raw, extra), axis=0)
    return raw * scale_factor


def _simulate_gbm_log_returns(params: SimulationParams, rng: np.random.Generator) -> np.ndarray:
    dt = 1.0 / params.trading_days
    drift = (params.mu - 0.5 * params.sigma**2) * dt
    vol_step = params.sigma * float(np.sqrt(dt))
    z = _draw_normals(rng, params.n_paths, params.horizon_days, params.antithetic)
    return drift + vol_step * z


def _simulate_student_t_log_returns(params: SimulationParams, rng: np.random.Generator) -> np.ndarray:
    dt = 1.0 / params.trading_days
    drift = (params.mu - 0.5 * params.sigma**2) * dt
    vol_step = params.sigma * float(np.sqrt(dt))
    innov = _draw_unit_student_t(rng, params.n_paths, params.horizon_days, params.df_t, params.antithetic)
    log_rets = drift + vol_step * innov
    # Soft guardrail prevents rare extreme tail overflow in exp() while preserving crash risk
    return np.clip(log_rets, -2.0, 2.0)


def _simulate_merton_log_returns(params: SimulationParams, rng: np.random.Generator) -> np.ndarray:
    dt = 1.0 / params.trading_days
    diff_sigma = params.diff_sigma
    lam = max(params.jump_lambda, 0.0)
    j_mu = params.jump_mu
    j_sigma = max(params.jump_sigma, 0.0)

    # Exact Merton jump compensator so E[S_T] = S_0 * exp(mu * T)
    jump_comp = float(np.exp(j_mu + 0.5 * j_sigma**2) - 1.0)
    drift = (params.mu - 0.5 * diff_sigma**2 - lam * jump_comp) * dt
    vol_step = diff_sigma * float(np.sqrt(dt))

    z_diff = _draw_normals(rng, params.n_paths, params.horizon_days, params.antithetic)
    n_jumps = rng.poisson(lam * dt, size=(params.n_paths, params.horizon_days))
    z_jump = rng.standard_normal((params.n_paths, params.horizon_days))
    jump_sizes = n_jumps * j_mu + np.sqrt(n_jumps) * j_sigma * z_jump

    log_rets = drift + vol_step * z_diff + jump_sizes
    return np.clip(log_rets, -2.0, 2.0)


def _simulate_garch_log_returns(params: SimulationParams, rng: np.random.Generator) -> np.ndarray:
    dt = 1.0 / params.trading_days
    n_paths = params.n_paths
    horizon = params.horizon_days

    omega = max(params.garch_omega, 1e-10)
    alpha = max(params.garch_alpha, 0.0)
    beta = max(params.garch_beta, 0.0)
    if alpha + beta >= 0.998:
        scale = 0.995 / (alpha + beta)
        alpha *= scale
        beta *= scale

    init_var = max(params.garch_init_var, 1e-10)
    # Upper cap prevents runaway variance under rare repeated extreme Student-t shocks
    uncond_var = omega / max(1.0 - alpha - beta, 1e-4)
    max_var = max(init_var * 25.0, uncond_var * 16.0, 0.04)
    min_var = max(init_var * 0.01, 1e-9)

    innov = _draw_unit_student_t(rng, n_paths, horizon, params.garch_df, params.antithetic)
    log_rets = np.empty((n_paths, horizon), dtype=float)
    var = np.full(n_paths, init_var, dtype=float)

    mu_dt = params.mu * dt
    for t in range(horizon):
        vol = np.sqrt(var)
        eps = vol * innov[:, t]
        # Exact time-varying Ito adjustment for conditional variance
        r_t = (mu_dt - 0.5 * var) + eps
        r_t = np.clip(r_t, -2.0, 2.0)
        log_rets[:, t] = r_t
        var = omega + alpha * (eps * eps) + beta * var
        np.clip(var, min_var, max_var, out=var)

    return log_rets


def _simulate_block_bootstrap_log_returns(
    params: SimulationParams,
    rng: np.random.Generator,
) -> np.ndarray:
    hist = params.historical_returns
    if hist is None or hist.size < 5:
        raise ValueError("Block bootstrap requires at least 5 historical log-return observations.")
    hist = np.asarray(hist, dtype=float)
    n_hist = hist.size
    n_paths = params.n_paths
    horizon = params.horizon_days

    if params.center_bootstrap_to_mu:
        dt = 1.0 / params.trading_days
        target_daily_log = (params.mu - 0.5 * params.sigma**2) * dt
        sample = hist - float(np.mean(hist)) + target_daily_log
    else:
        sample = hist

    # Stationary bootstrap (Politis & Romano): geometric block lengths with mean block_size
    p_new_block = 1.0 / max(float(params.block_size), 1.0)
    indices = np.empty((n_paths, horizon), dtype=np.int64)
    indices[:, 0] = rng.integers(0, n_hist, size=n_paths)
    new_block_flags = rng.random((n_paths, horizon - 1)) < p_new_block
    fresh_starts = rng.integers(0, n_hist, size=(n_paths, horizon - 1))

    for t in range(1, horizon):
        cont = (indices[:, t - 1] + 1) % n_hist
        indices[:, t] = np.where(new_block_flags[:, t - 1], fresh_starts[:, t - 1], cont)

    return sample[indices]


def _compute_max_drawdowns(paths: np.ndarray) -> np.ndarray:
    """Compute per-path maximum peak-to-trough drawdown (negative fractions)."""
    running_max = np.maximum.accumulate(paths, axis=1)
    drawdowns = (paths - running_max) / np.where(running_max > 0, running_max, 1.0)
    return np.min(drawdowns, axis=1)


def _compute_bands(paths: np.ndarray) -> dict[str, np.ndarray]:
    pct_levels = [5, 10, 25, 50, 75, 90, 95]
    raw = np.percentile(paths, pct_levels, axis=0)
    return {f"p{lvl}": raw[i] for i, lvl in enumerate(pct_levels)}


def _compute_convergence(final_prices: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    n = final_prices.size
    if n <= 20:
        counts = np.arange(1, n + 1)
    else:
        counts = np.unique(np.linspace(max(10, n // 40), n, 40, dtype=int))
        if counts[-1] != n:
            counts = np.append(counts, n)

    running_mean = np.array([float(np.mean(final_prices[:k])) for k in counts])
    running_p5 = np.array([float(np.percentile(final_prices[:k], 5)) for k in counts])
    return counts, running_mean, running_p5


def run_simulation(params: SimulationParams) -> SimulationResult:
    """Execute a vectorized Monte Carlo stock simulation and compute diagnostics."""
    if params.start_price <= 0:
        raise ValueError("start_price must be positive.")
    if params.horizon_days < 1:
        raise ValueError("horizon_days must be at least 1.")
    if params.n_paths < 1:
        raise ValueError("n_paths must be at least 1.")

    rng = np.random.default_rng(params.seed)

    if params.model == "gbm":
        log_rets = _simulate_gbm_log_returns(params, rng)
    elif params.model == "student_t":
        log_rets = _simulate_student_t_log_returns(params, rng)
    elif params.model == "merton":
        log_rets = _simulate_merton_log_returns(params, rng)
    elif params.model == "garch":
        log_rets = _simulate_garch_log_returns(params, rng)
    elif params.model == "block_bootstrap":
        log_rets = _simulate_block_bootstrap_log_returns(params, rng)
    else:
        raise ValueError(f"Unsupported model: {params.model!r}")

    cum_log = np.concatenate(
        (np.zeros((params.n_paths, 1), dtype=float), np.cumsum(log_rets, axis=1)),
        axis=1,
    )
    price_paths = params.start_price * np.exp(cum_log)

    # Dollar-cost averaging portfolio accounting if periodic_contribution > 0
    initial_value = params.initial_shares * params.start_price
    if params.periodic_contribution > 0:
        shares = np.full(params.n_paths, params.initial_shares, dtype=float)
        portfolio_paths = np.empty_like(price_paths)
        portfolio_paths[:, 0] = initial_value
        total_invested = initial_value
        step = max(params.contribution_every_days, 1)
        for t in range(1, params.horizon_days + 1):
            if t % step == 0:
                shares += params.periodic_contribution / np.maximum(price_paths[:, t], 1e-9)
                total_invested += params.periodic_contribution
            portfolio_paths[:, t] = shares * price_paths[:, t]
    else:
        portfolio_paths = price_paths * params.initial_shares
        total_invested = initial_value

    final_prices = price_paths[:, -1]
    final_values = portfolio_paths[:, -1]
    max_drawdowns = _compute_max_drawdowns(portfolio_paths)

    pct_keys = [1, 5, 10, 25, 50, 75, 90, 95, 99]
    pv_raw = np.percentile(final_values, pct_keys)
    pp_raw = np.percentile(final_prices, pct_keys)
    percentiles_value = {f"p{k}": float(pv_raw[i]) for i, k in enumerate(pct_keys)}
    percentiles_price = {f"p{k}": float(pp_raw[i]) for i, k in enumerate(pct_keys)}

    expected_val = float(np.mean(final_values))
    median_val = float(percentiles_value["p50"])
    std_val = float(np.std(final_values, ddof=1)) if params.n_paths > 1 else 0.0

    # PnL relative to total capital invested
    pnl = final_values - total_invested
    pnl_pct = pnl / max(total_invested, 1e-9)

    p5_pnl = float(np.percentile(pnl, 5))
    tail_5 = pnl[pnl <= p5_pnl]
    cvar_95_dollar = float(-np.mean(tail_5)) if tail_5.size > 0 else float(-p5_pnl)
    var_95_dollar = float(-p5_pnl)

    p5_pct = float(np.percentile(pnl_pct, 5))
    tail_5_pct = pnl_pct[pnl_pct <= p5_pct]
    var_95_pct = float(-p5_pct)
    cvar_95_pct = float(-np.mean(tail_5_pct)) if tail_5_pct.size > 0 else float(-p5_pct)

    p1_pct = float(np.percentile(pnl_pct, 1))
    tail_1_pct = pnl_pct[pnl_pct <= p1_pct]
    var_99_pct = float(-p1_pct)
    cvar_99_pct = float(-np.mean(tail_1_pct)) if tail_1_pct.size > 0 else float(-p1_pct)

    years = params.horizon_days / params.trading_days
    expected_ret = expected_val / max(total_invested, 1e-9) - 1.0
    median_ret = median_val / max(total_invested, 1e-9) - 1.0
    cagr_median = (max(median_val / max(total_invested, 1e-9), 1e-9) ** (1.0 / max(years, 1e-6))) - 1.0

    prob_target = None
    prob_touch_target = None
    if params.target_price is not None and params.target_price > 0:
        prob_target = float(np.mean(final_prices >= params.target_price))
        prob_touch_target = float(np.mean(np.max(price_paths, axis=1) >= params.target_price))

    mc_se_price = float(np.std(final_prices, ddof=1) / np.sqrt(params.n_paths)) if params.n_paths > 1 else 0.0
    theoretical_mean = float(params.start_price * np.exp(params.mu * years))

    if params.n_paths >= 8 and np.std(final_prices) > 1e-10 * max(abs(float(np.mean(final_prices))), 1.0):
        term_skew = float(stats.skew(final_prices, bias=False))
        term_kurt = float(stats.kurtosis(final_prices, fisher=True, bias=False))
    else:
        term_skew, term_kurt = 0.0, 0.0

    ann_vol_sim = float(np.std(pnl_pct, ddof=1) / np.sqrt(max(years, 1e-6))) if params.n_paths > 1 else 0.0
    ann_ret_sim = float(expected_ret / max(years, 1e-6))
    sharpe_sim = (ann_ret_sim - params.risk_free_rate) / ann_vol_sim if ann_vol_sim > 0 else 0.0

    metrics = SimulationMetrics(
        expected_value=expected_val,
        median_value=median_val,
        std_value=std_val,
        min_value=float(np.min(final_values)),
        max_value=float(np.max(final_values)),
        total_invested=float(total_invested),
        expected_return_pct=float(expected_ret),
        median_return_pct=float(median_ret),
        cagr_median_pct=float(cagr_median),
        percentiles_value=percentiles_value,
        percentiles_price=percentiles_price,
        prob_profit=float(np.mean(final_values > total_invested)),
        prob_target=prob_target,
        prob_touch_target=prob_touch_target,
        var_95_dollar=var_95_dollar,
        var_95_pct=var_95_pct,
        cvar_95_dollar=cvar_95_dollar,
        cvar_95_pct=cvar_95_pct,
        var_99_pct=var_99_pct,
        cvar_99_pct=cvar_99_pct,
        mean_max_drawdown_pct=float(np.mean(max_drawdowns)),
        median_max_drawdown_pct=float(np.median(max_drawdowns)),
        worst_5pct_drawdown_pct=float(np.percentile(max_drawdowns, 5)),
        prob_dd_10=float(np.mean(max_drawdowns <= -0.10)),
        prob_dd_20=float(np.mean(max_drawdowns <= -0.20)),
        prob_dd_30=float(np.mean(max_drawdowns <= -0.30)),
        mc_std_error_price=mc_se_price,
        theoretical_mean_price=theoretical_mean,
        terminal_skewness=term_skew,
        terminal_excess_kurtosis=term_kurt,
        sharpe_sim=float(sharpe_sim),
    )

    conv_n, conv_mean, conv_p5 = _compute_convergence(final_prices)
    return SimulationResult(
        params=params,
        price_paths=price_paths,
        portfolio_paths=portfolio_paths,
        max_drawdowns=max_drawdowns,
        percentile_bands=_compute_bands(price_paths),
        portfolio_bands=_compute_bands(portfolio_paths),
        convergence_n=conv_n,
        convergence_mean=conv_mean,
        convergence_p5=conv_p5,
        metrics=metrics,
    )
