"""Statistical accuracy, moment-matching, and edge-case tests for the simulator."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.backtest import compare_models, run_holdout_backtest
from src.calibration import (
    TRADING_DAYS,
    calibrate_all,
    compute_log_returns,
    estimate_shrunk_drift,
    fit_garch11,
    fit_merton_jumps,
    fit_student_t,
)
from src.simulator import SimulationParams, run_simulation


def _synthetic_prices(n_days: int = 800, mu: float = 0.08, sigma: float = 0.25, seed: int = 7) -> np.ndarray:
    rng = np.random.default_rng(seed)
    dt = 1.0 / TRADING_DAYS
    rets = (mu - 0.5 * sigma**2) * dt + sigma * np.sqrt(dt) * rng.standard_normal(n_days)
    return 100.0 * np.exp(np.concatenate(([0.0], np.cumsum(rets))))


def _fat_tail_prices(n_days: int = 900, df: float = 4.0, sigma: float = 0.25, seed: int = 11) -> np.ndarray:
    rng = np.random.default_rng(seed)
    dt = 1.0 / TRADING_DAYS
    scale = np.sqrt((df - 2.0) / df)
    z = rng.standard_t(df, size=n_days) * scale
    rets = (0.08 - 0.5 * sigma**2) * dt + sigma * np.sqrt(dt) * z
    return 100.0 * np.exp(np.concatenate(([0.0], np.cumsum(rets))))


def test_gbm_matches_theoretical_mean_and_variance() -> None:
    s0, mu, sigma, horizon, n_paths = 100.0, 0.10, 0.20, 252, 20000
    params = SimulationParams(
        start_price=s0,
        horizon_days=horizon,
        n_paths=n_paths,
        model="gbm",
        mu=mu,
        sigma=sigma,
        seed=123,
        antithetic=True,
    )
    res = run_simulation(params)
    finals = res.price_paths[:, -1]

    expected_theory = s0 * np.exp(mu * 1.0)
    var_theory = (s0**2) * np.exp(2.0 * mu) * (np.exp(sigma**2) - 1.0)

    assert finals.mean() == pytest.approx(expected_theory, rel=0.01)
    assert np.var(finals, ddof=1) == pytest.approx(var_theory, rel=0.06)


def test_merton_zero_jumps_matches_gbm_mean() -> None:
    s0, mu, sigma = 150.0, 0.09, 0.22
    p = SimulationParams(
        start_price=s0,
        horizon_days=252,
        n_paths=15000,
        model="merton",
        mu=mu,
        sigma=sigma,
        diff_sigma=sigma,
        jump_lambda=0.0,
        jump_mu=0.0,
        jump_sigma=0.0,
        seed=99,
        antithetic=True,
    )
    res = run_simulation(p)
    assert res.price_paths[:, -1].mean() == pytest.approx(s0 * np.exp(mu), rel=0.01)


def test_merton_with_jumps_preserves_compensated_mean() -> None:
    s0, mu = 100.0, 0.08
    p = SimulationParams(
        start_price=s0,
        horizon_days=252,
        n_paths=20000,
        model="merton",
        mu=mu,
        sigma=0.25,
        diff_sigma=0.20,
        jump_lambda=3.0,
        jump_mu=-0.05,
        jump_sigma=0.06,
        seed=55,
        antithetic=True,
    )
    res = run_simulation(p)
    # Compensated jump-diffusion must still match E[S_T] = S_0 * exp(mu * T)
    assert res.price_paths[:, -1].mean() == pytest.approx(s0 * np.exp(mu), rel=0.025)


def test_antithetic_variates_reduce_sampling_error() -> None:
    plain_means = []
    anti_means = []
    for seed in range(25):
        r_plain = run_simulation(
            SimulationParams(start_price=100.0, horizon_days=252, n_paths=1000, model="gbm", mu=0.08, sigma=0.25, seed=seed, antithetic=False)
        )
        r_anti = run_simulation(
            SimulationParams(start_price=100.0, horizon_days=252, n_paths=1000, model="gbm", mu=0.08, sigma=0.25, seed=seed, antithetic=True)
        )
        plain_means.append(r_plain.price_paths[:, -1].mean())
        anti_means.append(r_anti.price_paths[:, -1].mean())

    assert np.std(anti_means) < np.std(plain_means)


def test_student_t_calibration_and_fatter_tail_risk() -> None:
    prices = _fat_tail_prices(n_days=1000, df=4.0, sigma=0.25, seed=42)
    rets = compute_log_returns(prices)
    t_fit = fit_student_t(rets)
    assert 2.5 <= t_fit.df < 10.0

    gbm_res = run_simulation(
        SimulationParams(start_price=100.0, horizon_days=63, n_paths=12000, model="gbm", mu=0.08, sigma=0.25, seed=7)
    )
    t_res = run_simulation(
        SimulationParams(start_price=100.0, horizon_days=63, n_paths=12000, model="student_t", mu=0.08, sigma=0.25, df_t=3.5, seed=7)
    )
    # Student-t must produce heavier downside tail risk / higher kurtosis than Gaussian GBM
    assert t_res.metrics.cvar_99_pct > gbm_res.metrics.cvar_99_pct
    assert t_res.metrics.terminal_excess_kurtosis > gbm_res.metrics.terminal_excess_kurtosis


def test_drift_shrinkage_pulls_extreme_mle_toward_prior() -> None:
    est = estimate_shrunk_drift(mu_mle=0.55, sigma_ann=0.40, n_years=1.0, prior_mu=0.08, prior_tau=0.08)
    assert 0.08 < est.mu_shrunk < 0.15
    assert est.shrinkage_weight < 0.10


def test_garch_fit_and_simulation_stability() -> None:
    rng = np.random.default_rng(101)
    n = 1000
    omega, alpha, beta = 2e-5, 0.10, 0.85
    rets = np.empty(n)
    var = omega / (1.0 - alpha - beta)
    for t in range(n):
        rets[t] = np.sqrt(var) * rng.standard_normal()
        var = omega + alpha * rets[t] ** 2 + beta * var
    prices = 100.0 * np.exp(np.concatenate(([0.0], np.cumsum(rets))))

    fit = fit_garch11(compute_log_returns(prices))
    assert 0.0 <= fit.alpha < 0.5
    assert 0.0 <= fit.beta < 1.0
    assert fit.persistence < 0.999
    assert np.isfinite(fit.forecast_vol_ann) and fit.forecast_vol_ann > 0.0

    cal = calibrate_all(prices)
    p = SimulationParams.from_calibration(start_price=float(prices[-1]), cal=cal, model="garch", horizon_days=252, n_paths=3000, seed=1)
    res = run_simulation(p)
    assert np.all(np.isfinite(res.price_paths))
    assert np.all(res.price_paths > 0)


def test_merton_jump_detection() -> None:
    rng = np.random.default_rng(202)
    rets = rng.normal(0.0003, 0.01, size=500)
    rets[[50, 150, 300, 420]] = [-0.08, 0.07, -0.09, -0.07]
    j_fit = fit_merton_jumps(rets, z_threshold=3.5)
    assert j_fit.n_jumps_detected >= 3
    assert j_fit.jump_lambda_ann > 0.0
    assert j_fit.jump_sigma > 0.0


def test_block_bootstrap_reproducibility_and_centering() -> None:
    prices = _synthetic_prices(n_days=600)
    rets = compute_log_returns(prices)
    p = SimulationParams(
        start_price=100.0,
        horizon_days=126,
        n_paths=2000,
        model="block_bootstrap",
        mu=0.08,
        sigma=0.25,
        seed=42,
        historical_returns=rets,
        block_size=10,
        center_bootstrap_to_mu=True,
    )
    r1 = run_simulation(p)
    r2 = run_simulation(p)
    np.testing.assert_allclose(r1.price_paths, r2.price_paths)
    assert np.all(r1.price_paths > 0)


def test_sip_periodic_contributions_accounting() -> None:
    p = SimulationParams(
        start_price=100.0,
        horizon_days=252,
        n_paths=1000,
        model="gbm",
        mu=0.08,
        sigma=0.0,  # Zero volatility for exact deterministic check
        seed=1,
        initial_shares=10.0,  # $1,000 initial
        periodic_contribution=100.0,
        contribution_every_days=21,  # 12 contributions over 252 days
    )
    res = run_simulation(p)
    assert res.metrics.total_invested == pytest.approx(1000.0 + 12 * 100.0)
    # Positive drift -> final portfolio strictly exceeds total invested
    assert res.metrics.expected_value > res.metrics.total_invested
    assert res.metrics.prob_profit == 1.0


def test_model_comparison_and_backtest_pipeline() -> None:
    prices = _synthetic_prices(n_days=650, seed=31)
    dates = pd.bdate_range("2023-01-02", periods=prices.size)
    series = pd.Series(prices, index=dates)

    cal = calibrate_all(prices)
    base = SimulationParams.from_calibration(start_price=float(prices[-1]), cal=cal, horizon_days=63, n_paths=1000, seed=9)
    comp = compare_models(base, cal, n_paths=1000, seed=9)
    assert len(comp) == 5

    report = run_holdout_backtest(series, horizon_days=63, n_paths=800, n_rolling_windows=3, seed=9)
    assert len(report.results) == 5
    assert report.rolling_summary is not None
    assert len(report.rolling_summary) == 5
    for r in report.results:
        assert 0.0 <= r.pit_percentile <= 100.0
        assert 0.0 <= r.path_coverage_90 <= 100.0
        assert r.crps_pct >= 0.0


def test_validation_errors() -> None:
    with pytest.raises(ValueError):
        run_simulation(SimulationParams(start_price=-10.0))
    with pytest.raises(ValueError):
        run_simulation(SimulationParams(start_price=100.0, horizon_days=0))
    with pytest.raises(ValueError):
        run_simulation(SimulationParams(start_price=100.0, model="block_bootstrap", historical_returns=None))
