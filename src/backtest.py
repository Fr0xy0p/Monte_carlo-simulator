"""Walk-forward out-of-sample backtesting and probabilistic model scoring."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .calibration import calibrate_all
from .simulator import MODEL_SHORT_LABELS, ModelName, SimulationParams, run_simulation

ALL_MODELS: tuple[ModelName, ...] = ("garch", "student_t", "block_bootstrap", "merton", "gbm")


@dataclass(frozen=True)
class ModelComparisonRow:
    """Side-by-side comparison of simulated risk/return across models."""

    model_key: str
    model_name: str
    median_price: float
    expected_price: float
    p5_price: float
    p95_price: float
    prob_profit_pct: float
    var_95_pct: float
    cvar_95_pct: float
    median_max_dd_pct: float
    terminal_kurtosis: float


@dataclass(frozen=True)
class SingleBacktestResult:
    """Holdout forecast bands vs. realized future path for one model."""

    model_key: str
    model_name: str
    predicted_bands: dict[str, np.ndarray]  # aligned to test_prices (len H+1)
    realized_end_price: float
    predicted_median_end: float
    end_error_pct: float
    pit_percentile: float  # Realized ending price percentile inside predicted distribution
    crps_pct: float  # Normalized CRPS (lower is better)
    path_coverage_50: float  # % of test days inside [P25, P75]
    path_coverage_90: float  # % of test days inside [P5, P95]


@dataclass(frozen=True)
class BacktestReport:
    """Complete out-of-sample holdout backtest across all models."""

    train_dates: pd.DatetimeIndex
    train_prices: np.ndarray
    test_dates: pd.DatetimeIndex
    test_prices: np.ndarray
    horizon_days: int
    results: list[SingleBacktestResult]
    rolling_summary: pd.DataFrame | None


def _estimate_crps(samples: np.ndarray, obs: float, rng_seed: int = 123) -> float:
    """Estimate Continuous Ranked Probability Score (CRPS) using subsampled pairs."""
    s = np.asarray(samples, dtype=float)
    term1 = float(np.mean(np.abs(s - obs)))
    # Subsample up to 400 values for fast O(m log m) exact expectation of |X - X'|
    if s.size > 400:
        rng = np.random.default_rng(rng_seed)
        sub = np.sort(rng.choice(s, size=400, replace=False))
    else:
        sub = np.sort(s)
    m = sub.size
    # Exact formula for mean |X_i - X_j| over sorted array:
    weights = 2.0 * np.arange(m, dtype=float) - m + 1.0
    term2 = float(np.sum(weights * sub) / (m * m))
    return max(term1 - term2, 0.0)


def compare_models(
    base_params: SimulationParams,
    cal,
    drift_mode: str = "shrunk",
    vol_mode: str = "ewma",
    custom_mu: float | None = None,
    custom_sigma: float | None = None,
    n_paths: int = 4000,
    seed: int = 42,
    block_size: int = 10,
    center_bootstrap_to_mu: bool = True,
) -> list[ModelComparisonRow]:
    """Run all five stochastic models with identical horizon/seed settings for fair comparison."""
    rows: list[ModelComparisonRow] = []
    for model in ALL_MODELS:
        p = SimulationParams.from_calibration(
            start_price=base_params.start_price,
            cal=cal,
            model=model,
            drift_mode=drift_mode,
            vol_mode=vol_mode,
            custom_mu=custom_mu,
            custom_sigma=custom_sigma,
            horizon_days=base_params.horizon_days,
            n_paths=n_paths,
            seed=seed,
            antithetic=base_params.antithetic,
            risk_free_rate=base_params.risk_free_rate,
            target_price=base_params.target_price,
            initial_investment=base_params.initial_shares * base_params.start_price,
            periodic_contribution=base_params.periodic_contribution,
            contribution_every_days=base_params.contribution_every_days,
            block_size=block_size,
            center_bootstrap_to_mu=center_bootstrap_to_mu,
        )
        res = run_simulation(p)
        m = res.metrics
        rows.append(
            ModelComparisonRow(
                model_key=model,
                model_name=MODEL_SHORT_LABELS[model],
                median_price=m.percentiles_price["p50"],
                expected_price=float(np.mean(res.price_paths[:, -1])),
                p5_price=m.percentiles_price["p5"],
                p95_price=m.percentiles_price["p95"],
                prob_profit_pct=m.prob_profit * 100.0,
                var_95_pct=m.var_95_pct * 100.0,
                cvar_95_pct=m.cvar_95_pct * 100.0,
                median_max_dd_pct=m.median_max_drawdown_pct * 100.0,
                terminal_kurtosis=m.terminal_excess_kurtosis,
            )
        )
    return rows


def run_holdout_backtest(
    prices_series: pd.Series,
    horizon_days: int = 126,
    drift_mode: str = "shrunk",
    vol_mode: str = "ewma",
    risk_free_rate: float = 0.04,
    prior_mu: float = 0.08,
    n_paths: int = 3000,
    n_rolling_windows: int = 6,
    seed: int = 42,
) -> BacktestReport:
    """Walk-forward out-of-sample backtest with zero look-ahead bias."""
    clean = prices_series.dropna().astype(float)
    n_total = clean.size
    min_train = 180
    if n_total < min_train + horizon_days:
        raise ValueError(
            f"Need at least {min_train + horizon_days} trading days for a {horizon_days}-day "
            f"backtest (have {n_total}). Increase lookback period or shorten backtest horizon."
        )

    split_idx = n_total - horizon_days - 1
    train_s = clean.iloc[: split_idx + 1]
    test_s = clean.iloc[split_idx:]
    train_prices = train_s.to_numpy(dtype=float)
    test_prices = test_s.to_numpy(dtype=float)
    start_price = float(train_prices[-1])
    realized_end = float(test_prices[-1])

    # Strictly fit ONLY on training history
    cal = calibrate_all(train_prices, risk_free_rate=risk_free_rate, prior_mu=prior_mu)

    single_results: list[SingleBacktestResult] = []
    for model in ALL_MODELS:
        p = SimulationParams.from_calibration(
            start_price=start_price,
            cal=cal,
            model=model,
            drift_mode=drift_mode,
            vol_mode=vol_mode,
            horizon_days=horizon_days,
            n_paths=n_paths,
            seed=seed,
            antithetic=True,
            risk_free_rate=risk_free_rate,
        )
        res = run_simulation(p)
        bands = res.percentile_bands
        final_sim = res.price_paths[:, -1]

        pred_med = float(bands["p50"][-1])
        end_err = (pred_med - realized_end) / realized_end * 100.0
        pit = float(np.mean(final_sim <= realized_end) * 100.0)
        crps_pct = _estimate_crps(final_sim, realized_end) / start_price * 100.0

        # Skip day 0 where all bands equal start_price
        tp = test_prices[1:]
        cov_50 = float(np.mean((tp >= bands["p25"][1:]) & (tp <= bands["p75"][1:])) * 100.0)
        cov_90 = float(np.mean((tp >= bands["p5"][1:]) & (tp <= bands["p95"][1:])) * 100.0)

        single_results.append(
            SingleBacktestResult(
                model_key=model,
                model_name=MODEL_SHORT_LABELS[model],
                predicted_bands=bands,
                realized_end_price=realized_end,
                predicted_median_end=pred_med,
                end_error_pct=float(end_err),
                pit_percentile=pit,
                crps_pct=float(crps_pct),
                path_coverage_50=cov_50,
                path_coverage_90=cov_90,
            )
        )

    # Multi-origin rolling backtest so calibration isn't judged by just one lucky/unlucky window
    rolling_summary = _run_rolling_windows(
        clean.to_numpy(dtype=float),
        horizon_days=horizon_days,
        drift_mode=drift_mode,
        vol_mode=vol_mode,
        risk_free_rate=risk_free_rate,
        prior_mu=prior_mu,
        min_train=min_train,
        n_windows=n_rolling_windows,
        n_paths=1500,
        seed=seed,
    )

    return BacktestReport(
        train_dates=pd.DatetimeIndex(train_s.index),
        train_prices=train_prices,
        test_dates=pd.DatetimeIndex(test_s.index),
        test_prices=test_prices,
        horizon_days=horizon_days,
        results=single_results,
        rolling_summary=rolling_summary,
    )


def _run_rolling_windows(
    prices: np.ndarray,
    *,
    horizon_days: int,
    drift_mode: str,
    vol_mode: str,
    risk_free_rate: float,
    prior_mu: float,
    min_train: int,
    n_windows: int,
    n_paths: int,
    seed: int,
) -> pd.DataFrame | None:
    max_split = prices.size - horizon_days - 1
    if max_split < min_train:
        return None

    splits = np.unique(np.linspace(min_train, max_split, num=max(n_windows, 1), dtype=int))
    records: dict[str, list[dict[str, float]]] = {m: [] for m in ALL_MODELS}

    for i, sp in enumerate(splits):
        train = prices[: sp + 1]
        test_end = float(prices[sp + horizon_days])
        start_p = float(train[-1])
        cal = calibrate_all(train, risk_free_rate=risk_free_rate, prior_mu=prior_mu)

        for model in ALL_MODELS:
            p = SimulationParams.from_calibration(
                start_price=start_p,
                cal=cal,
                model=model,
                drift_mode=drift_mode,
                vol_mode=vol_mode,
                horizon_days=horizon_days,
                n_paths=n_paths,
                seed=seed + i * 17,
                antithetic=True,
                risk_free_rate=risk_free_rate,
            )
            res = run_simulation(p)
            finals = res.price_paths[:, -1]
            p5, p25, p50, p75, p95 = np.percentile(finals, [5, 25, 50, 75, 95])
            records[model].append(
                {
                    "in_50": float(p25 <= test_end <= p75),
                    "in_90": float(p5 <= test_end <= p95),
                    "abs_err_pct": float(abs(p50 - test_end) / test_end * 100.0),
                    "crps_pct": float(_estimate_crps(finals, test_end, rng_seed=seed + i) / start_p * 100.0),
                    "pit": float(np.mean(finals <= test_end) * 100.0),
                }
            )

    rows = []
    for model in ALL_MODELS:
        df_m = pd.DataFrame(records[model])
        rows.append(
            {
                "Model": MODEL_SHORT_LABELS[model],
                "Windows": int(len(df_m)),
                "50% CI Hit Rate (ideal 50%)": round(float(df_m["in_50"].mean() * 100.0), 1),
                "90% CI Hit Rate (ideal 90%)": round(float(df_m["in_90"].mean() * 100.0), 1),
                "Avg CRPS % (lower better)": round(float(df_m["crps_pct"].mean()), 2),
                "Median Abs Err %": round(float(df_m["abs_err_pct"].median()), 2),
                "Mean PIT % (ideal 50%)": round(float(df_m["pit"].mean()), 1),
            }
        )

    out = pd.DataFrame(rows).sort_values("Avg CRPS % (lower better)").reset_index(drop=True)
    return out
