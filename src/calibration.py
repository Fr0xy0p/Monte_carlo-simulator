"""Historical parameter estimation and stochastic model calibration."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import optimize, stats

TRADING_DAYS = 252


@dataclass(frozen=True)
class ReturnDiagnostics:
    """Empirical diagnostics on historical daily log returns."""

    n_obs: int
    n_years: float
    mean_daily_log: float
    std_daily_log: float
    annualized_log_return: float
    annualized_arith_mu: float
    annualized_vol: float
    ewma_vol: float
    skewness: float
    excess_kurtosis: float
    jarque_bera_stat: float
    jarque_bera_pvalue: float
    is_normal_5pct: bool
    lag1_return_autocorr: float
    lag1_sq_return_autocorr: float
    has_vol_clustering: bool
    hist_max_drawdown: float
    hist_var_95_daily: float
    hist_cvar_95_daily: float
    sharpe_estimate: float


@dataclass(frozen=True)
class DriftEstimate:
    """Raw vs. Empirical-Bayes shrunk drift estimate."""

    mu_mle: float
    mu_shrunk: float
    mu_prior: float
    drift_std_error: float
    shrinkage_weight: float
    ci_95_low: float
    ci_95_high: float


@dataclass(frozen=True)
class StudentTFit:
    """MLE fit for Student-t daily log returns."""

    df: float
    loc: float
    scale: float
    unit_var_factor: float  # sqrt((df - 2) / df) so scaled draws have variance 1


@dataclass(frozen=True)
class GarchFit:
    """GARCH(1,1) parameters on daily log returns (decimal variance units)."""

    omega: float
    alpha: float
    beta: float
    persistence: float
    unconditional_vol_ann: float
    forecast_var_daily: float
    forecast_vol_ann: float
    innovations_df: float
    converged: bool
    last_residual: float


@dataclass(frozen=True)
class MertonJumpFit:
    """Merton jump-diffusion parameters estimated via robust threshold separation."""

    diff_sigma_ann: float
    jump_lambda_ann: float
    jump_mu: float
    jump_sigma: float
    n_jumps_detected: int
    jump_ratio: float


@dataclass(frozen=True)
class ModelCalibration:
    """Complete calibration bundle for all supported Monte Carlo models."""

    diagnostics: ReturnDiagnostics
    drift: DriftEstimate
    student_t: StudentTFit
    garch: GarchFit
    merton: MertonJumpFit
    log_returns: np.ndarray


def compute_log_returns(prices: np.ndarray) -> np.ndarray:
    """Compute finite daily log returns from a positive price series."""
    arr = np.asarray(prices, dtype=float)
    arr = arr[np.isfinite(arr) & (arr > 0)]
    if arr.size < 2:
        raise ValueError("Need at least 2 positive price observations to compute returns.")
    returns = np.diff(np.log(arr))
    return returns[np.isfinite(returns)]


def estimate_ewma_vol(
    log_returns: np.ndarray,
    lam: float = 0.94,
    trading_days: int = TRADING_DAYS,
) -> float:
    """Estimate annualized volatility via RiskMetrics EWMA decay."""
    r = np.asarray(log_returns, dtype=float)
    if r.size < 2:
        return 0.0
    centered = r - np.mean(r)
    weights = np.power(lam, np.arange(centered.size - 1, -1, -1, dtype=float))
    weights /= np.sum(weights)
    var_daily = float(np.sum(weights * np.square(centered)))
    return float(np.sqrt(max(var_daily, 0.0) * trading_days))


def _historical_max_drawdown(log_returns: np.ndarray) -> float:
    """Compute worst peak-to-trough percentage drawdown from log returns."""
    wealth = np.exp(np.concatenate(([0.0], np.cumsum(log_returns))))
    running_max = np.maximum.accumulate(wealth)
    drawdowns = (wealth - running_max) / running_max
    return float(np.min(drawdowns))


def _safe_autocorr(x: np.ndarray, lag: int = 1) -> float:
    if x.size <= lag + 2:
        return 0.0
    x0 = x[:-lag]
    x1 = x[lag:]
    std0 = np.std(x0)
    std1 = np.std(x1)
    if std0 == 0.0 or std1 == 0.0:
        return 0.0
    corr = float(np.corrcoef(x0, x1)[0, 1])
    return corr if np.isfinite(corr) else 0.0


def compute_return_diagnostics(
    log_returns: np.ndarray,
    risk_free_rate: float = 0.04,
    ewma_lambda: float = 0.94,
    trading_days: int = TRADING_DAYS,
) -> ReturnDiagnostics:
    """Compute statistical diagnostics describing how non-normal and clustered returns are."""
    r = np.asarray(log_returns, dtype=float)
    n_obs = int(r.size)
    if n_obs < 5:
        raise ValueError("Need at least 5 return observations for diagnostics.")

    n_years = n_obs / trading_days
    mean_daily = float(np.mean(r))
    std_daily = float(np.std(r, ddof=1))
    ann_log = mean_daily * trading_days
    ann_vol = std_daily * float(np.sqrt(trading_days))
    ann_arith_mu = ann_log + 0.5 * ann_vol**2
    ewma_vol = estimate_ewma_vol(r, lam=ewma_lambda, trading_days=trading_days)

    skew = float(stats.skew(r, bias=False)) if std_daily > 0 else 0.0
    ex_kurt = float(stats.kurtosis(r, fisher=True, bias=False)) if std_daily > 0 else 0.0

    if n_obs >= 8 and std_daily > 0:
        jb_res = stats.jarque_bera(r)
        jb_stat = float(jb_res.statistic)
        jb_pval = float(jb_res.pvalue)
    else:
        jb_stat, jb_pval = 0.0, 1.0

    lag1_ac = _safe_autocorr(r, lag=1)
    lag1_sq_ac = _safe_autocorr(np.square(r - mean_daily), lag=1)
    # Approximate Bartlett 95% threshold for white noise autocorrelation: 1.96 / sqrt(n)
    vol_cluster_threshold = 1.96 / np.sqrt(n_obs)

    var_95_log = float(np.percentile(r, 5))
    tail = r[r <= var_95_log]
    cvar_95_log = float(np.mean(tail)) if tail.size > 0 else var_95_log
    # Express daily VaR / CVaR in simple percentage return terms
    hist_var_95 = float(np.expm1(var_95_log))
    hist_cvar_95 = float(np.expm1(cvar_95_log))

    sharpe = (ann_arith_mu - risk_free_rate) / ann_vol if ann_vol > 0 else 0.0

    return ReturnDiagnostics(
        n_obs=n_obs,
        n_years=float(n_years),
        mean_daily_log=mean_daily,
        std_daily_log=std_daily,
        annualized_log_return=float(ann_log),
        annualized_arith_mu=float(ann_arith_mu),
        annualized_vol=float(ann_vol),
        ewma_vol=float(ewma_vol),
        skewness=skew,
        excess_kurtosis=ex_kurt,
        jarque_bera_stat=jb_stat,
        jarque_bera_pvalue=jb_pval,
        is_normal_5pct=bool(jb_pval >= 0.05),
        lag1_return_autocorr=lag1_ac,
        lag1_sq_return_autocorr=lag1_sq_ac,
        has_vol_clustering=bool(lag1_sq_ac > vol_cluster_threshold),
        hist_max_drawdown=_historical_max_drawdown(r),
        hist_var_95_daily=hist_var_95,
        hist_cvar_95_daily=hist_cvar_95,
        sharpe_estimate=float(sharpe),
    )


def estimate_shrunk_drift(
    mu_mle: float,
    sigma_ann: float,
    n_years: float,
    prior_mu: float = 0.08,
    prior_tau: float = 0.08,
) -> DriftEstimate:
    """Empirical-Bayes shrinkage of noisy historical drift toward a market prior."""
    safe_years = max(float(n_years), 1.0 / TRADING_DAYS)
    se = float(sigma_ann) / float(np.sqrt(safe_years))
    sample_var = se**2
    prior_var = max(float(prior_tau), 1e-6) ** 2

    if sample_var <= 0.0:
        weight = 1.0
    else:
        weight = float(prior_var / (prior_var + sample_var))

    mu_shrunk = weight * float(mu_mle) + (1.0 - weight) * float(prior_mu)
    return DriftEstimate(
        mu_mle=float(mu_mle),
        mu_shrunk=float(mu_shrunk),
        mu_prior=float(prior_mu),
        drift_std_error=se,
        shrinkage_weight=weight,
        ci_95_low=float(mu_mle - 1.96 * se),
        ci_95_high=float(mu_mle + 1.96 * se),
    )


def fit_student_t(log_returns: np.ndarray, min_df: float = 2.5, max_df: float = 60.0) -> StudentTFit:
    """Fit a Student-t distribution to daily log returns with variance-finite bounds."""
    r = np.asarray(log_returns, dtype=float)
    std = float(np.std(r, ddof=1))
    mean = float(np.mean(r))

    if std <= 1e-12 or r.size < 20:
        df = max_df
        return StudentTFit(
            df=df,
            loc=mean,
            scale=std,
            unit_var_factor=float(np.sqrt((df - 2.0) / df)),
        )

    try:
        df_raw, loc_raw, scale_raw = stats.t.fit(r)
        df = float(np.clip(df_raw, min_df, max_df))
        loc = float(loc_raw) if np.isfinite(loc_raw) else mean
        scale = float(scale_raw) if (np.isfinite(scale_raw) and scale_raw > 0) else std
    except Exception:
        # Moment fallback from excess kurtosis: ex_kurt = 6 / (df - 4) for df > 4
        ex_kurt = max(float(stats.kurtosis(r, fisher=True, bias=False)), 0.1)
        df = float(np.clip(4.0 + 6.0 / ex_kurt, min_df, max_df))
        loc = mean
        scale = std

    return StudentTFit(
        df=df,
        loc=loc,
        scale=scale,
        unit_var_factor=float(np.sqrt((df - 2.0) / df)),
    )


def _garch_neg_log_likelihood(params: np.ndarray, eps: np.ndarray, init_var: float) -> float:
    omega, alpha, beta = params
    if omega <= 1e-10 or alpha < 0.0 or beta < 0.0 or (alpha + beta) >= 0.998:
        return 1e12

    n = eps.size
    var = np.empty(n, dtype=float)
    var[0] = max(init_var, 1e-8)
    eps2 = eps * eps
    for t in range(1, n):
        v = omega + alpha * eps2[t - 1] + beta * var[t - 1]
        var[t] = v if v > 1e-10 else 1e-10

    nll = 0.5 * np.sum(np.log(2.0 * np.pi) + np.log(var) + eps2 / var)
    return float(nll) if np.isfinite(nll) else 1e12


def fit_garch11(
    log_returns: np.ndarray,
    trading_days: int = TRADING_DAYS,
) -> GarchFit:
    """Fit a GARCH(1,1) volatility model via constrained MLE on daily returns."""
    r = np.asarray(log_returns, dtype=float)
    eps_dec = r - np.mean(r)
    sample_var_dec = float(np.var(eps_dec, ddof=1)) if eps_dec.size > 1 else 0.0

    # Fallback parameters if history is too short or nearly flat
    if eps_dec.size < 60 or sample_var_dec <= 1e-12:
        ewma_vol = estimate_ewma_vol(r, trading_days=trading_days)
        init_var = max((ewma_vol**2) / trading_days, sample_var_dec, 1e-10)
        alpha, beta = 0.06, 0.90
        omega = max(sample_var_dec * (1.0 - alpha - beta), 1e-10)
        uncond_vol = float(np.sqrt(max(sample_var_dec, 0.0) * trading_days))
        return GarchFit(
            omega=omega,
            alpha=alpha,
            beta=beta,
            persistence=alpha + beta,
            unconditional_vol_ann=uncond_vol,
            forecast_var_daily=init_var,
            forecast_vol_ann=float(np.sqrt(init_var * trading_days)),
            innovations_df=30.0,
            converged=False,
            last_residual=float(eps_dec[-1]) if eps_dec.size else 0.0,
        )

    # Scale returns by 100 for better optimizer conditioning
    eps_pct = eps_dec * 100.0
    var_pct = float(np.var(eps_pct, ddof=1))
    x0_candidates = [
        np.array([0.05 * var_pct, 0.07, 0.88]),
        np.array([0.10 * var_pct, 0.12, 0.78]),
        np.array([0.02 * var_pct, 0.04, 0.94]),
    ]
    bounds = [(1e-8, var_pct * 2.0), (0.0, 0.5), (0.0, 0.995)]
    constraints = [{"type": "ineq", "fun": lambda p: 0.997 - (p[1] + p[2])}]

    best_res = None
    for x0 in x0_candidates:
        try:
            res = optimize.minimize(
                _garch_neg_log_likelihood,
                x0=x0,
                args=(eps_pct, var_pct),
                method="SLSQP",
                bounds=bounds,
                constraints=constraints,
                options={"maxiter": 200, "ftol": 1e-7},
            )
            if best_res is None or res.fun < best_res.fun:
                best_res = res
        except Exception:
            continue

    if best_res is None or not np.isfinite(best_res.fun) or best_res.fun >= 1e11:
        alpha, beta = 0.06, 0.91
        omega_pct = max(var_pct * (1.0 - alpha - beta), 1e-8)
        converged = False
    else:
        omega_pct, alpha, beta = (float(best_res.x[0]), float(best_res.x[1]), float(best_res.x[2]))
        if alpha + beta >= 0.997:
            scale = 0.995 / (alpha + beta)
            alpha *= scale
            beta *= scale
        converged = bool(best_res.success)

    # Filter historical conditional variance path to get exact next-step forecast & standardized residuals
    n = eps_pct.size
    var_path_pct = np.empty(n, dtype=float)
    var_path_pct[0] = max(var_pct, 1e-8)
    for t in range(1, n):
        v = omega_pct + alpha * eps_pct[t - 1] ** 2 + beta * var_path_pct[t - 1]
        var_path_pct[t] = v if v > 1e-8 else 1e-8

    next_var_pct = omega_pct + alpha * eps_pct[-1] ** 2 + beta * var_path_pct[-1]
    next_var_pct = max(float(next_var_pct), 1e-8)

    # Fit Student-t df to standardized GARCH residuals to capture remaining fat tails
    std_resid = eps_pct / np.sqrt(var_path_pct)
    resid_t = fit_student_t(std_resid, min_df=3.5, max_df=60.0)

    # Convert variance back from percent^2 to decimal^2
    omega_dec = omega_pct / 1e4
    next_var_dec = next_var_pct / 1e4
    persistence = alpha + beta
    uncond_var_dec = omega_dec / max(1.0 - persistence, 1e-4)
    # Guard unconditional volatility from exploding if persistence ≈ 0.997
    uncond_var_dec = min(uncond_var_dec, sample_var_dec * 9.0)

    return GarchFit(
        omega=float(omega_dec),
        alpha=float(alpha),
        beta=float(beta),
        persistence=float(persistence),
        unconditional_vol_ann=float(np.sqrt(uncond_var_dec * trading_days)),
        forecast_var_daily=float(next_var_dec),
        forecast_vol_ann=float(np.sqrt(next_var_dec * trading_days)),
        innovations_df=float(resid_t.df),
        converged=converged,
        last_residual=float(eps_dec[-1]),
    )


def fit_merton_jumps(
    log_returns: np.ndarray,
    z_threshold: float = 3.5,
    trading_days: int = TRADING_DAYS,
) -> MertonJumpFit:
    """Estimate Merton jump-diffusion parameters using robust MAD threshold separation."""
    r = np.asarray(log_returns, dtype=float)
    n = r.size
    if n < 20:
        vol_ann = float(np.std(r, ddof=1) * np.sqrt(trading_days)) if n > 1 else 0.0
        return MertonJumpFit(
            diff_sigma_ann=vol_ann,
            jump_lambda_ann=0.0,
            jump_mu=0.0,
            jump_sigma=0.0,
            n_jumps_detected=0,
            jump_ratio=0.0,
        )

    med = float(np.median(r))
    mad = float(np.median(np.abs(r - med)))
    robust_sigma = 1.4826 * mad
    if robust_sigma <= 1e-12:
        robust_sigma = float(np.std(r, ddof=1))
    if robust_sigma <= 1e-12:
        return MertonJumpFit(0.0, 0.0, 0.0, 0.0, 0, 0.0)

    # One-step threshold separation of jump days vs diffusive days
    is_jump = np.abs(r - med) > (z_threshold * robust_sigma)
    n_jumps = int(np.sum(is_jump))
    diff_returns = r[~is_jump]
    jump_returns = r[is_jump]

    if diff_returns.size >= 5:
        diff_sigma_ann = float(np.std(diff_returns, ddof=1) * np.sqrt(trading_days))
    else:
        diff_sigma_ann = float(np.std(r, ddof=1) * np.sqrt(trading_days))

    if n_jumps >= 1:
        n_years = max(n / trading_days, 1.0 / trading_days)
        jump_lambda_ann = float(np.clip(n_jumps / n_years, 0.0, 25.0))
        jump_mu = float(np.mean(jump_returns - med))
        if n_jumps >= 2:
            jump_sigma = float(np.std(jump_returns, ddof=1))
        else:
            jump_sigma = float(max(abs(jump_returns[0] - med) * 0.35, robust_sigma))
    else:
        jump_lambda_ann = 0.0
        jump_mu = 0.0
        jump_sigma = 0.0

    return MertonJumpFit(
        diff_sigma_ann=diff_sigma_ann,
        jump_lambda_ann=jump_lambda_ann,
        jump_mu=jump_mu,
        jump_sigma=jump_sigma,
        n_jumps_detected=n_jumps,
        jump_ratio=float(n_jumps / n),
    )


def calibrate_all(
    prices: np.ndarray,
    risk_free_rate: float = 0.04,
    prior_mu: float = 0.08,
    prior_tau: float = 0.08,
    ewma_lambda: float = 0.94,
    jump_z_threshold: float = 3.5,
    trading_days: int = TRADING_DAYS,
) -> ModelCalibration:
    """Calibrate diagnostics, shrinkage drift, and all stochastic models from prices."""
    log_returns = compute_log_returns(prices)
    diagnostics = compute_return_diagnostics(
        log_returns,
        risk_free_rate=risk_free_rate,
        ewma_lambda=ewma_lambda,
        trading_days=trading_days,
    )
    drift = estimate_shrunk_drift(
        mu_mle=diagnostics.annualized_arith_mu,
        sigma_ann=diagnostics.annualized_vol,
        n_years=diagnostics.n_years,
        prior_mu=prior_mu,
        prior_tau=prior_tau,
    )
    student_t = fit_student_t(log_returns)
    garch = fit_garch11(log_returns, trading_days=trading_days)
    merton = fit_merton_jumps(log_returns, z_threshold=jump_z_threshold, trading_days=trading_days)

    return ModelCalibration(
        diagnostics=diagnostics,
        drift=drift,
        student_t=student_t,
        garch=garch,
        merton=merton,
        log_returns=log_returns,
    )
