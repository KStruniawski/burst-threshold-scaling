"""Incomplete-gamma threshold scaling fit (Raju & Netrapalli, ICML 2026).

Fits the regularized lower incomplete gamma accuracy decay law:
    a(c; r, q, alpha_exp) = gammainc(q / 2, q / (2 * r * c**(2 * alpha_exp)))

Note: `scipy.special.gammainc(a, x)` is already regularized (divided by Gamma(a)).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Mapping, Sequence

import numpy as np
from scipy import optimize, special

_EPS = 1e-12
_LOG_R_BOUNDS = (-25.0, 10.0)
_LOG_Q_BOUNDS = (-1.0, 8.0)
_LOG_ALPHA_BOUNDS = (-2.0, 2.0)
_BOUND_TOL = 1e-3


@dataclass(frozen=True)
class GammaFitResult:
    """Result of fitting the incomplete-gamma threshold curve to one arm."""

    r: float
    q: float
    alpha_exp: float
    c_50: float
    c50_in_range: bool
    log_likelihood: float
    deviance: float
    aic: float
    bic: float
    r2: float
    rmse: float
    n_obs: int
    n_params: int
    converged: bool
    at_boundary: bool
    exp_baseline: dict[str, float]
    linear_baseline: dict[str, float]
    delta_aic_vs_exp: float
    delta_aic_vs_lin: float


@dataclass(frozen=True)
class SurfaceFitResult:
    """Result of joint multi-arm surface fit with shared (q, alpha_exp) and arm-specific r."""

    q: float
    alpha_exp: float
    r_by_arm: dict[str, float]
    c50_by_arm: dict[str, float]
    c50_in_range_by_arm: dict[str, bool]
    log_likelihood: float
    deviance: float
    aic: float
    bic: float
    r2: float
    converged: bool
    at_boundary: bool
    per_arm_r2: dict[str, float] = field(default_factory=dict)
    non_identifiable_arms: list[str] = field(default_factory=list)
    relaxed_q_aic: float = float("nan")
    delta_aic_shared_vs_relaxed_q: float = float("nan")
    relaxed_q_and_alpha_aic: float = float("nan")
    relaxed_all_converged: bool = False
    baselines_all_converged: bool = False
    surface_exp_aic: float = float("nan")
    surface_lin_aic: float = float("nan")
    surface_logistic_aic: float = float("nan")
    surface_weibull_aic: float = float("nan")
    delta_aic_vs_exp: float = float("nan")
    delta_aic_vs_lin: float = float("nan")
    delta_aic_vs_logistic: float = float("nan")
    delta_aic_vs_weibull: float = float("nan")


def incomplete_gamma_accuracy(
    c: np.ndarray | float,
    r: float,
    q: float,
    alpha_exp: float = 1.0,
) -> np.ndarray:
    """Compute Raju-Netrapalli regularized lower incomplete gamma accuracy."""
    c_arr = np.asarray(c, dtype=np.float64)
    if np.any(~np.isfinite(c_arr)) or np.any(c_arr <= 0):
        raise ValueError("Complexity c must be finite and strictly positive.")
    if not (np.isfinite(r) and np.isfinite(q) and np.isfinite(alpha_exp)):
        raise ValueError("Parameters r, q, and alpha_exp must be finite.")
    if r <= 0 or q <= 0 or alpha_exp <= 0:
        raise ValueError("Parameters r, q, and alpha_exp must be strictly positive.")
    a_param = 0.5 * q
    x_param = q / (2.0 * r * np.power(c_arr, 2.0 * alpha_exp))
    return special.gammainc(a_param, x_param)


def threshold_complexity_c50(r: float, q: float, alpha_exp: float = 1.0) -> float:
    """Exact complexity c_50 where incomplete_gamma_accuracy == 0.5."""
    if r <= 0 or q <= 0 or alpha_exp <= 0:
        raise ValueError("Parameters r, q, and alpha_exp must be strictly positive.")
    x_50 = float(special.gammaincinv(0.5 * q, 0.5))
    return float((q / (2.0 * r * x_50)) ** (1.0 / (2.0 * alpha_exp)))


def _validate_counts(
    c: Sequence[float] | np.ndarray,
    k_correct: Sequence[float] | np.ndarray,
    n_total: Sequence[float] | np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    c_arr = np.asarray(c, dtype=np.float64)
    k_arr = np.asarray(k_correct, dtype=np.float64)
    n_arr = np.asarray(n_total, dtype=np.float64)
    if not (c_arr.shape == k_arr.shape == n_arr.shape) or c_arr.ndim != 1 or len(c_arr) == 0:
        raise ValueError("c, k_correct, and n_total must be non-empty 1D arrays of equal shape.")
    if not (np.all(np.isfinite(c_arr)) and np.all(np.isfinite(k_arr)) and np.all(np.isfinite(n_arr))):
        raise ValueError("Inputs c, k_correct, and n_total must be finite.")
    if np.any(c_arr <= 0) or np.any(n_arr <= 0):
        raise ValueError("c and n_total must be strictly positive.")
    if np.any(k_arr < 0) or np.any(k_arr > n_arr):
        raise ValueError("k_correct must satisfy 0 <= k_correct <= n_total.")
    return c_arr, k_arr, n_arr


def _check_at_boundary(x: np.ndarray, bounds: Sequence[tuple[float, float]]) -> bool:
    for val, (lo, hi) in zip(x, bounds):
        if abs(float(val) - lo) <= _BOUND_TOL or abs(float(val) - hi) <= _BOUND_TOL:
            return True
    return False


def _binomial_nll(k: np.ndarray, n: np.ndarray, p: np.ndarray) -> float:
    p_clip = np.clip(p, _EPS, 1.0 - _EPS)
    return float(-np.sum(k * np.log(p_clip) + (n - k) * np.log(1.0 - p_clip)))


def _binomial_deviance(k: np.ndarray, n: np.ndarray, p: np.ndarray) -> float:
    p_clip = np.clip(p, _EPS, 1.0 - _EPS)
    p_emp = np.clip(k / n, _EPS, 1.0 - _EPS)
    term1 = np.where(k > 0, k * np.log(p_emp / p_clip), 0.0)
    term2 = np.where(n - k > 0, (n - k) * np.log((1.0 - p_emp) / (1.0 - p_clip)), 0.0)
    return float(2.0 * np.sum(term1 + term2))


def _r2_and_rmse(y_true: np.ndarray, y_pred: np.ndarray) -> tuple[float, float]:
    ss_res = float(np.sum((y_true - y_pred) ** 2))
    ss_tot = float(np.sum((y_true - np.mean(y_true)) ** 2))
    r2 = 1.0 - (ss_res / ss_tot) if ss_tot > 0 else float("nan")
    rmse = float(np.sqrt(np.mean((y_true - y_pred) ** 2)))
    return r2, rmse


def _fit_exp_baseline(c: np.ndarray, k: np.ndarray, n: np.ndarray) -> dict[str, float]:
    y_emp = k / n

    def obj(log_lam: np.ndarray) -> float:
        lam = float(np.exp(log_lam[0]))
        p = np.exp(-lam * c)
        return _binomial_nll(k, n, p)

    res = optimize.minimize(obj, x0=np.array([-2.0]), bounds=[(-20.0, 5.0)], method="L-BFGS-B")
    lam = float(np.exp(res.x[0]))
    p = np.exp(-lam * c)
    nll = _binomial_nll(k, n, p)
    dev = _binomial_deviance(k, n, p)
    r2, _ = _r2_and_rmse(y_emp, p)
    aic = 2.0 * 1 - 2.0 * (-nll)
    return {
        "lambda_param": lam,
        "log_likelihood": -nll,
        "deviance": dev,
        "aic": aic,
        "r2": r2,
        "n_params": 1.0,
        "converged": float(bool(res.success)),
    }


def _fit_linear_baseline(c: np.ndarray, k: np.ndarray, n: np.ndarray) -> dict[str, float]:
    y_emp = k / n
    if np.ptp(c) > 0 and len(c) >= 2:
        slope_init, intercept_init = np.polyfit(c, y_emp, 1)
    else:
        slope_init, intercept_init = -0.01, float(np.mean(y_emp))

    def obj(params: np.ndarray) -> float:
        b0, b1 = params
        p = np.clip(b0 - b1 * c, _EPS, 1.0 - _EPS)
        return _binomial_nll(k, n, p)

    res = optimize.minimize(
        obj,
        x0=np.array([np.clip(intercept_init, 0.05, 1.5), max(1e-4, -slope_init)]),
        bounds=[(0.0, 2.0), (0.0, 2.0)],
        method="L-BFGS-B",
    )
    b0, b1 = float(res.x[0]), float(res.x[1])
    p = np.clip(b0 - b1 * c, 0.0, 1.0)
    nll = _binomial_nll(k, n, p)
    dev = _binomial_deviance(k, n, p)
    r2, _ = _r2_and_rmse(y_emp, p)
    aic = 2.0 * 2 - 2.0 * (-nll)
    return {
        "intercept": b0,
        "slope": b1,
        "log_likelihood": -nll,
        "deviance": dev,
        "aic": aic,
        "r2": r2,
        "n_params": 2.0,
        "converged": float(bool(res.success)),
    }


def fit_incomplete_gamma(
    c: Sequence[float] | np.ndarray,
    k_correct: Sequence[float] | np.ndarray,
    n_total: Sequence[float] | np.ndarray,
    fit_alpha: bool = False,
    fixed_alpha: float = 1.0,
    method: str = "mle",
) -> GammaFitResult:
    """Fit the incomplete-gamma threshold curve to binomial accuracy counts."""
    c_arr, k_arr, n_arr = _validate_counts(c, k_correct, n_total)
    y_emp = k_arr / n_arr
    c_mid = float(np.median(c_arr))
    log_r_guess = float(np.log(max(1e-8, 0.5 / (c_mid ** (2.0 * fixed_alpha)))))

    bounds = [_LOG_R_BOUNDS, _LOG_Q_BOUNDS]
    if fit_alpha:
        bounds.append(_LOG_ALPHA_BOUNDS)

    if method == "mle":
        def obj(theta: np.ndarray) -> float:
            r = float(np.exp(theta[0]))
            q = float(np.exp(theta[1]))
            alpha = float(np.exp(theta[2])) if fit_alpha else fixed_alpha
            p = incomplete_gamma_accuracy(c_arr, r, q, alpha)
            return _binomial_nll(k_arr, n_arr, p)

        best_res = None
        for log_q_init in (0.5, 1.5, 2.5, 3.5):
            for delta_r in (-1.5, 0.0, 1.5):
                x0 = [np.clip(log_r_guess + delta_r, -24.0, 9.0), log_q_init]
                if fit_alpha:
                    x0.append(np.log(fixed_alpha))
                res = optimize.minimize(obj, x0=np.array(x0), bounds=bounds, method="L-BFGS-B")
                if best_res is None or (res.fun < best_res.fun and (res.success or not best_res.success)):
                    best_res = res

        assert best_res is not None
        r_hat = float(np.exp(best_res.x[0]))
        q_hat = float(np.exp(best_res.x[1]))
        alpha_hat = float(np.exp(best_res.x[2])) if fit_alpha else float(fixed_alpha)
        converged = bool(best_res.success)
        at_boundary = _check_at_boundary(best_res.x, bounds)
    elif method == "nls":
        def nls_fn(c_in: np.ndarray, log_r: float, log_q: float, *rest: float) -> np.ndarray:
            alpha = float(np.exp(rest[0])) if fit_alpha else fixed_alpha
            return incomplete_gamma_accuracy(c_in, float(np.exp(log_r)), float(np.exp(log_q)), alpha)

        p0 = [log_r_guess, 2.0] + ([np.log(fixed_alpha)] if fit_alpha else [])
        lb = [_LOG_R_BOUNDS[0], _LOG_Q_BOUNDS[0]] + ([_LOG_ALPHA_BOUNDS[0]] if fit_alpha else [])
        ub = [_LOG_R_BOUNDS[1], _LOG_Q_BOUNDS[1]] + ([_LOG_ALPHA_BOUNDS[1]] if fit_alpha else [])
        popt, _ = optimize.curve_fit(nls_fn, c_arr, y_emp, p0=p0, bounds=(lb, ub), maxfev=10000)
        r_hat = float(np.exp(popt[0]))
        q_hat = float(np.exp(popt[1]))
        alpha_hat = float(np.exp(popt[2])) if fit_alpha else float(fixed_alpha)
        converged = True
        at_boundary = _check_at_boundary(popt, bounds)
    else:
        raise ValueError(f"Unknown method: {method!r}. Expected 'mle' or 'nls'.")

    p_hat = incomplete_gamma_accuracy(c_arr, r_hat, q_hat, alpha_hat)
    nll = _binomial_nll(k_arr, n_arr, p_hat)
    dev = _binomial_deviance(k_arr, n_arr, p_hat)
    r2, rmse = _r2_and_rmse(y_emp, p_hat)
    n_params = 3 if fit_alpha else 2
    total_trials = int(np.sum(n_arr))
    aic = 2.0 * n_params - 2.0 * (-nll)
    bic = n_params * float(np.log(max(1, total_trials))) - 2.0 * (-nll)
    c_50 = threshold_complexity_c50(r_hat, q_hat, alpha_hat)
    c50_in_range = bool(float(np.min(c_arr)) <= c_50 <= float(np.max(c_arr)))

    exp_base = _fit_exp_baseline(c_arr, k_arr, n_arr)
    lin_base = _fit_linear_baseline(c_arr, k_arr, n_arr)

    return GammaFitResult(
        r=r_hat,
        q=q_hat,
        alpha_exp=alpha_hat,
        c_50=c_50,
        c50_in_range=c50_in_range,
        log_likelihood=-nll,
        deviance=dev,
        aic=aic,
        bic=bic,
        r2=r2,
        rmse=rmse,
        n_obs=len(c_arr),
        n_params=n_params,
        converged=converged,
        at_boundary=at_boundary,
        exp_baseline=exp_base,
        linear_baseline=lin_base,
        delta_aic_vs_exp=exp_base["aic"] - aic,
        delta_aic_vs_lin=lin_base["aic"] - aic,
    )


def _fit_logistic_logc_surface(
    arrays: Sequence[tuple[str, np.ndarray, np.ndarray, np.ndarray]],
) -> float:
    """Shared-slope logistic in log(c) surface (m+1 params), returns AIC."""
    m = len(arrays)
    log_c_mid = float(np.median(np.concatenate([np.log(c_a) for _, c_a, _, _ in arrays])))
    x0 = np.array([1.0] + [log_c_mid] * m)
    bounds = [(-3.0, 5.0)] + [(-5.0, 10.0)] * m

    def obj(theta: np.ndarray) -> float:
        beta = float(np.exp(theta[0]))
        total_nll = 0.0
        for idx, (_, c_a, k_a, n_a) in enumerate(arrays):
            mu = float(theta[1 + idx])
            z = np.clip(beta * (np.log(c_a) - mu), -60.0, 60.0)
            p = 1.0 / (1.0 + np.exp(z))
            total_nll += _binomial_nll(k_a, n_a, p)
        return total_nll

    res = optimize.minimize(obj, x0=x0, bounds=bounds, method="L-BFGS-B")
    return float(2.0 * (1 + m) + 2.0 * res.fun)


def _fit_weibull_surface(
    arrays: Sequence[tuple[str, np.ndarray, np.ndarray, np.ndarray]],
) -> float:
    """Shared-shape Weibull survival surface (m+1 params), returns AIC."""
    m = len(arrays)
    log_c_mid = float(np.median(np.concatenate([np.log(c_a) for _, c_a, _, _ in arrays])))
    x0 = np.array([0.7] + [log_c_mid] * m)
    bounds = [(-3.0, 4.0)] + [(-5.0, 10.0)] * m

    def obj(theta: np.ndarray) -> float:
        k_shape = float(np.exp(theta[0]))
        total_nll = 0.0
        for idx, (_, c_a, k_a, n_a) in enumerate(arrays):
            lam = float(np.exp(theta[1 + idx]))
            p = np.exp(-np.power(np.clip(c_a / lam, 1e-12, 1e6), k_shape))
            total_nll += _binomial_nll(k_a, n_a, p)
        return total_nll

    res = optimize.minimize(obj, x0=x0, bounds=bounds, method="L-BFGS-B")
    return float(2.0 * (1 + m) + 2.0 * res.fun)


def fit_gamma_surface(
    c_by_arm: Mapping[str, Sequence[float] | np.ndarray],
    k_by_arm: Mapping[str, Sequence[float] | np.ndarray],
    n_by_arm: Mapping[str, Sequence[float] | np.ndarray],
    fit_alpha: bool = False,
    fixed_alpha: float = 1.0,
) -> SurfaceFitResult:
    """Jointly fit shared (q, alpha_exp) and arm-specific r(eta) across multiple arms."""
    arms = list(c_by_arm.keys())
    if not arms:
        raise ValueError("c_by_arm must be non-empty.")

    init_r: list[float] = []
    init_q: list[float] = []
    arrays: list[tuple[str, np.ndarray, np.ndarray, np.ndarray]] = []
    relaxed_aic_sum = 0.0
    exp_aic_sum = 0.0
    lin_aic_sum = 0.0
    relaxed_all_converged = True
    baselines_all_converged = True

    for arm in arms:
        c_a, k_a, n_a = _validate_counts(c_by_arm[arm], k_by_arm[arm], n_by_arm[arm])
        arrays.append((arm, c_a, k_a, n_a))
        single_fixed = fit_incomplete_gamma(c_a, k_a, n_a, fit_alpha=False, fixed_alpha=fixed_alpha)
        init_r.append(np.log(single_fixed.r))
        init_q.append(np.log(single_fixed.q))
        exp_aic_sum += single_fixed.exp_baseline["aic"]
        lin_aic_sum += single_fixed.linear_baseline["aic"]
        baselines_all_converged = (
            baselines_all_converged
            and bool(single_fixed.exp_baseline.get("converged", 0.0))
            and bool(single_fixed.linear_baseline.get("converged", 0.0))
        )
        if fit_alpha:
            single_free = fit_incomplete_gamma(c_a, k_a, n_a, fit_alpha=True, fixed_alpha=fixed_alpha)
            relaxed_aic_sum += single_free.aic
            relaxed_all_converged = relaxed_all_converged and single_free.converged
        else:
            relaxed_aic_sum += single_fixed.aic
            relaxed_all_converged = relaxed_all_converged and single_fixed.converged

    q_init = float(np.median(init_q))
    bounds = [_LOG_Q_BOUNDS] + ([_LOG_ALPHA_BOUNDS] if fit_alpha else []) + [_LOG_R_BOUNDS] * len(arms)
    r_offset = 2 if fit_alpha else 1

    def obj(theta: np.ndarray) -> float:
        q = float(np.exp(theta[0]))
        alpha = float(np.exp(theta[1])) if fit_alpha else fixed_alpha
        total_nll = 0.0
        for idx, (_, c_a, k_a, n_a) in enumerate(arrays):
            r_a = float(np.exp(theta[r_offset + idx]))
            p_a = incomplete_gamma_accuracy(c_a, r_a, q, alpha)
            total_nll += _binomial_nll(k_a, n_a, p_a)
        return total_nll

    if fit_alpha:
        c_mid = float(np.median(np.concatenate([c_a for _, c_a, _, _ in arrays])))
        alpha_starts = sorted({0.25, 0.5, float(fixed_alpha), 1.5})
        res = None
        for a0 in alpha_starts:
            r_scaled = [
                float(np.clip(lr + 2.0 * (fixed_alpha - a0) * np.log(max(1.0, c_mid)), _LOG_R_BOUNDS[0] + 0.5, _LOG_R_BOUNDS[1] - 0.5))
                for lr in init_r
            ]
            x0 = [q_init, float(np.log(a0))] + r_scaled
            cand = optimize.minimize(obj, x0=np.array(x0), bounds=bounds, method="L-BFGS-B")
            if res is None or (cand.fun < res.fun and (cand.success or not res.success)):
                res = cand
        assert res is not None
    else:
        x0 = [q_init] + init_r
        res = optimize.minimize(obj, x0=np.array(x0), bounds=bounds, method="L-BFGS-B")
    q_hat = float(np.exp(res.x[0]))
    alpha_hat = float(np.exp(res.x[1])) if fit_alpha else float(fixed_alpha)
    converged = bool(res.success)
    at_boundary = _check_at_boundary(res.x, bounds)

    r_by_arm: dict[str, float] = {}
    c50_by_arm: dict[str, float] = {}
    c50_in_range_by_arm: dict[str, bool] = {}
    per_arm_r2: dict[str, float] = {}
    non_identifiable_arms: list[str] = []
    all_y: list[np.ndarray] = []
    all_p: list[np.ndarray] = []
    total_nll = 0.0
    total_dev = 0.0
    total_trials = 0

    for idx, (arm, c_a, k_a, n_a) in enumerate(arrays):
        r_a = float(np.exp(res.x[r_offset + idx]))
        p_a = incomplete_gamma_accuracy(c_a, r_a, q_hat, alpha_hat)
        r_by_arm[arm] = r_a
        c50 = threshold_complexity_c50(r_a, q_hat, alpha_hat)
        c50_by_arm[arm] = c50
        c50_in_range_by_arm[arm] = bool(float(np.min(c_a)) <= c50 <= float(np.max(c_a)))
        y_a = k_a / n_a
        per_arm_r2[arm] = _r2_and_rmse(y_a, p_a)[0]
        if bool(np.all(k_a == n_a)) or bool(np.all(k_a == 0)):
            non_identifiable_arms.append(arm)
        all_y.append(y_a)
        all_p.append(p_a)
        total_nll += _binomial_nll(k_a, n_a, p_a)
        total_dev += _binomial_deviance(k_a, n_a, p_a)
        total_trials += int(np.sum(n_a))

    n_params = r_offset + len(arms)
    aic = 2.0 * n_params - 2.0 * (-total_nll)
    bic = n_params * float(np.log(max(1, total_trials))) - 2.0 * (-total_nll)
    overall_r2, _ = _r2_and_rmse(np.concatenate(all_y), np.concatenate(all_p))
    logistic_aic = _fit_logistic_logc_surface(arrays)
    weibull_aic = _fit_weibull_surface(arrays)

    return SurfaceFitResult(
        q=q_hat,
        alpha_exp=alpha_hat,
        r_by_arm=r_by_arm,
        c50_by_arm=c50_by_arm,
        c50_in_range_by_arm=c50_in_range_by_arm,
        log_likelihood=-total_nll,
        deviance=total_dev,
        aic=aic,
        bic=bic,
        r2=overall_r2,
        converged=converged,
        at_boundary=at_boundary,
        per_arm_r2=per_arm_r2,
        non_identifiable_arms=non_identifiable_arms,
        relaxed_q_aic=relaxed_aic_sum if not fit_alpha else float("nan"),
        delta_aic_shared_vs_relaxed_q=(relaxed_aic_sum - aic) if not fit_alpha else float("nan"),
        relaxed_q_and_alpha_aic=relaxed_aic_sum if fit_alpha else float("nan"),
        relaxed_all_converged=relaxed_all_converged,
        baselines_all_converged=baselines_all_converged,
        surface_exp_aic=exp_aic_sum,
        surface_lin_aic=lin_aic_sum,
        surface_logistic_aic=logistic_aic,
        surface_weibull_aic=weibull_aic,
        delta_aic_vs_exp=exp_aic_sum - aic,
        delta_aic_vs_lin=lin_aic_sum - aic,
        delta_aic_vs_logistic=logistic_aic - aic,
        delta_aic_vs_weibull=weibull_aic - aic,
    )


def cluster_bootstrap_gamma(
    c_items: Sequence[float] | np.ndarray,
    correct_items: Sequence[int | float] | np.ndarray,
    cluster_ids: Sequence[Any] | np.ndarray,
    n_boot: int = 200,
    seed: int = 42,
    fit_alpha: bool = False,
    fixed_alpha: float = 1.0,
) -> dict[str, tuple[float, float]]:
    """Cluster-bootstrap 95% CIs for (r, q, alpha_exp, c_50) resampling item clusters."""
    c_arr = np.asarray(c_items, dtype=np.float64)
    y_arr = np.asarray(correct_items, dtype=np.float64)
    cl_arr = np.asarray(cluster_ids)
    unique_clusters = np.unique(cl_arr)
    unique_c = np.sort(np.unique(c_arr))

    cluster_slices: list[tuple[np.ndarray, np.ndarray]] = []
    for cid in unique_clusters:
        mask = cl_arr == cid
        cluster_slices.append((c_arr[mask], y_arr[mask]))

    rng = np.random.default_rng(seed)
    r_samples: list[float] = []
    q_samples: list[float] = []
    alpha_samples: list[float] = []
    c50_samples: list[float] = []

    n_clusters = len(cluster_slices)
    for _ in range(n_boot):
        chosen = rng.integers(0, n_clusters, size=n_clusters)
        boot_c = np.concatenate([cluster_slices[i][0] for i in chosen])
        boot_y = np.concatenate([cluster_slices[i][1] for i in chosen])

        k_agg, n_agg, c_agg = [], [], []
        for c_val in unique_c:
            m = boot_c == c_val
            if np.any(m):
                c_agg.append(c_val)
                k_agg.append(float(np.sum(boot_y[m])))
                n_agg.append(float(np.sum(m)))

        fit = fit_incomplete_gamma(
            c_agg, k_agg, n_agg, fit_alpha=fit_alpha, fixed_alpha=fixed_alpha
        )
        r_samples.append(fit.r)
        q_samples.append(fit.q)
        alpha_samples.append(fit.alpha_exp)
        c50_samples.append(fit.c_50)

    def _ci(vals: list[float]) -> tuple[float, float]:
        lo, hi = np.percentile(vals, [2.5, 97.5])
        return (float(lo), float(hi))

    return {
        "r": _ci(r_samples),
        "q": _ci(q_samples),
        "alpha_exp": _ci(alpha_samples),
        "c_50": _ci(c50_samples),
    }


def stratified_surface_bootstrap(
    records: Sequence[Mapping[str, Any]],
    etas: Sequence[float],
    n_boot: int = 200,
    seed: int = 42,
    fit_alpha: bool = False,
    fixed_alpha: float = 1.0,
) -> dict[str, Any]:
    """Stratified cluster bootstrap of the full multi-arm surface.

    Resamples item clusters `(complexity, item_idx)` with replacement within each
    complexity stratum `c`, preserving all paired `(k_idx, arm, eta)` trials for
    each sampled item. Reports 95% CIs for `q`, `alpha_exp`, `r_by_arm`, `c50_by_arm`,
    and paired `burst - iid_matched` contrasts for each `eta`.
    """
    if n_boot < 1:
        raise ValueError("n_boot must be >= 1.")

    # Group records by complexity -> item_idx -> list[(arm_key, correct)]
    by_c_item: dict[float, dict[int, list[tuple[str, int]]]] = {}
    arm_keys_set: set[str] = set()
    for rec in records:
        c_val = float(rec["complexity"])
        item_idx = int(rec["item_idx"])
        arm_key = str(rec["arm_key"])
        correct = int(rec["correct"])
        arm_keys_set.add(arm_key)
        by_c_item.setdefault(c_val, {}).setdefault(item_idx, []).append((arm_key, correct))

    sorted_c = sorted(by_c_item.keys())
    arm_keys = sorted(arm_keys_set)
    # Build dense per-stratum arrays for fast resampling:
    # stratum_items[c_idx] = list of dicts {arm_key: (k_sum, n_count)}
    stratum_items: list[list[dict[str, tuple[int, int]]]] = []
    for c_val in sorted_c:
        items_list: list[dict[str, tuple[int, int]]] = []
        for item_idx in sorted(by_c_item[c_val].keys()):
            agg: dict[str, list[int]] = {}
            for ak, corr in by_c_item[c_val][item_idx]:
                pair = agg.setdefault(ak, [0, 0])
                pair[0] += corr
                pair[1] += 1
            items_list.append({ak: (v[0], v[1]) for ak, v in agg.items()})
        stratum_items.append(items_list)

    rng = np.random.default_rng(seed)
    q_samples: list[float] = []
    alpha_samples: list[float] = []
    r_samples: dict[str, list[float]] = {ak: [] for ak in arm_keys}
    c50_samples: dict[str, list[float]] = {ak: [] for ak in arm_keys}
    delta_r_samples: dict[str, list[float]] = {f"{eta:.2f}": [] for eta in etas}
    delta_c50_samples: dict[str, list[float]] = {f"{eta:.2f}": [] for eta in etas}

    n_boot_converged = 0
    n_boot_at_boundary = 0
    n_boot_failed = 0

    for _ in range(n_boot):
        c_by_arm: dict[str, list[float]] = {ak: [] for ak in arm_keys}
        k_by_arm: dict[str, list[float]] = {ak: [] for ak in arm_keys}
        n_by_arm: dict[str, list[float]] = {ak: [] for ak in arm_keys}

        for c_val, items_list in zip(sorted_c, stratum_items):
            n_items_c = len(items_list)
            chosen_idx = rng.integers(0, n_items_c, size=n_items_c)
            k_sum_c: dict[str, int] = {ak: 0 for ak in arm_keys}
            n_sum_c: dict[str, int] = {ak: 0 for ak in arm_keys}
            for idx in chosen_idx:
                for ak, (ks, ns) in items_list[int(idx)].items():
                    k_sum_c[ak] += ks
                    n_sum_c[ak] += ns
            for ak in arm_keys:
                if n_sum_c[ak] > 0:
                    c_by_arm[ak].append(c_val)
                    k_by_arm[ak].append(float(k_sum_c[ak]))
                    n_by_arm[ak].append(float(n_sum_c[ak]))

        try:
            sfit = fit_gamma_surface(
                c_by_arm, k_by_arm, n_by_arm, fit_alpha=fit_alpha, fixed_alpha=fixed_alpha
            )
        except Exception:
            n_boot_failed += 1
            continue

        finite_ok = (
            math.isfinite(sfit.q)
            and math.isfinite(sfit.alpha_exp)
            and all(math.isfinite(v) for v in sfit.r_by_arm.values())
            and all(math.isfinite(v) for v in sfit.c50_by_arm.values())
        )
        if not sfit.converged or not finite_ok:
            n_boot_failed += 1
            continue

        n_boot_converged += 1
        if sfit.at_boundary:
            n_boot_at_boundary += 1

        q_samples.append(sfit.q)
        alpha_samples.append(sfit.alpha_exp)
        for ak in arm_keys:
            r_samples[ak].append(sfit.r_by_arm[ak])
            c50_samples[ak].append(sfit.c50_by_arm[ak])
        for eta in etas:
            ek = f"{eta:.2f}"
            bk = f"burst_eta_{ek}"
            ik = f"iid_matched_eta_{ek}"
            if bk in sfit.r_by_arm and ik in sfit.r_by_arm:
                delta_r_samples[ek].append(sfit.r_by_arm[bk] - sfit.r_by_arm[ik])
                delta_c50_samples[ek].append(sfit.c50_by_arm[bk] - sfit.c50_by_arm[ik])

    def _ci(vals: list[float]) -> list[float]:
        if not vals:
            return [math.nan, math.nan]
        lo, hi = np.percentile(vals, [2.5, 97.5])
        return [float(lo), float(hi)]

    r_ci95_by_arm = {ak: _ci(r_samples[ak]) for ak in arm_keys}
    c50_ci95_by_arm = {ak: _ci(c50_samples[ak]) for ak in arm_keys}
    zero_width_arms = [
        ak
        for ak in arm_keys
        if math.isfinite(r_ci95_by_arm[ak][0])
        and (r_ci95_by_arm[ak][1] - r_ci95_by_arm[ak][0] <= 1e-15)
    ]
    ci_valid = (n_boot_failed == 0) and (n_boot_converged == n_boot) and (n_boot_at_boundary == 0)
    return {
        "n_boot": n_boot,
        "n_boot_converged": n_boot_converged,
        "n_boot_at_boundary": n_boot_at_boundary,
        "n_boot_failed": n_boot_failed,
        "ci_valid": ci_valid,
        "zero_width_ci_arms": zero_width_arms,
        "q_ci95": _ci(q_samples),
        "alpha_exp_ci95": _ci(alpha_samples),
        "r_ci95_by_arm": r_ci95_by_arm,
        "c50_ci95_by_arm": c50_ci95_by_arm,
        "burst_minus_iid_r_ci95": {ek: _ci(v) for ek, v in delta_r_samples.items() if v},
        "burst_minus_iid_c50_ci95": {ek: _ci(v) for ek, v in delta_c50_samples.items() if v},
    }


def leave_one_level_out_predictive_check(
    c_by_arm: Mapping[str, Sequence[float] | np.ndarray],
    k_by_arm: Mapping[str, Sequence[float] | np.ndarray],
    n_by_arm: Mapping[str, Sequence[float] | np.ndarray],
    fit_alpha: bool = False,
    fixed_alpha: float = 1.0,
) -> dict[str, Any]:
    """Held-out complexity (leave-one-c-out) predictive RMSE check (protocol C3).

    Unweighted across (arm, c) cells. Evaluates convergence/finiteness on every
    fold and separates interior folds from endpoint extrapolation folds.
    """
    arms = list(c_by_arm.keys())
    if not arms:
        raise ValueError("c_by_arm must be non-empty.")

    all_levels = sorted({float(x) for arm in arms for x in c_by_arm[arm]})
    if len(all_levels) < 3:
        return {
            "n_folds_evaluated": 0,
            "n_folds_converged": 0,
            "heldout_gamma_rmse": float("nan"),
            "heldout_exp_rmse": float("nan"),
            "gamma_beats_exp": False,
            "interior_folds_evaluated": 0,
            "interior_gamma_rmse": float("nan"),
            "interior_exp_rmse": float("nan"),
            "interior_gamma_beats_exp": False,
        }

    c_min, c_max = all_levels[0], all_levels[-1]
    gamma_sq_errs: list[float] = []
    exp_sq_errs: list[float] = []
    int_gamma_sq_errs: list[float] = []
    int_exp_sq_errs: list[float] = []
    n_folds_evaluated = 0
    n_folds_converged = 0

    for c_hold in all_levels:
        c_tr, k_tr, n_tr = {}, {}, {}
        eval_targets: list[tuple[str, float, float]] = []
        for arm in arms:
            c_a = np.asarray(c_by_arm[arm], dtype=np.float64)
            k_a = np.asarray(k_by_arm[arm], dtype=np.float64)
            n_a = np.asarray(n_by_arm[arm], dtype=np.float64)
            mask_hold = c_a == c_hold
            mask_tr = ~mask_hold
            if np.sum(mask_tr) >= 2:
                c_tr[arm] = c_a[mask_tr]
                k_tr[arm] = k_a[mask_tr]
                n_tr[arm] = n_a[mask_tr]
            if np.any(mask_hold):
                y_hold = float(np.sum(k_a[mask_hold]) / np.sum(n_a[mask_hold]))
                eval_targets.append((arm, c_hold, y_hold))

        if len(c_tr) < len(arms) or not eval_targets:
            continue

        n_folds_evaluated += 1
        sfit = fit_gamma_surface(c_tr, k_tr, n_tr, fit_alpha=fit_alpha, fixed_alpha=fixed_alpha)
        exp_fits = {
            arm: _fit_exp_baseline(c_tr[arm], k_tr[arm], n_tr[arm])
            for arm in arms
        }
        fold_ok = (
            sfit.converged
            and not sfit.at_boundary
            and all(bool(ef.get("converged", 0.0)) for ef in exp_fits.values())
        )
        if not fold_ok:
            continue

        fold_g: list[float] = []
        fold_e: list[float] = []
        for arm, c_val, y_hold in eval_targets:
            p_gamma = float(
                incomplete_gamma_accuracy(
                    c_val, sfit.r_by_arm[arm], sfit.q, sfit.alpha_exp
                )
            )
            p_exp = float(np.exp(-exp_fits[arm]["lambda_param"] * c_val))
            if not (math.isfinite(p_gamma) and math.isfinite(p_exp)):
                fold_ok = False
                break
            fold_g.append((y_hold - p_gamma) ** 2)
            fold_e.append((y_hold - p_exp) ** 2)

        if not fold_ok:
            continue

        n_folds_converged += 1
        gamma_sq_errs.extend(fold_g)
        exp_sq_errs.extend(fold_e)
        if c_min < c_hold < c_max:
            int_gamma_sq_errs.extend(fold_g)
            int_exp_sq_errs.extend(fold_e)

    g_rmse = float(np.sqrt(np.mean(gamma_sq_errs))) if gamma_sq_errs else float("nan")
    e_rmse = float(np.sqrt(np.mean(exp_sq_errs))) if exp_sq_errs else float("nan")
    ig_rmse = float(np.sqrt(np.mean(int_gamma_sq_errs))) if int_gamma_sq_errs else float("nan")
    ie_rmse = float(np.sqrt(np.mean(int_exp_sq_errs))) if int_exp_sq_errs else float("nan")
    return {
        "n_folds_evaluated": n_folds_evaluated,
        "n_folds_converged": n_folds_converged,
        "heldout_gamma_rmse": g_rmse,
        "heldout_exp_rmse": e_rmse,
        "gamma_beats_exp": bool(math.isfinite(g_rmse) and math.isfinite(e_rmse) and g_rmse < e_rmse),
        "interior_folds_evaluated": len(int_gamma_sq_errs) // max(1, len(arms)) if int_gamma_sq_errs else 0,
        "interior_gamma_rmse": ig_rmse,
        "interior_exp_rmse": ie_rmse,
        "interior_gamma_beats_exp": bool(
            math.isfinite(ig_rmse) and math.isfinite(ie_rmse) and ig_rmse < ie_rmse
        ),
    }
