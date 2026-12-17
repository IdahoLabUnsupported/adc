"""Fit quality metrics equivalent to ``adc_metrics.R``."""
from __future__ import annotations

import warnings

import numpy as np


def _vector(v, name: str) -> np.ndarray:
    a = np.asarray(v)
    if a.ndim != 1 or not np.issubdtype(a.dtype, np.number):
        raise ValueError(f"`{name}` must be a numeric vector (not a matrix, array, or other type).")
    return a


def adc_metrics(y, fitted_values, n_params: int | None = None, edf: float | None = None) -> dict[str, float]:
    """Goodness-of-fit metrics.

    ``n_params`` (if given) is the parameter count used for adjusted R-squared, AIC and BIC;
    otherwise ``edf`` is used. ``edf`` also drives the generalized cross-validation score.
    """
    y = _vector(y, "y")
    if y.size < 2:
        raise ValueError("`y` must be a numeric vector of length >= 2.")
    if not np.all(np.isfinite(y)):
        raise ValueError("`y` must contain only finite, non-missing values.")
    yhat = _vector(fitted_values, "fitted_values")
    if not np.all(np.isfinite(yhat)):
        raise ValueError("`fitted_values` must contain only finite, non-missing values.")
    if y.size != yhat.size:
        raise ValueError("`y` and `fitted_values` must be the same length.")
    y = y.astype(float)
    yhat = yhat.astype(float)
    n = y.size

    if n_params is not None:
        arr = np.asarray(n_params)
        if (
            arr.ndim != 0 or not np.issubdtype(arr.dtype, np.number) or not np.isfinite(float(arr))
            or float(arr) < 0 or float(arr) != round(float(arr))
        ):
            raise ValueError("`n_params` must be NULL or a non-negative integer.")
        n_params = float(arr)
        if n - n_params <= 0:
            raise ValueError(f"`n_params` must be less than `length(y)` ({n}).")
    if edf is None:
        edf = n_params
    else:
        arr = np.asarray(edf)
        if arr.ndim != 0 or not np.issubdtype(arr.dtype, np.number) or not np.isfinite(float(arr)) or not 0 <= float(arr) < n:
            raise ValueError(f"`edf` must be NULL or a number with 0 <= edf < length(y) ({n}).")
        edf = float(arr)

    resid = y - yhat
    ss_res = float(np.sum(resid**2))
    ss_tot = float(np.sum((y - y.mean()) ** 2))
    if ss_tot == 0:
        raise ValueError("`y` is constant (zero variance); R-squared is undefined.")

    mse = ss_res / n
    r2 = 1 - ss_res / ss_tot

    # Parameter count for the information criteria: `n_params` if given, otherwise `edf`.
    k = n_params if n_params is not None else edf
    adj_r2 = aic = bic = np.nan
    if k is not None:
        if mse == 0:
            warnings.warn("`mse` is exactly 0 (a perfect fit); AIC and BIC are -Inf.", RuntimeWarning, stacklevel=2)
        with np.errstate(divide="ignore"):
            log_mse = np.log(mse)
        # `k` counts every estimated parameter, including any intercept.
        adj_r2 = 1 - (1 - r2) * (n - 1) / (n - k)
        aic = n * log_mse + 2 * k
        bic = n * log_mse + k * np.log(n)

    # Generalized cross-validation score on the effective degrees of freedom.
    gcv = np.nan
    if edf is None:
        edf = np.nan
    else:
        gcv = n * ss_res / (n - edf) ** 2

    # Lin's concordance correlation coefficient: ccc = rho * bias_correct, with
    # bias_correct = 2 / (v + 1/v + u^2), v = sd_y / sd_fitted, u = (mean_y - mean_fit) / sqrt(sd_y * sd_fit).
    mean_y, mean_fit = float(y.mean()), float(yhat.mean())
    var_y = float(np.mean((y - mean_y) ** 2))
    var_fit = float(np.mean((yhat - mean_fit) ** 2))
    rho = bias = np.nan
    if var_fit == 0:
        warnings.warn(
            "`fitted_values` is constant (zero variance); the correlation and CCC are undefined and returned as NA.",
            RuntimeWarning, stacklevel=2,
        )
    else:
        rho = float(np.mean((y - mean_y) * (yhat - mean_fit)) / np.sqrt(var_y * var_fit))
        bias = float(
            2 / (np.sqrt(var_y / var_fit) + np.sqrt(var_fit / var_y) + (mean_y - mean_fit) ** 2 / np.sqrt(var_y * var_fit))
        )

    return {
        "mse": float(mse),
        "rmse": float(np.sqrt(mse)),
        "mae": float(np.mean(np.abs(resid))),
        "max_error": float(np.max(np.abs(resid))),
        "rel_error": float(np.sqrt(ss_res / np.sum(y**2))),
        "r.squared": float(r2),
        "adj.r.squared": float(adj_r2),
        "aic": float(aic),
        "bic": float(bic),
        "edf": float(edf),
        "gcv": float(gcv),
        "ccc": float(rho * bias),
        "pearson.rho": float(rho),
        "bias.correct": float(bias),
    }
