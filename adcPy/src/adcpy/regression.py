"""Ridge regression and the variable-projection residual (mirrors ``regression.R``)."""
from __future__ import annotations

from dataclasses import dataclass
import warnings

import numpy as np
from scipy.optimize import nnls

from .design import design_matrix
from .validation import check_flag, check_scalar


@dataclass
class RidgeResult:
    intercept: float
    coefficients: np.ndarray


def ridge(y, X, alpha: float = 0.01, intercept: bool = True, nonnegative: bool = True) -> RidgeResult:
    """Ridge regression via an augmented least-squares problem.

    The penalty ``alpha`` applies to the coefficients only (never the intercept, which is
    handled by centering). With ``nonnegative=True`` the augmented problem is solved with
    non-negative least squares (Lawson-Hanson, as in R's ``nnls``).
    """
    check_scalar(alpha, "alpha")
    check_flag(intercept, "intercept")
    check_flag(nonnegative, "nonnegative")
    X = np.asarray(X)
    if X.ndim != 2 or not np.issubdtype(X.dtype, np.number) or X.shape[1] == 0 or not np.all(np.isfinite(X)):
        raise ValueError("`X` must be a finite numeric matrix with at least one column.")
    y = np.asarray(y)
    if y.ndim != 1 or not np.issubdtype(y.dtype, np.number) or not np.all(np.isfinite(y)) or y.size != X.shape[0]:
        raise ValueError("`y` must be a finite numeric vector with length `nrow(X)`.")
    X = X.astype(float)
    y = y.astype(float)

    # A constant column is collinear with the intercept. Without an intercept it is a valid
    # regressor, and only an all-zero column is uninformative.
    if intercept:
        keep = X.max(axis=0) > X.min(axis=0)
        dropped = "Constant"
    else:
        keep = np.any(X != 0, axis=0)
        dropped = "All-zero"
    if not np.all(keep):
        idx = ", ".join(str(i + 1) for i in np.flatnonzero(~keep))
        warnings.warn(
            f"{dropped} columns {idx} in `X` were dropped; their coefficients are set to 0.",
            RuntimeWarning,
            stacklevel=2,
        )
    X_fit = X[:, keep]
    n_fit = X_fit.shape[1]

    y_mean = x_mean = None
    if intercept:
        x_mean = X_fit.mean(axis=0)
        y_mean = float(y.mean())
        X_fit = X_fit - x_mean
        y = y - y_mean

    coefficients = np.zeros(X.shape[1])
    if n_fit > 0:
        X_ext = np.vstack([X_fit, np.sqrt(alpha) * np.eye(n_fit)])
        y_ext = np.concatenate([y, np.zeros(n_fit)])
        if nonnegative:
            try:
                sol, _ = nnls(X_ext, y_ext)
            except RuntimeError as exc:
                raise RuntimeError(f"`nnls` did not converge: {exc}") from exc
        else:
            # The ridge rows make X_ext full column rank, so this equals R's qr.coef().
            sol = np.linalg.lstsq(X_ext, y_ext, rcond=None)[0]
        coefficients[keep] = sol

    intercept_value = 0.0
    if intercept:
        intercept_value = y_mean - float(np.sum(x_mean * coefficients[keep]))
    return RidgeResult(intercept_value, coefficients)


def varpro(
    pars,
    x,
    y,
    family: str = "adc",
    unit_area: bool = True,
    alpha: float = 0.01,
    intercept: bool = True,
    nonnegative: bool = True,
) -> np.ndarray:
    """Variable-projection residual: ``y - intercept - X @ coefficients`` with the linear part profiled out."""
    X = design_matrix(x, pars, family=family, unit_area=unit_area)
    fit = ridge(y, X, alpha=alpha, intercept=intercept, nonnegative=nonnegative)
    return np.asarray(y, dtype=float) - fit.intercept - X @ fit.coefficients
