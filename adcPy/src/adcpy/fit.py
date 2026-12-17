"""Top-level ADC fitting (mirrors ``adc.R``)."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional
import warnings

import numpy as np
import pandas as pd
from scipy.linalg import qr as scipy_qr
from scipy.optimize import least_squares

from .bounds import ADCBounds, _check_family, adc_bounds, adc_par_names
from .design import design_matrix
from .prepare import ADCScaling, adc_normalize, adc_start, adc_unnormalize
from .regression import ridge, varpro
from .validation import check_flag, check_scalar, check_start, check_steps, check_vector

# Keyword arguments that belong to adc_start() only (everything else in **kwargs goes to adc_bounds()).
_START_KWARGS = ("peak_spacing", "smooth", "leading_threshold")


@dataclass
class ADCFitResult:
    fitted_values: np.ndarray
    intercept: float
    coefficients: pd.DataFrame
    design_matrix: np.ndarray
    edf: float
    start: pd.DataFrame
    normalization: Optional[ADCScaling]
    family: str
    nonlinear_fit: object
    sse: dict

    def as_dict(self) -> dict:
        return {
            "fitted.values": self.fitted_values,
            "intercept": self.intercept,
            "coefficients": self.coefficients,
            "design_matrix": self.design_matrix,
            "edf": self.edf,
            "start": self.start,
            "normalization": self.normalization,
            "family": self.family,
            "nonlinear_fit": self.nonlinear_fit,
            "sse": self.sse,
        }


def adc_term_median(terms, family: str):
    """Median location of each term: ``start + median_lag`` (adc) or ``xmedian`` (emg)."""
    if family == "adc":
        return terms["start"] + terms["median_lag"]
    return terms["xmedian"]


def _quiet(fn, *args, **kwargs):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return fn(*args, **kwargs)


def adc_kaufman_jacobian(
    pars, x, y, family, alpha, intercept, nonnegative, lower, upper, step: float = 1e-5
) -> np.ndarray:
    """Approximate analytic Jacobian of the variable-projection residual (Kaufman's simplification).

    Derivatives of each active curve are taken by central differences, then projected off the
    column space of the active curves (plus the intercept column).
    """
    pars = np.asarray(pars, dtype=float)
    n_par = len(adc_par_names(family))
    term_pars = pars.reshape(-1, n_par)
    X = _quiet(design_matrix, x, pars, family=family, unit_area=True)
    weights = _quiet(ridge, y, X, alpha=alpha, intercept=intercept, nonnegative=nonnegative).coefficients

    jac = np.zeros((len(x), pars.size))
    active = np.flatnonzero(weights != 0)
    if active.size == 0:
        return jac

    basis = X[:, active]
    if intercept:
        basis = np.column_stack([basis, np.ones(len(x))])
    # Orthonormal basis of the column space. Columns are rescaled to unit norm so the rank
    # decision is relative to each column, in the spirit of R's qr(tol = 1e-10).
    norms = np.linalg.norm(basis, axis=0)
    basis = basis[:, norms > 0] / norms[norms > 0]
    q_full, r_full, _ = scipy_qr(basis, mode="economic", pivoting=True)
    diag = np.abs(np.diag(r_full))
    rank = int(np.sum(diag > 1e-10 * diag[0])) if diag.size and diag[0] > 0 else 0
    q = q_full[:, :rank]

    lower = np.asarray(lower, dtype=float).reshape(-1, n_par)
    upper = np.asarray(upper, dtype=float).reshape(-1, n_par)

    def curve(j, m, value):
        shifted = term_pars[j].copy()
        shifted[m] = value
        return _quiet(design_matrix, x, shifted, family=family, unit_area=True)[:, 0]

    for j in active:
        for m in range(n_par):
            h = step * max(abs(term_pars[j, m]), 1.0)
            high = min(term_pars[j, m] + h, upper[j, m])
            low = max(term_pars[j, m] - h, lower[j, m])
            if high <= low:
                continue
            slope = weights[j] * (curve(j, m, high) - curve(j, m, low)) / (high - low)
            jac[:, j * n_par + m] = -(slope - q @ (q.T @ slope))
    return jac


def adc_edf(x, pars, X, weights, bounds: ADCBounds, family, alpha, intercept, step: float = 1e-4) -> float:
    """Effective degrees of freedom: trace of the hat matrix of the augmented, linearized model."""
    x = np.asarray(x, dtype=float)
    n = x.size
    n_par = len(adc_par_names(family))
    pars = np.asarray(pars, dtype=float)
    weights = np.asarray(weights, dtype=float)  # a list would make `weights != 0` a single bool
    X = np.asarray(X, dtype=float)
    term_pars = pars.reshape(-1, n_par)
    lower = bounds.lower.reshape(-1, n_par)
    upper = bounds.upper.reshape(-1, n_par)
    tolerance = np.sqrt(np.finfo(float).eps)

    def shifted_curve(j, m, delta):
        shifted = term_pars[j].copy()
        shifted[m] += delta
        return _quiet(design_matrix, x, shifted, family=family, unit_area=True)[:, 0]

    columns, penalty = [], []
    for j in np.flatnonzero(weights != 0):
        columns.append(X[:, j])
        penalty.append(alpha)
        for m in range(n_par):
            room = min(term_pars[j, m] - lower[j, m], upper[j, m] - term_pars[j, m])
            if room <= tolerance:
                continue
            h = min(step * max(abs(term_pars[j, m]), 1.0), room)
            slope = (shifted_curve(j, m, h) - shifted_curve(j, m, -h)) / (2 * h)
            columns.append(weights[j] * slope)
            penalty.append(0.0)
    if intercept:
        columns.append(np.ones(n))
        penalty.append(0.0)
    if not columns:
        return 0.0

    # Trace of the top-left block of the projection onto the column space of the augmented
    # matrix. Scaling the columns leaves that space unchanged and makes the rank decision
    # insensitive to the units of each parameter.
    augmented = np.vstack([np.column_stack(columns), np.diag(np.sqrt(penalty))])
    norms = np.sqrt(np.sum(augmented**2, axis=0))
    augmented = augmented[:, norms > 0]
    if augmented.shape[1] == 0:
        return 0.0
    augmented = augmented / norms[norms > 0]

    u, d, _ = np.linalg.svd(augmented, full_matrices=False)
    retained = d > max(augmented.shape) * np.finfo(float).eps * d[0]
    return float(np.sum(u[:n, retained] ** 2))


def adc(
    x,
    y,
    start=None,
    n_terms: Optional[int] = None,
    family: str = "adc",
    normalize: bool = True,
    minpeakdistance: int = 3,
    alpha: float = 0.01,
    intercept: bool = False,
    nonnegative: bool = True,
    jacobian: str = "kaufman",
    maxiter: int = 200,
    **kwargs,
) -> ADCFitResult:
    """Fit a sum of accumulation-decay curves to ``(x, y)``.

    Nonlinear parameters are estimated by bounded least squares on the variable-projection
    residual (the linear weights are profiled out with non-negative ridge regression at every
    evaluation). ``start`` is a table with one row per term and the family's parameter columns
    (see :func:`adc_par_names`); otherwise ``n_terms`` peaks are located with :func:`adc_start`.

    When ``normalize=True`` the fit runs on ``x`` rescaled to [0, 1] and ``y`` scaled to unit
    area, and results are converted back to the original units. A user-supplied ``start`` is
    interpreted in the *normalized* units (as in the R implementation).

    Extra keyword arguments: ``peak_spacing``, ``smooth``, ``leading_threshold`` go to
    :func:`adc_start`; anything else (``min_sdlog``, ``max_sdlog``, ``max_efold``,
    ``steps_to_vanish``, ``margin``) goes to :func:`adc_bounds`.
    """
    _check_family(family)
    if jacobian not in ("kaufman", "numeric"):
        raise ValueError('`jacobian` should be one of "kaufman", "numeric".')
    check_flag(normalize, "normalize")
    check_scalar(maxiter, "maxiter")
    if float(maxiter) != round(float(maxiter)):
        raise ValueError("`maxiter` must be a positive whole number.")
    start_kwargs = {k: kwargs.pop(k) for k in _START_KWARGS if k in kwargs}
    bound_kwargs = kwargs

    scaling = None
    if normalize:
        x, y, scaling = adc_normalize(x, y)

    check_vector(x, y)
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    check_steps(minpeakdistance, "minpeakdistance", x.size)
    check_scalar(alpha, "alpha")
    check_flag(intercept, "intercept")
    check_flag(nonnegative, "nonnegative")

    par_names = list(adc_par_names(family))
    n_par = len(par_names)

    if start is None:
        if n_terms is None:
            raise ValueError("Supply either `start` or `n_terms`.")
        start = adc_start(
            x, y, npeaks=n_terms, family=family, minpeakdistance=minpeakdistance,
            **start_kwargs, **bound_kwargs,
        )
    else:
        check_start(start, family)
    start = pd.DataFrame({c: np.asarray(start[c], dtype=float) for c in par_names})
    start = start.iloc[np.argsort(adc_term_median(start, family).to_numpy(), kind="stable")].reset_index(drop=True)

    n = len(start)
    if (n_par + 1) * n > x.size:
        raise ValueError(f"Too many terms: `x` must have at least {n_par + 1} values per term.")

    # Parameters are stacked term by term, in the order of `par_names`.
    bounds = adc_bounds(x, n, family=family, minpeakdistance=minpeakdistance, **bound_kwargs)
    initial = np.clip(start.to_numpy().ravel(), bounds.lower, bounds.upper)

    def objective(pars):
        return _quiet(
            varpro, pars, x, y, family=family, unit_area=True, alpha=alpha,
            intercept=intercept, nonnegative=nonnegative,
        )

    sse_start = float(np.sum(objective(initial) ** 2))

    if jacobian == "kaufman":
        def jac(pars):
            return adc_kaufman_jacobian(
                pars, x, y, family, alpha, intercept, nonnegative, bounds.lower, bounds.upper
            )
    else:
        jac = "2-point"

    # R uses minpack.lm::nls.lm (bounded Levenberg-Marquardt). SciPy's "lm" has no bounds, so the
    # trust-region-reflective method stands in for it.
    result = least_squares(
        objective, initial, jac=jac, bounds=(bounds.lower, bounds.upper), method="trf",
        x_scale="jac", ftol=1e-10, xtol=1e-10, gtol=1e-10, max_nfev=int(maxiter),
    )
    # status 1-4: converged. Anything else (-1 bad input; 0 evaluation limit) is a failure.
    if result.status not in (1, 2, 3, 4):
        warnings.warn(
            f"`least_squares` did not report convergence (status = {result.status}): {result.message}",
            RuntimeWarning, stacklevel=2,
        )

    pars = result.x
    X = design_matrix(x, pars, family=family, unit_area=True)
    linear_fit = ridge(y, X, alpha=alpha, intercept=intercept, nonnegative=nonnegative)
    edf = adc_edf(x, pars, X, linear_fit.coefficients, bounds, family, alpha, intercept)
    weights = linear_fit.coefficients
    X = X * weights[np.newaxis, :]

    # Convert parameters, areas, and y-quantities to the original units.
    pars_out, weights_out = pars, weights
    intercept_value = linear_fit.intercept
    if scaling is not None:
        converted = adc_unnormalize(scaling, pars=pars, family=family, weights=weights)
        pars_out, weights_out = converted["pars"], converted["weights"]
        X = X * scaling.y_scale
        intercept_value = scaling.y_offset + scaling.y_scale * intercept_value

    coefficients = pd.DataFrame(pars_out.reshape(-1, n_par), columns=par_names)
    coefficients.insert(0, "linear_scale", weights_out)
    if family == "adc":
        coefficients["xmedian"] = adc_term_median(coefficients, family)

    # Sort the terms by median, keeping the design matrix columns aligned.
    term_order = np.argsort(coefficients["xmedian"].to_numpy(), kind="stable")
    coefficients = coefficients.iloc[term_order].reset_index(drop=True)
    X = X[:, term_order]

    return ADCFitResult(
        fitted_values=intercept_value + X.sum(axis=1),
        intercept=float(intercept_value),
        coefficients=coefficients,
        design_matrix=X,
        edf=edf,
        start=start,
        normalization=scaling,
        family=family,
        nonlinear_fit=result,
        sse={"start": sse_start, "final": float(np.sum(result.fun**2))},
    )