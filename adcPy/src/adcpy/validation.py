"""Input validation shared by the Python ADC implementation (mirrors ``check_inputs.R``)."""
from __future__ import annotations

from typing import Optional

import numpy as np

from .bounds import adc_par_names


def _is_numeric_vector(a: np.ndarray) -> bool:
    """R's ``is.numeric(x) && is.null(dim(x))``: a 1-D, non-boolean numeric array."""
    return a.ndim == 1 and np.issubdtype(a.dtype, np.number)


def check_vector(x, y: Optional[np.ndarray] = None, max: float = np.inf, positive: bool = False) -> None:
    """Validate ``x`` (and optionally ``y``).

    ``x`` must be a finite, strictly increasing numeric vector of length >= 2.
    Positivity is only enforced when ``positive=True`` (it is no longer the default).
    """
    x_arr = np.asarray(x)
    if not _is_numeric_vector(x_arr):
        raise ValueError("`x` must be a numeric vector (not a matrix, array, or other type).")
    if x_arr.size < 2:
        raise ValueError("`x` must be a numeric vector of length >= 2.")
    if not np.all(np.isfinite(x_arr)):
        raise ValueError("`x` must contain only finite, non-missing values.")
    if positive and np.any(x_arr <= 0):
        raise ValueError("`x` must contain strictly positive values.")
    if np.any(x_arr > max):
        raise ValueError(f"`x` must not contain values above {max}.")
    if np.any(np.diff(x_arr) <= 0):
        raise ValueError("`x` must be strictly increasing with no duplicate values.")

    if y is not None:
        y_arr = np.asarray(y)
        if not _is_numeric_vector(y_arr):
            raise ValueError("`y` must be a numeric vector (not a matrix, array, or other type).")
        if not np.all(np.isfinite(y_arr)):
            raise ValueError("`y` must contain only finite, non-missing values.")
        if x_arr.size != y_arr.size:
            raise ValueError("`x` and `y` must be the same length.")


def check_scalar(value, name: str) -> None:
    """Validate a strictly positive finite numeric scalar."""
    if not isinstance(name, str) or not name:
        raise ValueError("`name` must be a non-missing character scalar.")
    arr = np.asarray(value)
    if arr.ndim != 0 or not np.issubdtype(arr.dtype, np.number):
        raise ValueError(f"`{name}` must be a strictly positive, finite numeric scalar.")
    val = float(arr)
    if not np.isfinite(val) or val <= 0:
        raise ValueError(f"`{name}` must be a strictly positive, finite numeric scalar.")


def check_steps(value, name: str, n: int) -> None:
    """Validate a positive whole number strictly less than ``n``."""
    check_scalar(value, name)
    if float(value) != round(float(value)) or float(value) >= n:
        raise ValueError(f"`{name}` must be a whole number less than length(x).")


def check_flag(value, name: str) -> None:
    """Validate a non-missing logical scalar."""
    if not isinstance(value, (bool, np.bool_)):
        raise ValueError(f"`{name}` must be TRUE or FALSE.")


def check_basis_pars(positive=(), nonnegative=(), **pars) -> None:
    """Validate scalar basis parameters passed by keyword."""
    positive = (positive,) if isinstance(positive, str) else tuple(positive)
    nonnegative = (nonnegative,) if isinstance(nonnegative, str) else tuple(nonnegative)
    for nm, v in pars.items():
        arr = np.asarray(v)
        if arr.size != 1 or not np.issubdtype(arr.dtype, np.number) or not np.isfinite(float(arr.reshape(-1)[0])):
            raise ValueError(f"`{nm}` must be a single finite number.")
        val = float(arr.reshape(-1)[0])
        if nm in positive and val <= 0:
            raise ValueError(f"`{nm}` must be positive.")
        if nm in nonnegative and val < 0:
            raise ValueError(f"`{nm}` must be non-negative.")


def check_pars(pars, family: str = "adc", name: str = "pars") -> None:
    """Validate a stacked nonlinear parameter vector (term by term)."""
    par_names = adc_par_names(family)
    p = np.asarray(pars)
    if not _is_numeric_vector(p):
        raise ValueError(f"`{name}` must be a numeric vector (not a matrix, array, or other type).")
    if p.size == 0 or p.size % len(par_names) != 0:
        raise ValueError(
            f"`{name}` must have a positive multiple of {len(par_names)} values: "
            f"({', '.join(par_names)}) per term."
        )
    if not np.all(np.isfinite(p)):
        raise ValueError(f"`{name}` must contain only finite values.")
    terms = p.astype(float).reshape(-1, len(par_names))
    for nm in ("median_lag", "sdlog", "sd"):
        if nm in par_names and np.any(terms[:, par_names.index(nm)] <= 0):
            raise ValueError(f"`{nm}` in `{name}` must be strictly positive.")
    if np.any(terms[:, par_names.index("decay_rate")] < 0):
        raise ValueError(f"`decay_rate` in `{name}` must be non-negative.")


def check_start(start, family: str = "adc") -> None:
    """Validate a ``start`` table (DataFrame or mapping of parameter columns)."""
    columns = adc_par_names(family)
    try:
        available = list(start.keys()) if hasattr(start, "keys") else list(start.columns)
    except AttributeError:
        available = []
    if not hasattr(start, "__getitem__") or not all(c in available for c in columns):
        raise ValueError(
            "`start` must be a data frame or mapping with "
            + ", ".join(f"`{c}`" for c in columns)
            + f' for family "{family}", as returned by `adc_start()`.'
        )
    values = [np.asarray(start[c]) for c in columns]
    sizes = [v.size for v in values]
    if (
        not all(v.ndim == 1 and np.issubdtype(v.dtype, np.number) for v in values)
        or sizes[0] < 1
        or any(s != sizes[0] for s in sizes)
    ):
        raise ValueError("The parameter columns of `start` must be numeric vectors of one common, non-zero length.")
    stacked = np.column_stack([v.astype(float) for v in values]).ravel()
    check_pars(stacked, family, name="start")
