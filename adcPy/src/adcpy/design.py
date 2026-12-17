"""Design matrix construction (mirrors ``design_matrix.R``)."""
from __future__ import annotations

import warnings

import numpy as np

from .basis import adc_basis, emg_basis
from .bounds import _check_family, adc_par_names

_EPS = np.finfo(float).eps


def design_matrix(x, pars, family: str = "adc", unit_area: bool = True) -> np.ndarray:
    """One column per term; ``pars`` is stacked term by term in ``adc_par_names(family)`` order.

    With ``unit_area=True`` each column is divided by its trapezoidal area over ``x``.
    A term whose area is zero/non-finite gives an all-zero column and a warning.
    """
    _check_family(family)
    xa = np.asarray(x)
    if (
        xa.ndim != 1
        or not np.issubdtype(xa.dtype, np.number)
        or xa.size < 2
        or not np.all(np.isfinite(xa))
        or np.any(np.diff(xa) <= 0)
    ):
        raise ValueError("`x` must be a finite, strictly increasing numeric vector of length at least 2.")
    xa = xa.astype(float)
    if not isinstance(unit_area, (bool, np.bool_)):
        raise ValueError("`unit_area` must be TRUE or FALSE.")
    n_par = len(adc_par_names(family))
    p = np.asarray(pars)
    if p.ndim != 1 or not np.issubdtype(p.dtype, np.number) or p.size == 0 or not np.all(np.isfinite(p)) or p.size % n_par:
        raise ValueError(
            f"`pars` must be a non-empty vector of finite numbers whose length is a multiple of {n_par} "
            f'for family "{family}".'
        )
    term_pars = p.astype(float).reshape(-1, n_par)
    span = xa[-1] - xa[0]
    dx = np.diff(xa)

    columns = []
    for i, t in enumerate(term_pars, start=1):
        if family == "adc":
            col = adc_basis(xa, start=t[0], median_lag=t[1], sdlog=t[2], decay_rate=t[3])
        else:
            col = emg_basis(xa, xmedian=t[0], sd=t[1], decay_rate=t[2])
        if unit_area:
            area = float(np.sum(dx * (col[1:] + col[:-1]) / 2))
            if not np.isfinite(area) or area <= _EPS * span * np.max(col):
                warnings.warn(
                    f"Term {i} has zero area on the grid; its column is set to zero.", RuntimeWarning, stacklevel=2
                )
                col = np.zeros_like(xa)
            else:
                col = col / area
        columns.append(col)
    return np.column_stack(columns)
