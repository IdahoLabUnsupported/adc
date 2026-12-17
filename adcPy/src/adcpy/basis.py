"""Accumulation-decay basis curves (mirrors ``basis.R``).

Two families are available:

* ``adc``: ``LogNormalCDF(max(x - start, 0); log(median_lag), sdlog) * exp(-decay_rate * d)``
* ``emg``: ``NormalCDF(x; xmedian, sd) * exp(-decay_rate * (x - xmedian))``

The curves are *not* normalized here; ``design_matrix(..., unit_area=True)`` does that.
"""
from __future__ import annotations

import numpy as np
from scipy.special import log_ndtr, ndtr

from .validation import check_basis_pars


def _check_x(x) -> np.ndarray:
    x = np.asarray(x)
    if not np.issubdtype(x.dtype, np.number):
        raise ValueError("`x` must be numeric.")
    # At least one dimension, so a scalar `x` gives a length-1 array (a length-1 vector in R).
    return np.atleast_1d(x.astype(float))


def emg_basis(x, xmedian: float, sd: float, decay_rate: float) -> np.ndarray:
    x = _check_x(x)
    check_basis_pars(xmedian=xmedian, sd=sd, decay_rate=decay_rate, positive="sd", nonnegative="decay_rate")
    logb = log_ndtr((x - xmedian) / sd) - decay_rate * (x - xmedian)
    return np.exp(logb)


def adc_basis(x, median_lag: float, sdlog: float, decay_rate: float, start: float = 0.0) -> np.ndarray:
    x = _check_x(x)
    check_basis_pars(
        median_lag=median_lag,
        sdlog=sdlog,
        decay_rate=decay_rate,
        start=start,
        positive=("median_lag", "sdlog"),
        nonnegative="decay_rate",
    )
    d = np.maximum(x - start, 0.0)
    with np.errstate(divide="ignore"):  # log(0) = -inf -> CDF 0, as in R's plnorm(0)
        cdf = ndtr((np.log(d) - np.log(median_lag)) / sdlog)
    return cdf * np.exp(-decay_rate * d)