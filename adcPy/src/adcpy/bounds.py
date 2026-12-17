"""Data-driven parameter bounds (mirrors ``adc_bounds.R``)."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple

import numpy as np

FAMILIES = ("adc", "emg")

def _check_family(family):
    if not isinstance(family, str):
        raise ValueError("`family` must be a character string.")
    if family not in ("adc", "emg"):
        raise ValueError('`family` should be one of "adc", "emg".')


def adc_par_names(family: str = "adc") -> Tuple[str, ...]:
    """Parameter names for one term, in stacking order."""
    _check_family(family)
    if family == "adc":
        return ("start", "median_lag", "sdlog", "decay_rate")
    return ("xmedian", "sd", "decay_rate")


@dataclass
class ADCBounds:
    lower: np.ndarray
    upper: np.ndarray
    names: Tuple[str, ...]
    family: str


def _scalar(v, nm: str, positive: bool = True, whole: bool = False) -> None:
    arr = np.asarray(v)
    ok = arr.ndim == 0 and np.issubdtype(arr.dtype, np.number) and np.isfinite(float(arr))
    if ok and positive:
        ok = float(arr) > 0
    if ok and not positive:
        ok = float(arr) >= 0
    if ok and whole:
        ok = float(arr) == round(float(arr))
    if not ok:
        raise ValueError(
            f"`{nm}` must be a single {'positive ' if positive else 'non-negative '}"
            f"{'whole number.' if whole else 'number.'}"
        )


def adc_bounds(
    x,
    n_terms: int = 1,
    family: str = "adc",
    minpeakdistance: int = 1,
    min_sdlog: float = 0.005,
    max_sdlog: float = 5.0,
    max_efold: float = 1.0,
    steps_to_vanish: float = 5.0,
    margin: float = 0.5,
) -> ADCBounds:
    """Lower/upper bounds for the stacked nonlinear parameters of ``n_terms`` terms."""
    _check_family(family)
    x = np.asarray(x)
    if x.ndim != 1 or not np.issubdtype(x.dtype, np.number) or not np.all(np.isfinite(x)):
        raise ValueError("`x` must be a numeric vector of finite values.")
    _scalar(n_terms, "n_terms", whole=True)
    _scalar(minpeakdistance, "minpeakdistance", whole=True)
    _scalar(min_sdlog, "min_sdlog")
    _scalar(max_sdlog, "max_sdlog")
    _scalar(max_efold, "max_efold")
    _scalar(steps_to_vanish, "steps_to_vanish")
    _scalar(margin, "margin", positive=False)
    if min_sdlog >= max_sdlog:
        raise ValueError("`min_sdlog` must be less than `max_sdlog`.")
    n_terms, minpeakdistance = int(n_terms), int(minpeakdistance)

    xs = np.unique(x.astype(float))  # sorted unique
    n = xs.size
    if n < minpeakdistance + 2:
        raise ValueError("`x` needs at least `minpeakdistance + 2` distinct values.")
    dx = float(np.median(np.diff(xs)))
    span = float(xs[-1] - xs[0])
    x_end = float(xs[n - minpeakdistance - 1])  # R: xs[n - minpeakdistance] (1-based)

    decay = (1.0 / (max_efold * span), steps_to_vanish / dx)

    if family == "adc":
        # sdlog is dimensionless and bounded directly.
        lo = [xs[0] - margin * span, minpeakdistance * dx, min_sdlog, decay[0]]
        hi = [xs[-1] - minpeakdistance * dx, (1 + margin) * span, max_sdlog, decay[1]]
    else:
        # sd is in units of x, bounded by [dx, span / 2].
        lo = [xs[0], dx, decay[0]]
        hi = [x_end, span / 2, decay[1]]

    nm = adc_par_names(family)
    names = tuple(f"{p}{i}" for i in range(1, n_terms + 1) for p in nm)
    return ADCBounds(
        lower=np.tile(np.asarray(lo, dtype=float), n_terms),
        upper=np.tile(np.asarray(hi, dtype=float), n_terms),
        names=names,
        family=family,
    )
