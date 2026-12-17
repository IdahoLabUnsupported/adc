"""Normalization and automatic starting values (mirrors ``prepare.R``)."""
from __future__ import annotations

from dataclasses import dataclass
import itertools
import re
from typing import NamedTuple
import warnings

import numpy as np
import pandas as pd
from scipy.integrate import trapezoid
from scipy.interpolate import make_smoothing_spline
from scipy.optimize import least_squares

from .basis import adc_basis, emg_basis
from .bounds import _check_family, adc_bounds, adc_par_names
from .validation import check_flag, check_scalar, check_steps, check_vector


@dataclass(frozen=True)
class ADCScaling:
    x_offset: float
    x_scale: float
    y_offset: float
    y_scale: float


class Normalized(NamedTuple):
    x: np.ndarray
    y: np.ndarray
    scaling: ADCScaling


def adc_normalize(x, y, baseline: bool = False) -> Normalized:
    """Map ``x`` onto [0, 1] and scale ``y`` to unit trapezoidal area."""
    check_vector(x, y, positive=False)
    check_flag(baseline, "baseline")
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)

    x_offset = float(x[0])
    x_scale = float(x[-1] - x[0])
    xn = (x - x_offset) / x_scale
    xn[0] = 0.0  # guard against rounding moving the end points
    xn[-1] = 1.0

    y_offset = float(np.min(y)) if baseline else 0.0
    y_shifted = y - y_offset
    y_scale = float(trapezoid(y_shifted, xn))
    if not np.isfinite(y_scale) or y_scale <= 0:
        raise ValueError("The area under `y` must be positive and finite to normalize it.")
    return Normalized(xn, y_shifted / y_scale, ADCScaling(x_offset, x_scale, y_offset, y_scale))


def _as_scaling(scaling) -> ADCScaling:
    if isinstance(scaling, ADCScaling):
        return scaling
    inner = getattr(scaling, "normalization", None)  # an ADCFitResult
    if inner is None and isinstance(scaling, dict) and isinstance(scaling.get("scaling"), (ADCScaling, dict)):
        inner = scaling["scaling"]
    if inner is not None:
        scaling = inner
    if isinstance(scaling, ADCScaling):
        return scaling
    fields = ("x_offset", "x_scale", "y_offset", "y_scale")
    if not isinstance(scaling, dict) or not all(f in scaling for f in fields):
        raise ValueError(
            "`scaling` must come from `adc_normalize()` or the `normalization` element of an `adc()` fit."
        )
    return ADCScaling(*(float(scaling[f]) for f in fields))


def adc_unnormalize(scaling, x=None, y=None, pars=None, family: str = "adc", weights=None) -> dict:
    """Convert normalized quantities back to the original units of ``x`` and ``y``."""
    _check_family(family)
    s = _as_scaling(scaling)
    for name, value in (("x", x), ("y", y), ("pars", pars), ("weights", weights)):
        if value is not None and not np.issubdtype(np.asarray(value).dtype, np.number):
            raise ValueError(f"`{name}` must be NULL or numeric.")

    if pars is not None:
        par_names = adc_par_names(family)
        pars = np.asarray(pars, dtype=float)
        if pars.size == 0 or pars.size % len(par_names):
            raise ValueError(
                f'`pars` must have a length that is a multiple of {len(par_names)} for family "{family}".'
            )
        terms = pars.reshape(-1, len(par_names)).copy()
        col = {n: i for i, n in enumerate(par_names)}
        terms[:, col["decay_rate"]] /= s.x_scale
        if family == "adc":  # `sdlog` is dimensionless and is left unchanged
            terms[:, col["start"]] = terms[:, col["start"]] * s.x_scale + s.x_offset
            terms[:, col["median_lag"]] *= s.x_scale
        else:
            terms[:, col["xmedian"]] = terms[:, col["xmedian"]] * s.x_scale + s.x_offset
            terms[:, col["sd"]] *= s.x_scale
        pars = terms.ravel()

    return {
        "x": None if x is None else np.asarray(x, dtype=float) * s.x_scale + s.x_offset,
        "y": None if y is None else np.asarray(y, dtype=float) * s.y_scale + s.y_offset,
        "pars": pars,
        "weights": None if weights is None else np.asarray(weights, dtype=float) * s.x_scale * s.y_scale,
    }


# ----------------------------------------------------------------------------------------
# findpeaks: a faithful port of pracma::findpeaks (nups = ndowns = 1, zero = "0",
# threshold = 0, sortstr = TRUE). Indices are returned 0-based.
# ----------------------------------------------------------------------------------------
def findpeaks(x, minpeakdistance: int = 1, npeaks: int = 0, sortstr: bool = True) -> np.ndarray | None:
    """Return an (n_peaks, 4) array of ``[height, peak_idx, start_idx, end_idx]`` (0-based) or ``None``.

    Peaks are maximal runs of one or more strict increases followed by one or more strict
    decreases; plateaus (zero differences) break a run, exactly as in pracma.
    """
    x = np.asarray(x, dtype=float)
    signs = np.sign(np.diff(x)).astype(int)
    xc = "".join("+" if s > 0 else "-" if s < 0 else "0" for s in signs)
    rows = []
    for m in re.finditer(r"\++-+", xc):
        x1, x2 = m.start(), m.end()  # xc char k links x[k] and x[k+1]; run end index in x is `end`
        seg = x[x1 : x2 + 1]
        xp = x1 + int(np.argmax(seg))  # first maximum, like which.max
        xv = x[xp]
        if xv >= -np.inf and xv - max(x[x1], x[x2]) >= 0.0:
            rows.append((xv, xp, x1, x2))
    if not rows:
        return None
    X = np.array(rows, dtype=float)

    if sortstr or minpeakdistance > 1:
        X = X[np.argsort(-X[:, 0], kind="stable")]

    if minpeakdistance > 1:
        bad = np.zeros(X.shape[0], dtype=bool)
        for i in range(X.shape[0]):
            if not bad[i]:
                dpos = np.abs(X[i, 1] - X[:, 1])
                bad |= (dpos > 0) & (dpos < minpeakdistance)
        X = X[~bad]

    if npeaks > 0 and npeaks < X.shape[0]:
        X = X[:npeaks]
    return X


def _smooth(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """GCV cubic smoothing spline evaluated at ``x``.

    Stand-in for ``stats::smooth.spline(x, y)$y``. R thins the knot set for n >= 50 and tunes
    ``spar`` with its own optimizer, so values differ slightly from R; they are only used to
    locate peaks for starting values.
    """
    if x.size < 5:  # make_smoothing_spline needs at least 5 points
        return y.copy()
    return np.asarray(make_smoothing_spline(x, y)(x), dtype=float)


def _expand_grid(*factors) -> np.ndarray:
    """R's ``expand.grid``: the first factor varies fastest. Returns an (n_rows, n_factors) array."""
    combos = itertools.product(*reversed(factors))
    return np.array(list(combos), dtype=float)[:, ::-1]


def adc_start(
    x,
    y,
    npeaks: int,
    family: str = "adc",
    peak_spacing: int | None = None,
    smooth: bool = True,
    leading_threshold: float = 0.05,
    minpeakdistance: int = 3,
    **kwargs,
) -> pd.DataFrame:
    """Automatic starting values: one row per detected peak, sorted by crest location.

    ``kwargs`` are forwarded to :func:`adc_bounds` (e.g. ``min_sdlog``, ``margin``).
    """
    _check_family(family)
    check_vector(x, y, positive=False)
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    n = x.size
    check_scalar(npeaks, "npeaks")
    if float(npeaks) != round(float(npeaks)):
        raise ValueError("`npeaks` must be a positive whole number.")
    npeaks = int(npeaks)
    if peak_spacing is None:
        peak_spacing = max(1, int(np.floor(n / (2 * npeaks))))
    else:
        check_steps(peak_spacing, "peak_spacing", n)
    check_flag(smooth, "smooth")
    if (
        np.asarray(leading_threshold).ndim != 0
        or not np.issubdtype(np.asarray(leading_threshold).dtype, np.number)
        or not np.isfinite(float(leading_threshold))
        or leading_threshold < 0
    ):
        raise ValueError("`leading_threshold` must be a single non-negative number.")
    check_steps(minpeakdistance, "minpeakdistance", n)

    par_names = adc_par_names(family)
    n_par = len(par_names)
    if n < n_par + 1:
        raise ValueError(f"`x` needs at least {n_par + 1} points.")
    bounds = adc_bounds(x, 1, family=family, minpeakdistance=minpeakdistance, **kwargs)
    dx = float(np.median(np.diff(x)))

    signal = _smooth(x, y) if (smooth and n >= 4) else y.copy()

    peaks = findpeaks(signal, minpeakdistance=int(peak_spacing), npeaks=npeaks, sortstr=True)
    if peaks is None:
        raise ValueError("No peaks were found in `y`.")
    if peaks.shape[0] < npeaks:
        warnings.warn(f"Only {peaks.shape[0]} of {npeaks} peaks were found.", RuntimeWarning, stacklevel=2)

    # One row per term to fit: the grid window it is fitted on (0-based, inclusive) and where the
    # peak begins, crests, and ends.
    feats = [
        dict(
            first=int(p[2]), last=int(p[3]), height=float(p[0]),
            x_begin=x[int(p[2])], x_peak=x[int(p[1])], x_end=x[int(p[3])], leading=False,
        )
        for p in peaks
    ]

    # A signal that falls from its first value to a trough is the tail of a term whose crest
    # lies before the data: add a leading term for it.
    rising = np.flatnonzero(np.diff(signal) >= 0)
    trough = int(rising[0]) if rising.size else n - 1  # 0-based; R: rising[1] / n (1-based)
    drop = signal[0] - signal[trough]
    if trough + 1 >= 3 and drop > leading_threshold * (signal.max() - signal.min()):
        feats.insert(
            0,
            dict(first=0, last=trough, height=float(signal[0]),
                 x_begin=np.nan, x_peak=x[0], x_end=x[trough], leading=True),
        )
    order = np.argsort(-np.array([f["height"] for f in feats]), kind="stable")
    feats = [feats[i] for i in order]

    def term_curve(p):
        if family == "adc":
            return adc_basis(x, median_lag=p[1], sdlog=p[2], decay_rate=p[3], start=p[0])
        return emg_basis(x, xmedian=p[0], sd=p[1], decay_rate=p[2])

    def term_weight(curve, target):
        with np.errstate(divide="ignore", invalid="ignore"):
            w = float(np.sum(curve * target) / np.sum(curve**2))
        return max(0.0, w) if np.isfinite(w) else 0.0

    remaining = y.copy()
    fitted_pars = np.full((len(feats), n_par), np.nan)
    for i, f in enumerate(feats):
        # Fit on at least `n_par + 1` points, which the solver requires.
        first, last = f["first"], f["last"]
        if last - first + 1 < n_par + 1:
            last = min(n - 1, first + n_par)
            first = max(0, last - n_par)
        window = slice(first, last + 1)

        fall = max(f["x_end"] - f["x_peak"], dx)
        rise = fall if f["leading"] else max(f["x_peak"] - f["x_begin"], dx)
        x_begin = f["x_peak"] if f["leading"] else f["x_begin"]

        lower = bounds.lower.copy()
        upper = bounds.upper.copy()
        decay_grid = np.array([0.5, 1, 2, 4]) / fall
        if family == "adc":
            if not f["leading"] and f["first"] > 0:
                lower[0] = max(lower[0], x_begin - rise)
            upper[0] = min(upper[0], f["x_peak"])
            candidates = _expand_grid(
                x_begin - np.array([0, 0.5, 1]) * rise,
                np.array([0.5, 1, 2]) * rise,
                np.array([0.1, 0.3, 0.6]),
                decay_grid,
            )
        else:
            if not f["leading"] and f["first"] > 0:
                lower[0] = max(lower[0], f["x_begin"])
            upper[0] = min(upper[0], f["x_end"])
            candidates = _expand_grid(
                x_begin + np.array([-0.5, 0, 0.25, 0.5, 0.75]) * rise,
                np.array([0.1, 0.25, 0.5]) * rise,
                decay_grid,
            )
        # Fall back on the full bounds if the restrictions leave no room.
        if lower[0] >= upper[0]:
            lower[0], upper[0] = bounds.lower[0], bounds.upper[0]

        target = remaining[window]

        def window_residual(p, target=target, window=window):
            curve = term_curve(p)[window]
            return target - term_weight(curve, target) * curve

        candidates = np.clip(candidates, lower, upper)
        sse = np.array([np.sum(window_residual(c) ** 2) for c in candidates])
        best = candidates[int(np.argmin(sse))]

        # These are only starting values for the joint fit, so a refinement that stops at the
        # iteration limit still keeps its best point.
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                refined = least_squares(
                    window_residual, best, bounds=(lower, upper), method="trf", x_scale="jac", max_nfev=50
                ).x
        except (ValueError, RuntimeError, FloatingPointError):
            refined = best
        fitted_pars[i] = refined

        # Remove this term before fitting the next, shorter one.
        curve = term_curve(refined)
        remaining = remaining - term_weight(curve[window], remaining[window]) * curve

    start = pd.DataFrame(fitted_pars, columns=list(par_names))
    start["x_begin"] = [f["x_begin"] for f in feats]
    start["x_peak"] = [f["x_peak"] for f in feats]
    start["x_end"] = [f["x_end"] for f in feats]
    return start.sort_values("x_peak", kind="stable").reset_index(drop=True)
