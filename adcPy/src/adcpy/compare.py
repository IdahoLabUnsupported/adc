"""Comparison of ADC with other curve-fitting procedures (mirrors ``compare.R``).

Fits ADC and a set of alternative smoothers to the same ``(x, y)`` data and reports the same
metrics for each, using effective degrees of freedom (``edf``) as the common measure of model
complexity.  Two comparisons are made: each method at its own selected complexity, and each
method forced to the ``edf`` of the ADC fit.  Optionally the matched comparison is repeated over
a range of ADC term counts (the "frontier").

Only NumPy, SciPy, pandas and matplotlib are needed.  Python has no drop-in equivalent of R's
``smooth.spline`` or ``mgcv``, so the comparison methods are implemented here:

=========  ==========================================================================  ==========
method     implementation                                                              fidelity
=========  ==========================================================================  ==========
spline     natural cubic smoothing spline (Reinsch form), GCV; ``edf`` = hat trace.    close
           Search capped at R's ``.nknots.smspl(n)`` degrees of freedom, because R
           thins the knots when ``n >= 50``.  R's spline uses those fewer knots, so
           numbers will not be identical for ``n >= 50``.
gam        penalized cubic B-spline, ``k`` evenly spaced basis functions, second-      close
           derivative penalty, smoothing parameter by REML; ``edf`` = hat trace.
           Mirrors ``mgcv::gam(y ~ s(x, k, bs = "bs"), method = "REML")``.
scasm      as ``gam`` but with a non-negative coefficient constraint (non-negative     approximate
           least squares), no intercept, smoothing parameter by GCV, ``edf`` = trace
           over the active coefficients.  ``mgcv::scasm`` uses a different (exact)
           positivity parameterization and its own selection rule.  Only the
           ``"+"`` constraint is supported.
fft        constant plus sine/cosine pairs, period ``ptp(x)``; basis size by GCV.      exact
=========  ==========================================================================  ==========

``adc`` and ``adc_metrics`` come from the ``adcpy`` package.
"""
from __future__ import annotations

import time
import warnings
from dataclasses import dataclass, field
from typing import Optional

import numpy as np
import pandas as pd
from scipy import linalg as sla
from scipy.interpolate import BSpline
from scipy.optimize import minimize_scalar, nnls

from adcpy.validation import check_scalar, check_vector

__all__ = ["adc_compare", "adc_compare_plot", "ADCCompare"]

_LABELS = {"spline": "Spline", "gam": "GAM", "scasm": "scasm", "fft": "FFT"}
_COLORS = {"ADC": "#D55E00", "Spline": "#0072B2", "GAM": "#009E73", "scasm": "#CC79A7", "FFT": "#56B4E9"}
_LINESTYLES = {"ADC": "-", "Spline": "--", "GAM": ":", "scasm": "-.", "FFT": (0, (5, 1, 1, 1))}
_MARKERS = {"ADC": "o", "Spline": "^", "GAM": "s", "scasm": "D", "FFT": "+"}
_TABLE_COLUMNS = ["method", "edf", "rmse", "rel_error", "ccc", "aic",
                  "roughness", "tv_ratio", "turning_points", "seconds"]


# --------------------------------------------------------------------------------------
# Result object
# --------------------------------------------------------------------------------------
@dataclass
class ADCCompare:
    """Output of :func:`adc_compare`.

    Attributes
    ----------
    selected, matched : DataFrame
        One row per method: ``method, edf, rmse, rel_error, ccc, aic, roughness, tv_ratio,
        turning_points, seconds``.
    frontier : DataFrame or None
        Same columns plus ``setting`` (the ADC term count).
    fitted : dict
        ``{"selected": {method: values}, "matched": {method: values}}``.
    acf : DataFrame
        Residual autocorrelations (lag 1 and up) with the 95% band ``ci``, for both fits.
    data : dict
        The ``x`` and ``y`` used.
    settings : dict
        ``k_basis, fourier_basis, fourier_max, edf_target``.
    adc : object
        The ADC fit.

    Dictionary-style access (``cmp["selected"]``) is supported.
    """

    selected: pd.DataFrame
    matched: pd.DataFrame
    frontier: Optional[pd.DataFrame]
    fitted: dict
    acf: pd.DataFrame
    data: dict
    settings: dict
    adc: object = field(repr=False, default=None)

    def __getitem__(self, key):
        return getattr(self, key)

    def keys(self):
        return ["selected", "matched", "frontier", "fitted", "acf", "data", "settings", "adc"]

    def summary(self, digits: int = 3) -> str:
        out = ["Selected complexity", _round_table(self.selected, digits).to_string(index=False)]
        out += [f"\nMatched to the ADC edf ({round(self.settings['edf_target'], 2)})",
                _round_table(self.matched, digits).to_string(index=False)]
        if self.frontier is not None:
            out.append(f"\nFrontier: {len(self.frontier)} fits (see adc_compare_plot).")
        return "\n".join(out)

    def __str__(self):
        return self.summary()

    def __repr__(self):
        return self.summary()


def _round_table(df: pd.DataFrame, digits: int) -> pd.DataFrame:
    out = df.copy()
    out[out.columns[1:]] = out[out.columns[1:]].round(digits)
    return out


# --------------------------------------------------------------------------------------
# Main function
# --------------------------------------------------------------------------------------
def adc_compare(
    x,
    y,
    n_terms: Optional[int] = None,
    adc_fit=None,
    adc_args: Optional[dict] = None,
    methods=("spline", "gam", "scasm", "fft"),
    constraint: str = "+",
    k_factor: float = 2,
    fourier_sizes=None,
    frontier_terms=None,
    frontier_methods=("spline", "gam", "fft"),
    reps: int = 10,
    slow_reps: int = 3,
    acf_lag_max: int = 50,
    single_thread: bool = True,
) -> ADCCompare:
    """Compare ADC with other curve-fitting methods.

    Parameters
    ----------
    x, y
        Strictly increasing grid and responses, as for :func:`adcpy.adc`.
    n_terms
        Number of ADC terms. Ignored if ``adc_fit`` is given.
    adc_fit
        An existing :func:`adcpy.adc` fit to use instead of fitting one (its timing is then NaN).
    adc_args
        Dict of further arguments for ``adc()``, e.g. ``{"intercept": True}``.
    methods
        Any of ``"spline"``, ``"gam"``, ``"scasm"``, ``"fft"``.
    constraint
        Shape constraint for ``scasm``. Only ``"+"`` (non-negative) is supported here.
    k_factor
        GAM / scasm basis dimension is ``ceil(k_factor * spline_df)``, capped at ``len(x) // 2``.
    fourier_sizes
        Odd Fourier basis sizes searched by GCV. Default ``range(11, min(301, n // 2) + 1, 10)``.
    frontier_terms
        Optional ADC term counts. ADC is refit for each and the methods in ``frontier_methods``
        are fit at the resulting ``edf``.
    frontier_methods
        Methods in the frontier. ``"scasm"`` is slow and is left out by default.
    reps, slow_reps
        Repeated fits for timing the fast methods (spline, GAM) and the slow ones (scasm, FFT
        selection). ADC is fit once.
    acf_lag_max
        Maximum lag for the residual autocorrelation.
    single_thread
        Pin BLAS to one thread while timing, if ``threadpoolctl`` is installed.
    """
    from adcpy import adc as _adc  # lazy: avoids a circular import inside the package

    adc_args = {} if adc_args is None else adc_args
    all_methods = list(_LABELS)
    methods = _check_methods(methods, all_methods, "methods")
    frontier_methods = _check_methods(frontier_methods, all_methods, "frontier_methods")

    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    check_vector(x, y)
    if adc_fit is None and n_terms is None:
        raise ValueError("Supply either `n_terms` or `adc_fit`.")
    if not isinstance(adc_args, dict):
        raise ValueError("`adc_args` must be a dict.")
    check_scalar(k_factor, "k_factor")
    if constraint != "+":
        raise ValueError('Only constraint = "+" (non-negative) is supported in the Python port.')

    with _single_thread(single_thread):
        n = y.size
        if fourier_sizes is None:
            top = min(301, n // 2)
            fourier_sizes = (list(range(11, top + 1, 10)) if top >= 11
                             else list(range(3, max(3, top) + 1, 2)))
        fourier_sizes = [int(s) for s in fourier_sizes]
        if any(s % 2 == 0 for s in fourier_sizes) or any(s >= n for s in fourier_sizes):
            raise ValueError("`fourier_sizes` must be odd and smaller than length(x).")

        ctx = {
            "x": x, "y": y, "n": n, "xn": (x - x.min()) / np.ptp(x),
            "constraint": constraint, "fourier_sizes": fourier_sizes, "cache": {},
        }

        # ADC -------------------------------------------------------------------------
        if adc_fit is None:
            adc_run = _timed(lambda: _adc(x, y, n_terms=n_terms, **adc_args), reps=1)
        else:
            adc_run = {"value": adc_fit, "seconds": np.nan}
        adc_model = adc_run["value"]
        adc_edf = float(adc_model.edf)

        # The spline is always fit: its df sets the GAM and scasm basis dimension.
        # each spline fit builds an n x n eigenbasis (about 9 s at n = 3000), so repeat it less for long series
        spline_reps = reps if n <= 500 else (min(reps, 3) if n <= 1500 else 1)
        # scasm solves many non-negative least-squares problems per fit (about 1 s each at n = 3000)
        scasm_reps = slow_reps if n <= 1500 else 1
        spline_run = _timed(lambda: _SmoothingSpline(x, y).fit_gcv(), reps=spline_reps)
        ctx["k_basis"] = int(min(np.ceil(k_factor * spline_run["value"]["edf"]), n // 2))
        ctx["k_basis"] = max(ctx["k_basis"], 4)                # a cubic B-spline needs >= 4 functions

        # Selected complexity -----------------------------------------------------------
        selected = {"ADC": {"fitted": np.asarray(adc_model.fitted_values, float),
                            "edf": adc_edf, "seconds": adc_run["seconds"]}}
        for m in methods:
            if m == "spline":
                v = spline_run["value"]
                selected["Spline"] = {"fitted": v["fitted"], "edf": v["edf"], "seconds": spline_run["seconds"]}
            elif m == "gam":
                selected["GAM"] = _from_penalized(_timed(lambda: _PenalizedBSpline(ctx, False).fit_reml(), reps))
            elif m == "scasm":
                selected["scasm"] = _from_penalized(
                    _timed(lambda: _PenalizedBSpline(ctx, True).fit_gcv(), scasm_reps))
            elif m == "fft":
                def _select():
                    size = _fourier_select(ctx)
                    fit = _fourier_fit(ctx, size)
                    fit["n_basis"] = size
                    return fit
                run = _timed(_select, slow_reps)
                selected["FFT"] = {"fitted": run["value"]["fitted"], "edf": float(run["value"]["rank"]),
                                   "seconds": run["seconds"], "n_basis": run["value"]["n_basis"]}

        # Matched complexity ------------------------------------------------------------
        matched = {"ADC": selected["ADC"]}
        for m in methods:
            matched[_LABELS[m]] = _at_edf(m, adc_edf, ctx, reps=reps if m in ("spline", "gam") else (scasm_reps if m == "scasm" else slow_reps))

        tables = {}
        for name, entries in (("selected", selected), ("matched", matched)):
            tables[name] = pd.DataFrame(
                [_score(k, y, v["fitted"], v["edf"], v["seconds"], ctx["xn"]) for k, v in entries.items()],
                columns=_TABLE_COLUMNS)

        # Frontier ----------------------------------------------------------------------
        frontier = None
        if frontier_terms is not None:
            rows = []
            for k in frontier_terms:
                try:
                    fit_k = _adc(x, y, n_terms=int(k), **adc_args)
                except Exception:
                    continue
                rows.append({**_score("ADC", y, fit_k.fitted_values, fit_k.edf, np.nan, ctx["xn"]),
                             "setting": k})
                for m in frontier_methods:
                    try:
                        fit_m = _at_edf(m, float(fit_k.edf), ctx, reps=1, timed=False)
                    except Exception:
                        continue
                    rows.append({**_score(_LABELS[m], y, fit_m["fitted"], fit_m["edf"], np.nan, ctx["xn"]),
                                 "setting": k})
            if rows:
                frontier = pd.DataFrame(rows, columns=_TABLE_COLUMNS + ["setting"])

    fitted_out = {"selected": {k: v["fitted"] for k, v in selected.items()},
                  "matched": {k: v["fitted"] for k, v in matched.items()}}
    acf_out = pd.concat([_acf(y, fitted_out["selected"], "selected", acf_lag_max),
                         _acf(y, fitted_out["matched"], "matched", acf_lag_max)], ignore_index=True)

    return ADCCompare(
        selected=tables["selected"], matched=tables["matched"], frontier=frontier,
        fitted=fitted_out, acf=acf_out, data={"x": x, "y": y},
        settings={"k_basis": ctx["k_basis"],
                  "fourier_basis": selected.get("FFT", {}).get("n_basis"),
                  "fourier_max": max(fourier_sizes), "edf_target": adc_edf},
        adc=adc_model,
    )


def _check_methods(values, allowed, name):
    if isinstance(values, str):
        values = [values]
    bad = [v for v in values if v not in allowed]
    if bad:
        raise ValueError(f"`{name}` must be among {allowed}; got {bad}.")
    return [m for m in allowed if m in values]          # canonical order, as in R


# --------------------------------------------------------------------------------------
# Plot
# --------------------------------------------------------------------------------------
def adc_compare_plot(object: ADCCompare, type: str = "fit", which: str = "selected", dates=None):
    """Plot an :func:`adc_compare` result and return the matplotlib ``Figure``.

    ``type``: ``"fit"`` (observed and fitted curves, one panel per method), ``"acf"`` (residual
    autocorrelation with the 95% band) or ``"frontier"`` (RMSE against ``edf``; needs
    ``frontier_terms``). ``which`` is ``"selected"`` or ``"matched"`` (ignored for the frontier).
    ``dates`` optionally replaces the horizontal axis of ``type="fit"``.
    """
    import matplotlib.pyplot as plt

    if not isinstance(object, ADCCompare):
        raise TypeError("`object` must come from `adc_compare()`.")
    if type not in ("fit", "acf", "frontier"):
        raise ValueError('`type` must be "fit", "acf" or "frontier".')
    if which not in ("selected", "matched"):
        raise ValueError('`which` must be "selected" or "matched".')

    if type == "frontier":
        if object.frontier is None:
            raise ValueError("Set `frontier_terms` in `adc_compare()` to plot the frontier.")
        fig, ax = plt.subplots(figsize=(7, 4.5))
        for name in _COLORS:
            d = object.frontier[object.frontier["method"] == name]
            if len(d):
                ax.plot(d["edf"], d["rmse"], linestyle=_LINESTYLES[name], marker=_MARKERS[name],
                        color=_COLORS[name], lw=1.4, ms=5, label=name)
        ax.set(xlabel="Effective degrees of freedom", ylabel="RMSE")
        ax.legend(ncol=5, loc="lower center", bbox_to_anchor=(0.5, 1.0), frameon=False)
        _clean(ax)
        fig.tight_layout()
        return fig

    fits = object.fitted[which]
    methods = list(fits)

    if type == "acf":
        df = object.acf[object.acf["fit"] == which]
        fig, axes = plt.subplots(len(methods), 1, figsize=(7, 1.9 * len(methods)), sharex=True, squeeze=False)
        for ax, m in zip(axes[:, 0], methods):
            d = df[df["method"] == m]
            ci = d["ci"].iloc[0]
            ax.axhline(0, color="0.5", lw=0.6)
            for s in (-ci, ci):
                ax.axhline(s, color="0.6", lw=0.6, ls="--")
            ax.vlines(d["lag"], 0, d["acf"], color=_COLORS.get(m, "k"), lw=1.2)
            ax.set_ylabel("ACF")
            ax.set_title(m, loc="left", fontweight="bold", fontsize=10)
            _clean(ax)
        axes[-1, 0].set_xlabel("Lag")
        fig.tight_layout()
        return fig

    n = object.data["y"].size
    axis_values = object.data["x"] if dates is None else np.asarray(dates)
    if axis_values.size != n:
        raise ValueError("`dates` must have the same length as `x`.")
    fig, axes = plt.subplots(len(methods), 1, figsize=(8, 1.9 * len(methods)), sharex=True, squeeze=False)
    for ax, m in zip(axes[:, 0], methods):
        ax.plot(axis_values, object.data["y"], color="0.7", lw=1.2)
        ax.plot(axis_values, fits[m], color=_COLORS.get(m, "k"), lw=1.4)
        ax.set_title(m, loc="left", fontweight="bold", fontsize=10)
        ax.set_ylabel("Response")
        _clean(ax)
    fig.tight_layout()
    return fig


def _clean(ax):
    ax.spines[["top", "right"]].set_visible(False)


# --------------------------------------------------------------------------------------
# Timing, scoring, smoothness, autocorrelation
# --------------------------------------------------------------------------------------
class _single_thread:
    """Context manager pinning BLAS to one thread (needs ``threadpoolctl``; otherwise a no-op)."""

    def __init__(self, enabled: bool):
        self.ctl = None
        if enabled:
            try:
                from threadpoolctl import threadpool_limits
                self.ctl = threadpool_limits(limits=1)
            except ImportError:
                pass

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        if self.ctl is not None:
            self.ctl.restore_original_limits()


def _timed(fn, reps: int = 1) -> dict:
    """Evaluate ``fn`` ``reps`` times; return the last value and the median wall-clock seconds."""
    seconds, value = [], None
    for _ in range(max(int(reps), 1)):
        t0 = time.perf_counter()
        value = fn()
        seconds.append(time.perf_counter() - t0)
    return {"value": value, "seconds": float(np.median(seconds))}


def _smoothness(xn, fitted, y_range) -> dict:
    """Roughness, total-variation ratio and turning points of a fitted curve (see compare.R)."""
    fitted = np.asarray(fitted, float)
    n = fitted.size
    h = np.diff(xn)
    scaled = fitted / y_range
    slope = np.diff(scaled) / h
    width = (h[1:] + h[:-1]) / 2
    curvature = np.diff(slope) / width
    f_range = np.ptp(fitted)

    steps = np.diff(fitted)
    steps = np.where(np.abs(steps) <= 1e-6 * f_range, 0.0, steps)
    direction = np.sign(steps)
    direction = direction[direction != 0]

    return {
        "roughness": float(np.sum(curvature ** 2 * width)),
        "tv_ratio": float(np.sum(np.abs(np.diff(fitted))) / f_range) if f_range > 0 else np.nan,
        "turning_points": int(np.sum(np.diff(direction) != 0)),
    }


def _metric(m, key):
    """Read a metric from whatever ``adc_metrics`` returns (dict, Series, DataFrame or object)."""
    if isinstance(m, dict):
        return float(m[key])
    if isinstance(m, pd.DataFrame):
        return float(m[key].iloc[0])
    if isinstance(m, pd.Series):
        return float(m[key])
    return float(getattr(m, key))


def _score(method, y, fitted, edf, seconds, xn) -> dict:
    from adcpy import adc_metrics

    m = adc_metrics(y, fitted, edf=edf)
    s = _smoothness(xn, fitted, np.ptp(y))
    return {
        "method": method, "edf": _metric(m, "edf"), "rmse": _metric(m, "rmse"),
        "rel_error": _metric(m, "rel_error"), "ccc": _metric(m, "ccc"), "aic": _metric(m, "aic"),
        "roughness": s["roughness"], "tv_ratio": s["tv_ratio"],
        "turning_points": s["turning_points"], "seconds": seconds,
    }


def _acf(y, fitted_dict, label, lag_max) -> pd.DataFrame:
    n = len(y)
    lag_max = int(min(lag_max, n - 1))
    ci = float(__import__("scipy.stats", fromlist=["norm"]).norm.ppf(0.975) / np.sqrt(n))
    frames = []
    for m, f in fitted_dict.items():
        r = np.asarray(y, float) - np.asarray(f, float)
        r = r - r.mean()
        c0 = np.sum(r * r) / n
        acf = np.array([np.sum(r[: n - k] * r[k:]) / n / c0 if c0 > 0 else np.nan
                        for k in range(1, lag_max + 1)])       # R's acf(): biased, /n
        frames.append(pd.DataFrame({"method": m, "fit": label, "lag": np.arange(1, lag_max + 1),
                                    "acf": acf, "ci": ci}))
    return pd.concat(frames, ignore_index=True)


# --------------------------------------------------------------------------------------
# Natural cubic smoothing spline (Reinsch / Demmler-Reinsch form), GCV
# --------------------------------------------------------------------------------------
def _nknots_smspl(n: int) -> int:
    """Number of knots R's ``smooth.spline`` uses (``stats:::.nknots.smspl``)."""
    if n < 50:
        return n
    a1, a2, a3, a4 = np.log2(50), np.log2(100), np.log2(140), np.log2(200)
    if n < 200:
        v = 2 ** (a1 + (a2 - a1) * (n - 50) / 150)
    elif n < 800:
        v = 2 ** (a2 + (a3 - a2) * (n - 200) / 600)
    elif n < 3200:
        v = 2 ** (a3 + (a4 - a3) * (n - 800) / 2400)
    else:
        v = 200 + (n - 3200) ** 0.2
    return int(v)


class _SmoothingSpline:
    """Minimizes ``sum (y - f)^2 + lam * integral f''^2`` over natural cubic splines with knots at ``x``.

    With ``K = Q R^-1 Q'`` (Green & Silverman) the fit is ``(I + lam K)^-1 y``; an eigendecomposition
    of ``K`` makes the fit, residual sum of squares and effective df cheap for any ``lam``.
    The cost is one dense ``n x n`` eigendecomposition per instance.
    """

    def __init__(self, x, y):
        x = np.asarray(x, float)
        self.n = n = x.size
        if n > 4000:
            warnings.warn("The dense smoothing-spline solver is slow for n > 4000.", RuntimeWarning, stacklevel=3)
        xs = (x - x[0]) / (x[-1] - x[0])
        h = np.diff(xs)
        Q = np.zeros((n, n - 2))
        idx = np.arange(n - 2)
        Q[idx, idx] = 1 / h[:-1]
        Q[idx + 1, idx] = -1 / h[:-1] - 1 / h[1:]
        Q[idx + 2, idx] = 1 / h[1:]
        R = np.diag((h[:-1] + h[1:]) / 3) + np.diag(h[1:-1] / 6, 1) + np.diag(h[1:-1] / 6, -1)
        K = Q @ np.linalg.solve(R, Q.T)
        d, V = np.linalg.eigh((K + K.T) / 2)
        self.d = np.clip(d, 0.0, None)
        self.d[:2] = 0.0                                   # linear functions are unpenalized
        self.V = V
        self.y = np.asarray(y, float)
        self.z = V.T @ self.y
        self.cap = float(max(_nknots_smspl(n), 3))         # df limit, as R's reduced knot set

    def _shrink(self, loglam):
        return 1.0 / (1.0 + 10.0 ** loglam * self.d)

    def edf(self, loglam):
        return float(np.sum(self._shrink(loglam)))

    def rss(self, loglam):
        s = self._shrink(loglam)
        return float(np.sum(((1 - s) * self.z) ** 2))

    def fitted(self, loglam):
        return self.V @ (self._shrink(loglam) * self.z)

    def _bounds(self):
        pos = self.d[self.d > 1e-12 * self.d.max()]
        return -np.log10(self.d.max()) - 6.0, -np.log10(pos.min()) + 6.0

    def loglam_for_edf(self, target):
        """log10(lam) whose edf equals ``target`` (clamped to [2, cap]); edf decreases with lam."""
        target = float(np.clip(target, 2.0, self.cap))
        lo, hi = self._bounds()
        for _ in range(100):
            mid = (lo + hi) / 2
            lo, hi = (mid, hi) if self.edf(mid) > target else (lo, mid)
        return (lo + hi) / 2

    def fit_gcv(self) -> dict:
        lo, _ = self._bounds()
        lo = max(lo, self.loglam_for_edf(self.cap))        # honour the df cap
        _, hi = self._bounds()
        n = self.n

        def gcv(ll):
            return n * self.rss(ll) / (n - self.edf(ll)) ** 2

        grid = np.linspace(lo, hi, 80)
        best = grid[int(np.argmin([gcv(g) for g in grid]))]
        step = grid[1] - grid[0]
        r = minimize_scalar(gcv, bounds=(max(lo, best - step), min(hi, best + step)),
                            method="bounded", options={"xatol": 1e-6})
        ll = r.x if gcv(r.x) <= gcv(best) else best
        return {"fitted": self.fitted(ll), "edf": self.edf(ll), "loglam": ll}

    def fit_edf(self, target) -> dict:
        ll = self.loglam_for_edf(target)
        return {"fitted": self.fitted(ll), "edf": self.edf(ll), "loglam": ll}


# --------------------------------------------------------------------------------------
# Penalized cubic B-spline ("GAM" via REML, "scasm" via non-negative least squares)
# --------------------------------------------------------------------------------------
class _PenalizedBSpline:
    """``k`` cubic B-splines on evenly spaced knots (extended beyond the range, as mgcv's ``bs``) with
    the integrated squared second-derivative penalty."""

    def __init__(self, ctx, nonneg: bool):
        x, k = ctx["x"], int(ctx["k_basis"])
        self.y, self.n, self.k, self.nonneg = ctx["y"], ctx["n"], k, nonneg
        lo, hi = float(x.min()), float(x.max())
        h = (hi - lo) / (k - 3)
        t = lo + (np.arange(k + 4) - 3) * h
        t[3], t[k] = lo, hi
        X = BSpline.design_matrix(x, t, 3).toarray()
        # exact penalty: second derivatives are piecewise linear -> 3-point Gauss-Legendre per interval
        gl_x, gl_w = np.polynomial.legendre.leggauss(3)
        B2 = BSpline(t, np.eye(k), 3).derivative(2)
        S = np.zeros((k, k))
        for a, b in zip(t[3:k], t[4:k + 1]):
            pts = 0.5 * (b - a) * gl_x + 0.5 * (b + a)
            D = B2(pts)
            S += (D * (0.5 * (b - a) * gl_w)[:, None]).T @ D
        S = (S + S.T) / 2
        # scale the penalty like mgcv so that the smoothing-parameter range is data independent
        S *= np.linalg.norm(X, "fro") ** 2 / np.linalg.norm(S, "fro") / k
        self.X, self.S = X, S
        self.A = X.T @ X
        self.Xty = X.T @ self.y
        e, U = np.linalg.eigh(S)
        keep = e > 1e-10 * e.max()
        self.rankS = int(keep.sum())
        self.Mp = k - self.rankS                           # null-space dimension (2)
        self.Lt = np.sqrt(e[keep])[:, None] * U[:, keep].T  # S = Lt' Lt

    # -- unconstrained (GAM) ---------------------------------------------------------
    def _solve(self, loglam):
        lam = 10.0 ** loglam
        M = self.A + lam * self.S
        beta = np.linalg.solve(M, self.Xty)
        return lam, M, beta

    def _gam_edf(self, loglam):
        lam, M, _ = self._solve(loglam)
        return float(np.trace(np.linalg.solve(M, self.A)))

    def _reml(self, loglam):
        lam, M, beta = self._solve(loglam)
        resid = self.y - self.X @ beta
        dp = resid @ resid + lam * beta @ self.S @ beta
        sign, logdet = np.linalg.slogdet(M)
        return (self.n - self.Mp) * np.log(dp / (self.n - self.Mp)) + logdet - self.rankS * loglam * np.log(10)

    def _gam_fit(self, loglam):
        _, _, beta = self._solve(loglam)
        return {"fitted": self.X @ beta, "edf": self._gam_edf(loglam), "loglam": loglam}

    # -- non-negative (scasm stand-in) ---------------------------------------------------
    def _nn_solve(self, loglam):
        lam = 10.0 ** loglam
        Xa = np.vstack([self.X, np.sqrt(lam) * self.Lt])
        ya = np.concatenate([self.y, np.zeros(self.Lt.shape[0])])
        beta, _ = nnls(Xa, ya, maxiter=50 * self.k)
        return lam, beta

    def _nn_edf(self, loglam, beta=None):
        lam, b = self._nn_solve(loglam) if beta is None else (10.0 ** loglam, beta)
        act = b > 0
        if not act.any():
            return 0.0
        Aa, Sa = self.A[np.ix_(act, act)], self.S[np.ix_(act, act)]
        return float(np.trace(np.linalg.solve(Aa + lam * Sa, Aa)))

    def _nn_fit(self, loglam):
        lam, beta = self._nn_solve(loglam)
        return {"fitted": self.X @ beta, "edf": self._nn_edf(loglam, beta), "loglam": loglam}

    # -- public ------------------------------------------------------------------------
    LOGLAM = (-10.0, 8.0)

    def fit_edf_function(self):
        return self._nn_edf if self.nonneg else self._gam_edf

    def fit_at(self, loglam):
        return self._nn_fit(loglam) if self.nonneg else self._gam_fit(loglam)

    def fit_reml(self):
        grid = np.linspace(*self.LOGLAM, 37)
        vals = [self._reml(g) for g in grid]
        best = grid[int(np.argmin(vals))]
        step = grid[1] - grid[0]
        r = minimize_scalar(self._reml, bounds=(best - step, best + step), method="bounded",
                            options={"xatol": 1e-4})
        return self._gam_fit(r.x if self._reml(r.x) <= min(vals) else best)

    def fit_gcv(self):
        def gcv(ll):
            f = self._nn_fit(ll)
            rss = float(np.sum((self.y - f["fitted"]) ** 2))
            return self.n * rss / max(self.n - f["edf"], 1e-8) ** 2

        grid = np.linspace(*self.LOGLAM, 19)
        vals = [gcv(g) for g in grid]
        best = grid[int(np.argmin(vals))]
        step = grid[1] - grid[0]
        r = minimize_scalar(gcv, bounds=(best - step, best + step), method="bounded", options={"xatol": 1e-3})
        return self._nn_fit(r.x if gcv(r.x) <= min(vals) else best)


def _from_penalized(run) -> dict:
    v = run["value"]
    return {"fitted": np.asarray(v["fitted"], float), "edf": float(v["edf"]), "seconds": run["seconds"]}


def _match_loglam(edf_fn, target, interval=(-10.0, 8.0), points=19):
    """log10(lam) at which the model edf is closest to ``target`` (coarse grid, then bounded refinement)."""
    gap = lambda ll: abs(edf_fn(ll) - target)
    grid = np.linspace(*interval, points)
    g = [gap(v) for v in grid]
    best = grid[int(np.argmin(g))]
    step = grid[1] - grid[0]
    r = minimize_scalar(gap, bounds=(max(interval[0], best - step), min(interval[1], best + step)),
                        method="bounded", options={"xatol": 0.05 / 10})
    return r.x if gap(r.x) <= min(g) else best


# --------------------------------------------------------------------------------------
# Fourier regression
# --------------------------------------------------------------------------------------
def _fourier_fit(ctx, n_basis: int) -> dict:
    harmonics = np.arange(1, (n_basis - 1) // 2 + 1)
    angle = np.outer(2 * np.pi * ctx["xn"], harmonics)
    design = np.column_stack([np.ones(ctx["n"]), np.sin(angle), np.cos(angle)])
    coef, _, rank, _ = np.linalg.lstsq(design, ctx["y"], rcond=1e-7)
    return {"fitted": design @ coef, "rank": int(rank)}


def _fourier_select(ctx) -> int:
    sizes = ctx["fourier_sizes"]
    gcv = []
    for k in sizes:
        fit = _fourier_fit(ctx, k)
        gcv.append(ctx["n"] * np.sum((ctx["y"] - fit["fitted"]) ** 2) / (ctx["n"] - fit["rank"]) ** 2)
    return int(sizes[int(np.argmin(gcv))])


# --------------------------------------------------------------------------------------
# One method at a target edf
# --------------------------------------------------------------------------------------
def _at_edf(method, target, ctx, reps: int = 1, timed: bool = True) -> dict:
    if method == "spline":
        def make():
            if timed:
                sm = _SmoothingSpline(ctx["x"], ctx["y"])
            else:                                          # frontier: reuse the eigenbasis
                sm = ctx["cache"].setdefault("spline", _SmoothingSpline(ctx["x"], ctx["y"]))
            return sm.fit_edf(target)
        run = _timed(make, reps if timed else 1)
        return {"fitted": run["value"]["fitted"], "edf": run["value"]["edf"], "seconds": run["seconds"]}

    if method in ("gam", "scasm"):
        nonneg = method == "scasm"
        # Smoothing parameter search is excluded from the reported time, as in R.
        model = _PenalizedBSpline(ctx, nonneg)
        ll = _match_loglam(model.fit_edf_function(), target)
        return _from_penalized(_timed(lambda: model.fit_at(ll), reps if timed else 1))

    if method == "fft":
        size = int(max(1, 2 * np.floor(target / 2) + 1))
        run = _timed(lambda: _fourier_fit(ctx, size), reps if timed else 1)
        return {"fitted": run["value"]["fitted"], "edf": float(run["value"]["rank"]), "seconds": run["seconds"]}

    raise ValueError(f"Unknown method {method!r}.")
