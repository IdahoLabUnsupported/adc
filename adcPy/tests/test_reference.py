"""Compare against values produced by the R implementation.

Generate ``tests/reference/reference.json`` with::

    Rscript tests/reference/make_reference.R <dir-with-R-sources>

The tests are skipped until that file exists. Deterministic pieces (design matrix, varpro,
ridge, bounds, normalization, metrics) must agree tightly; optimizer outputs are compared with
looser tolerances because the solvers differ (minpack.lm LM vs SciPy TRF).
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from adcpy import (
    adc, adc_bounds, adc_metrics, adc_normalize, design_matrix, ridge, varpro,
)

REF = Path(__file__).parent / "reference" / "reference.json"
pytestmark = pytest.mark.skipif(not REF.exists(), reason="run make_reference.R to create reference.json")


@pytest.fixture(scope="module")
def ref():
    return json.loads(REF.read_text())


def _mat(m):
    return np.asarray(m["data"], float).reshape(m["dim"], order="F")


def _f(v):
    return np.atleast_1d(np.asarray(v, float))


def test_inputs_match(ref):
    x = np.linspace(0, 10, 200)
    np.testing.assert_allclose(_f(ref["x"]), x, rtol=1e-12)


def test_design_matrix(ref):
    X = design_matrix(_f(ref["x"]), _f(ref["pars"]))
    np.testing.assert_allclose(X, _mat(ref["design"]), rtol=1e-8, atol=1e-12)


def test_normalize_and_bounds(ref):
    xn, yn, s = adc_normalize(_f(ref["x"]), _f(ref["y"]))
    np.testing.assert_allclose(xn, _f(ref["normalize"]["x"]), rtol=1e-10)
    np.testing.assert_allclose(yn, _f(ref["normalize"]["y"]), rtol=1e-10)
    for k in ("x_offset", "x_scale", "y_offset", "y_scale"):
        np.testing.assert_allclose(getattr(s, k), ref["normalize"]["scaling"][k], rtol=1e-10)
    b = adc_bounds(xn, 2, minpeakdistance=3)
    np.testing.assert_allclose(b.lower, _f(ref["bounds2"]["lower"]), rtol=1e-10)
    np.testing.assert_allclose(b.upper, _f(ref["bounds2"]["upper"]), rtol=1e-10)


def test_ridge_and_varpro(ref):
    xn, yn = _f(ref["normalize"]["x"]), _f(ref["normalize"]["y"])
    p = _f(ref["pars_n"])
    X = design_matrix(xn, p)
    for key, kw in (("nonneg_noint", dict(intercept=False, nonnegative=True)),
                    ("free_int", dict(intercept=True, nonnegative=False))):
        r = ridge(yn, X, alpha=0.01, **kw)
        np.testing.assert_allclose(r.coefficients, _f(ref["ridge"][key]["coefficients"]), rtol=1e-6, atol=1e-10)
        np.testing.assert_allclose(r.intercept, ref["ridge"][key]["intercept"], rtol=1e-6, atol=1e-10)
        np.testing.assert_allclose(varpro(p, xn, yn, alpha=0.01, **kw), _f(ref["varpro"][key]), rtol=1e-6, atol=1e-10)


def test_metrics(ref):
    yn, fit = _f(ref["normalize"]["y"]), _f(ref["metrics"]["input"])
    for key, kw in (("plain", {}), ("params", dict(n_params=3, edf=2.5))):
        got = adc_metrics(yn, fit, **kw)
        want = ref["metrics"][key]
        for name, value in want.items():
            exp = np.nan if value in ("NA", "NaN", None) else float(np.atleast_1d(value)[0])
            np.testing.assert_allclose(got[name], exp, rtol=1e-8, atol=1e-12, equal_nan=True, err_msg=name)


@pytest.mark.parametrize("key", ["fit_given", "fit_auto"])
def test_full_fit_agrees_within_solver_tolerance(ref, key):
    x, y = _f(ref["x"]), _f(ref["y"])
    r = ref[key]
    if key == "fit_given":
        start = pd.DataFrame({k: _f(v) for k, v in r["start"].items()})
        fit = adc(x, y, start=start)
    else:
        fit = adc(x, y, n_terms=2)
    rc = pd.DataFrame({k: _f(v) for k, v in r["coefficients"].items()})
    # final objective: Python must not be materially worse than R
    assert fit.sse["final"] <= float(np.atleast_1d(r["sse"]["final"])[0]) * 1.05 + 1e-12
    np.testing.assert_allclose(fit.fitted_values, _f(r["fitted"]), atol=5e-3 * np.ptp(y))
    np.testing.assert_allclose(fit.edf, float(np.atleast_1d(r["edf"])[0]), rtol=0.05)
    np.testing.assert_allclose(
        fit.coefficients[rc.columns].to_numpy(), rc.to_numpy(), rtol=0.05, atol=0.02
    )
