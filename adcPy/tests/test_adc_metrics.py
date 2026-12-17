"""Port of test-adc_metrics.R."""
import warnings

import numpy as np
import pytest

from adcpy import adc, adc_metrics
from helpers import make_adc_data

Y = np.array([1, 2, 3, 4, 5.0])
FIT = np.array([1, 2, 3, 4, 6.0])
# residuals 0,0,0,0,-1: ss_res = 1, ss_tot = 10, sum(y^2) = 55, n = 5
LOG = np.log(0.2)
NAN = np.isnan


def test_structure_and_integer_input():
    res = adc_metrics(Y, FIT)
    assert list(res) == ["mse", "rmse", "mae", "max_error", "rel_error", "r.squared", "adj.r.squared", "aic",
                         "bic", "edf", "gcv", "ccc", "pearson.rho", "bias.correct"]
    assert all(isinstance(v, float) for v in res.values())
    assert adc_metrics(np.arange(1, 6), np.array([1, 2, 3, 4, 6]))["mse"] == pytest.approx(0.2)


def test_error_measures():
    r = adc_metrics(Y, FIT)
    assert (r["mse"], r["mae"], r["max_error"], r["r.squared"]) == pytest.approx((0.2, 0.2, 1, 0.9))
    assert r["rmse"] == pytest.approx(np.sqrt(0.2)) and r["rel_error"] == pytest.approx(np.sqrt(1 / 55))


def test_perfect_fit_and_negative_r2():
    r = adc_metrics(Y, Y)
    for k in ("mse", "rmse", "mae", "max_error", "rel_error"):
        assert r[k] == 0
    for k in ("r.squared", "ccc", "pearson.rho", "bias.correct"):
        assert r[k] == pytest.approx(1)
    r = adc_metrics(np.arange(1, 6), np.arange(5, 0, -1))
    assert r["r.squared"] == pytest.approx(-3) and r["pearson.rho"] == pytest.approx(-1) and r["ccc"] == pytest.approx(-1)


def test_ccc():
    r = adc_metrics(Y, FIT)  # var(y) = 2, var(fit) = 2.96, cov = 2.4, mean difference = 0.2
    assert r["ccc"] == pytest.approx(2 * 2.4 / (2 + 2.96 + 0.2**2)) and r["ccc"] == pytest.approx(0.96)
    assert r["pearson.rho"] == pytest.approx(2.4 / np.sqrt(2 * 2.96))
    assert r["bias.correct"] == pytest.approx(r["ccc"] / r["pearson.rho"])
    rng = np.random.default_rng(1)
    y = rng.normal(5, 2, 60); f = 0.8 * y + 0.7 + rng.normal(scale=0.5, size=60)
    my, mf = y.mean(), f.mean()
    want = 2 * np.mean((y - my) * (f - mf)) / (np.mean((y - my) ** 2) + np.mean((f - mf) ** 2) + (my - mf) ** 2)
    r = adc_metrics(y, f)
    assert r["ccc"] == pytest.approx(want) and r["pearson.rho"] == pytest.approx(np.corrcoef(y, f)[0, 1])
    assert r["ccc"] == pytest.approx(r["pearson.rho"] * r["bias.correct"]) and r["ccc"] <= 1
    r = adc_metrics(Y, Y + 1)  # a constant shift costs CCC but not Pearson rho
    assert (r["pearson.rho"], r["ccc"], r["bias.correct"], r["mse"], r["r.squared"]) == pytest.approx((1, 0.8, 0.8, 1, 0.5))


def test_constant_fit_warns_and_gives_nan_correlations():
    with pytest.warns(RuntimeWarning, match="`fitted_values` is constant"):
        r = adc_metrics(Y, np.full(5, 3.0))
    assert NAN(r["ccc"]) and NAN(r["pearson.rho"]) and NAN(r["bias.correct"])
    assert (r["mse"], r["r.squared"], r["max_error"]) == pytest.approx((2, 0, 2))
    assert r["rel_error"] == pytest.approx(np.sqrt(10 / 55))


def test_parameter_count_options():
    r = adc_metrics(Y, FIT)
    assert all(NAN(r[k]) for k in ("adj.r.squared", "aic", "bic", "edf", "gcv"))
    r = adc_metrics(Y, FIT, n_params=2)
    assert r["adj.r.squared"] == pytest.approx(1 - 0.1 * 4 / 3)
    assert r["aic"] == pytest.approx(5 * LOG + 4) and r["bic"] == pytest.approx(5 * LOG + 2 * np.log(5))
    assert r["edf"] == 2 and r["gcv"] == pytest.approx(5 * 1 / 9)
    r = adc_metrics(Y, FIT, edf=2.5)
    assert r["adj.r.squared"] == pytest.approx(1 - 0.1 * 4 / 2.5) and r["aic"] == pytest.approx(5 * LOG + 5)
    assert r["bic"] == pytest.approx(5 * LOG + 2.5 * np.log(5)) and r["gcv"] == pytest.approx(0.8)
    r = adc_metrics(Y, FIT, n_params=2, edf=2.5)  # n_params for AIC/BIC/adjusted R2, edf for GCV
    assert r["adj.r.squared"] == pytest.approx(1 - 0.1 * 4 / 3) and r["aic"] == pytest.approx(5 * LOG + 4)
    assert r["bic"] == pytest.approx(5 * LOG + 2 * np.log(5)) and r["edf"] == 2.5 and r["gcv"] == pytest.approx(5 / 2.5**2)
    a, b = adc_metrics(Y, FIT, n_params=2), adc_metrics(Y, FIT, edf=2)
    assert a == pytest.approx(b)
    r = adc_metrics(Y, FIT, n_params=0)
    assert r["adj.r.squared"] == pytest.approx(1 - 0.1 * 4 / 5) and r["aic"] == pytest.approx(5 * LOG)
    assert r["bic"] == pytest.approx(5 * LOG) and r["gcv"] == pytest.approx(5 / 25)
    assert adc_metrics(Y, FIT, edf=0) == pytest.approx(r)
    base = adc_metrics(Y, FIT)
    for with_ in (adc_metrics(Y, FIT, n_params=1), adc_metrics(Y, FIT, edf=1.5)):
        for k in ("mse", "rmse", "mae", "max_error", "rel_error", "r.squared", "ccc", "pearson.rho", "bias.correct"):
            assert with_[k] == pytest.approx(base[k])
    assert adc_metrics(Y, FIT, n_params=4)["adj.r.squared"] == pytest.approx(1 - 0.1 * 4 / 1)
    adc_metrics(Y, FIT, edf=4.9)


def test_perfect_fit_information_criteria():
    for kw in (dict(n_params=1), dict(edf=1.5)):
        with pytest.warns(RuntimeWarning, match="perfect fit"):
            r = adc_metrics(Y, Y, **kw)
        assert r["aic"] == -np.inf and r["bic"] == -np.inf
    assert r["adj.r.squared"] == pytest.approx(1) and r["gcv"] == 0
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        adc_metrics(Y, Y)


def test_validation():
    # y: (y, fitted_values, message) -- fitted_values only needs to be plausible
    for y, msg in (("a", "`y` must be a numeric vector"), (np.arange(6).reshape(2, 3), "`y` must be a numeric vector"),
                   (None, "`y` must be a numeric vector"), ([1.0], "length >= 2"), ([], "length >= 2"),
                   ([1, np.nan, 3], "`y`.*finite"), ([1, np.inf, 3], "`y`.*finite")):
        with pytest.raises(ValueError, match=msg):
            adc_metrics(y, [1, 2, 3])
    for yhat, msg in (("a", "`fitted_values` must be a numeric vector"),
                      (np.arange(4).reshape(2, 2), "`fitted_values` must be a numeric vector"),
                      ([1, np.nan, 3], "`fitted_values`.*finite"), ([1, -np.inf, 3], "`fitted_values`.*finite")):
        with pytest.raises(ValueError, match=msg):
            adc_metrics([1, 2, 3], yhat)
    for a, b in (([1, 2, 3], [1, 2]), ([1, 2], [1, 2, 3])):
        with pytest.raises(ValueError, match="same length"):
            adc_metrics(a, b)
    for bad in (-1, 1.5, np.nan, np.inf, "a", [1, 2]):
        with pytest.raises(ValueError, match="`n_params` must be NULL or a non-negative integer"):
            adc_metrics(Y, FIT, n_params=bad)
    for v in (5, 10):
        with pytest.raises(ValueError, match="`n_params` must be less than `length\\(y\\)`"):
            adc_metrics(Y, FIT, n_params=v)
    for bad in (-0.1, 5, 6, np.nan, np.inf, "a", [1, 2]):
        with pytest.raises(ValueError, match="`edf` must be NULL or a number with 0 <= edf < length\\(y\\)"):
            adc_metrics(Y, FIT, edf=bad)
    with pytest.raises(ValueError, match="`y` is constant"):
        adc_metrics(np.full(5, 2.0), Y)


def test_works_on_adc_output():
    x, y = make_adc_data(n=150)
    fit = adc(x, y, n_terms=2)
    r = adc_metrics(y, fit.fitted_values, edf=fit.edf)
    assert all(np.isfinite(list(r.values()))) and r["r.squared"] <= 1 and r["ccc"] <= 1 + 1e-12
    assert r["edf"] == pytest.approx(fit.edf)
    rn = adc_metrics(y, fit.fitted_values, n_params=5 * len(fit.coefficients))
    assert np.isfinite(rn["aic"]) and rn["rmse"] == pytest.approx(r["rmse"])
