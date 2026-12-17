"""Port of test-regression.R (ridge() and varpro())."""
import warnings

import numpy as np
import pytest

from adcpy import design_matrix, ridge, varpro
from helpers import make_adc_data, make_emg_data

TRUE_ADC = [5, 10, 0.35, 0.1, 55, 12, 0.3, 0.12]
TRUE_EMG = [30, 4, 0.10, 70, 5, 0.12]
OFF_ADC = [6, 9, 0.40, 0.09, 54, 13, 0.28, 0.13]


@pytest.fixture()
def rd():
    rng = np.random.default_rng(1)
    X = rng.uniform(size=(100, 2))
    y = X @ [1, 2] + rng.normal(scale=0.01, size=100)
    return X, y


def closed_form(X, y, alpha):
    return np.linalg.solve(X.T @ X + alpha * np.eye(X.shape[1]), X.T @ y)


# ---- ridge ----------------------------------------------------------------------------------
def test_ridge_structure_and_defaults(rd):
    X, y = rd
    fit = ridge(y, X)
    assert np.ndim(fit.intercept) == 0 and fit.coefficients.shape == (2,) and fit.coefficients.dtype == float
    a, b = ridge(y, X), ridge(y, X, alpha=0.01, intercept=True, nonnegative=True)
    np.testing.assert_allclose(a.coefficients, b.coefficients)
    assert a.intercept == pytest.approx(b.intercept)


def test_ridge_closed_forms(rd):
    X, y = rd
    a = 0.05
    fit = ridge(y, X, alpha=a, intercept=False, nonnegative=False)
    np.testing.assert_allclose(fit.coefficients, closed_form(X, y, a), rtol=1e-6)
    Xc = X - X.mean(0)
    beta = closed_form(Xc, y - y.mean(), a)
    fit = ridge(y, X, alpha=a, intercept=True, nonnegative=False)
    np.testing.assert_allclose(fit.coefficients, beta, rtol=1e-6)
    assert fit.intercept == pytest.approx(y.mean() - X.mean(0) @ beta, rel=1e-6)


def test_ridge_zero_intercept_exactly(rd):
    X, y = rd
    assert ridge(y, X, intercept=False).intercept == 0
    assert ridge(y, X, intercept=False, nonnegative=False).intercept == 0


def test_ridge_recovers_known_values_with_tiny_penalty(rd):
    X, _ = rd
    y = X @ [1, 2]
    np.testing.assert_allclose(ridge(y, X, alpha=1e-10, intercept=False).coefficients, [1, 2], rtol=1e-4)
    fit = ridge(y + 5, X, alpha=1e-10, intercept=True)
    assert fit.intercept == pytest.approx(5, rel=1e-4)
    np.testing.assert_allclose(fit.coefficients, [1, 2], rtol=1e-4)


@pytest.mark.parametrize("nn", [True, False])
def test_ridge_shift_and_scale_equivariance(rd, nn):
    X, y = rd
    base = ridge(y, X, nonnegative=nn)
    sh = ridge(y + 7, X, nonnegative=nn)
    assert sh.intercept == pytest.approx(base.intercept + 7, rel=1e-6)
    np.testing.assert_allclose(sh.coefficients, base.coefficients, rtol=1e-6)
    sc = ridge(10 * y, X, nonnegative=nn)
    assert sc.intercept == pytest.approx(10 * base.intercept, rel=1e-6)
    np.testing.assert_allclose(sc.coefficients, 10 * base.coefficients, rtol=1e-6)


def test_ridge_nonnegative_and_shrinkage(rd):
    X, _ = rd
    y = X @ [1, -2]
    assert np.any(ridge(y, X, intercept=False, nonnegative=False).coefficients < 0)
    assert np.all(ridge(y, X, intercept=False, nonnegative=True).coefficients >= 0)
    _, y2 = rd
    nn = ridge(y2, X, intercept=False, nonnegative=True)
    free = ridge(y2, X, intercept=False, nonnegative=False)
    np.testing.assert_allclose(nn.coefficients, free.coefficients, rtol=1e-6)
    s = ridge(y2, X, alpha=1e-6, intercept=False, nonnegative=False)
    l = ridge(y2, X, alpha=50, intercept=False, nonnegative=False)
    assert np.sum(l.coefficients**2) < np.sum(s.coefficients**2)
    assert np.sum(ridge(y2, X, alpha=50).coefficients ** 2) < np.sum(ridge(y2, X, alpha=1e-6).coefficients ** 2)


def test_ridge_collinear_and_single_column(rd):
    X, y = rd
    X3 = np.column_stack([X, X[:, 0]])
    for nn in (True, False):
        fit = ridge(y, X3, nonnegative=nn)
        assert fit.coefficients.shape == (3,) and np.all(np.isfinite(fit.coefficients))
    fit = ridge(y, X[:, [0]])
    assert fit.coefficients.shape == (1,) and np.isfinite(fit.intercept)


def test_ridge_dropped_columns(rd):
    X, y = rd
    X3 = np.column_stack([X, np.zeros(100)])
    with pytest.warns(RuntimeWarning, match="All-zero columns 3 in `X` were dropped"):
        fit = ridge(y, X3, intercept=False, nonnegative=False)
    assert fit.coefficients.shape == (3,) and fit.coefficients[2] == 0
    ref = ridge(y, X, intercept=False, nonnegative=False)
    np.testing.assert_allclose(fit.coefficients[:2], ref.coefficients)

    y3 = X @ [1, 2] + 3
    with warnings.catch_warnings():  # a constant nonzero column is a valid regressor without an intercept
        warnings.simplefilter("error")
        fit = ridge(y3, np.column_stack([X, np.ones(100)]), alpha=1e-10, intercept=False, nonnegative=False)
    np.testing.assert_allclose(fit.coefficients, [1, 2, 3], rtol=1e-4)

    with pytest.warns(RuntimeWarning, match="Constant columns 3 in `X` were dropped"):
        fit = ridge(y, np.column_stack([X, np.ones(100)]), intercept=True, nonnegative=False)
    ref = ridge(y, X, intercept=True, nonnegative=False)
    assert fit.coefficients[2] == 0
    np.testing.assert_allclose(fit.coefficients[:2], ref.coefficients)
    assert fit.intercept == pytest.approx(ref.intercept)

    with pytest.warns(RuntimeWarning, match="Constant columns 1, 4"):
        fit = ridge(y, np.column_stack([np.zeros(100), X, np.zeros(100)]), intercept=True)
    np.testing.assert_array_equal(fit.coefficients[[0, 3]], [0, 0])


def test_ridge_all_columns_dropped():
    y = np.random.default_rng(2).normal(size=10)
    with pytest.warns(RuntimeWarning, match="All-zero columns 1, 2"):
        fit = ridge(y, np.zeros((10, 2)), intercept=False)
    np.testing.assert_array_equal(fit.coefficients, [0, 0])
    assert fit.intercept == 0
    with pytest.warns(RuntimeWarning, match="Constant columns 1, 2"):
        fit = ridge(y, np.ones((10, 2)), intercept=True)
    np.testing.assert_array_equal(fit.coefficients, [0, 0])
    assert fit.intercept == pytest.approx(y.mean())


def test_ridge_validation(rd):
    X, y = rd
    for bad in (0, -1, np.nan, [0.1, 0.2], "a"):
        with pytest.raises(ValueError, match="`alpha`"):
            ridge(y, X, alpha=bad)
    for bad in ("yes", np.nan, 1):
        with pytest.raises(ValueError, match="`intercept`"):
            ridge(y, X, intercept=bad)
    for bad in (np.nan, 1):
        with pytest.raises(ValueError, match="`nonnegative`"):
            ridge(y, X, nonnegative=bad)
    msg = "`X` must be a finite numeric matrix"
    Xna, Xinf = X.copy(), X.copy()
    Xna[0, 0], Xinf[1, 1] = np.nan, np.inf
    for bad in (X[:, 0], np.full((100, 2), "a"), np.empty((100, 0)), Xna, Xinf):
        with pytest.raises(ValueError, match=msg):
            ridge(y, bad)
    msg = "`y` must be a finite numeric vector"
    yna, yinf = y.copy(), y.copy()
    yna[0], yinf[0] = np.nan, np.inf
    for bad in (y[1:], "a", y.reshape(-1, 1), yna, yinf):
        with pytest.raises(ValueError, match=msg):
            ridge(bad, X)
    with pytest.raises(ValueError, match="`X` must be a finite numeric matrix"):  # X is checked before y
        ridge("a", np.arange(1, 4))


# ---- varpro ---------------------------------------------------------------------------------
def test_varpro_basic_properties():
    x, y = make_adc_data(n=120)
    r = varpro(TRUE_ADC, x, y)
    assert r.shape == (120,) and r.dtype == float and np.all(np.isfinite(r))
    x, y = make_adc_data()
    assert np.sqrt(np.mean(varpro(TRUE_ADC, x, y, alpha=1e-10) ** 2)) < 1e-6
    xe, ye = make_emg_data()
    assert np.sqrt(np.mean(varpro(TRUE_EMG, xe, ye, family="emg", alpha=1e-10) ** 2)) < 1e-6
    good = np.sum(varpro(TRUE_ADC, x, y, alpha=1e-10) ** 2)
    bad = np.sum(varpro(OFF_ADC, x, y, alpha=1e-10) ** 2)
    assert good < bad


def test_varpro_matches_direct_ridge_residuals():
    x, y = make_adc_data()
    X = design_matrix(x, OFF_ADC)
    a = 0.05
    want = y - X @ closed_form(X, y, a)
    np.testing.assert_allclose(varpro(OFF_ADC, x, y, alpha=a, intercept=False, nonnegative=False), want, rtol=1e-6, atol=1e-10)
    y1 = y + 1
    Xc = X - X.mean(0)
    beta = closed_form(Xc, y1 - y1.mean(), a)
    b0 = y1.mean() - X.mean(0) @ beta
    np.testing.assert_allclose(varpro(OFF_ADC, x, y1, alpha=a, intercept=True, nonnegative=False), y1 - b0 - X @ beta, rtol=1e-6, atol=1e-10)
    fit = ridge(y, X, alpha=0.01, intercept=True, nonnegative=True)
    np.testing.assert_allclose(varpro(OFF_ADC, x, y), y - fit.intercept - X @ fit.coefficients)


def test_varpro_passes_family_and_unit_area():
    x, y = make_emg_data()
    pars = [31, 4.5, 0.09, 69, 5.5, 0.13]
    for ua in (True, False):
        X = design_matrix(x, pars, family="emg", unit_area=ua)
        fit = ridge(y, X)
        np.testing.assert_allclose(varpro(pars, x, y, family="emg", unit_area=ua), y - fit.intercept - X @ fit.coefficients)


def test_varpro_defaults():
    x, y = make_adc_data(n=120)
    np.testing.assert_allclose(
        varpro(OFF_ADC, x, y),
        varpro(OFF_ADC, x, y, family="adc", unit_area=True, alpha=0.01, intercept=True, nonnegative=True),
    )


def test_varpro_collinear_zero_area_and_alpha_monotone():
    x, y = make_adc_data(n=120)
    r = varpro([5, 10, 0.35, 0.1, 5, 10, 0.35, 0.1 + 1e-7], x, y)
    assert np.all(np.isfinite(r))
    one = TRUE_ADC[:4]
    with pytest.warns(RuntimeWarning) as rec:
        r2 = varpro(one + [500, 10, 0.3, 0.1], x, y)
    texts = [str(w.message) for w in rec]
    assert any("zero area" in t for t in texts) and any("Constant columns 2" in t for t in texts)
    np.testing.assert_allclose(r2, varpro(one, x, y), atol=1e-8)
    rng = np.random.default_rng(1)
    yn = y + rng.normal(scale=0.01, size=120)
    assert np.sum(varpro(TRUE_ADC, x, yn, alpha=10) ** 2) >= np.sum(varpro(TRUE_ADC, x, yn, alpha=1e-6) ** 2)


def test_varpro_validation_is_delegated():
    x, y = make_adc_data(n=50)
    p = TRUE_ADC[:4]
    with pytest.raises(ValueError, match="should be one of"):
        varpro(TRUE_ADC, x, y, family="rbf")
    for bad_x in ([0.1, 0.1, 0.2], [3, 2, 1]):
        with pytest.raises(ValueError, match="strictly increasing numeric vector"):
            varpro(p, bad_x, [1, 2, 3])
    with pytest.raises(ValueError, match="multiple of 4"):
        varpro(p[:3], x, y)
    with pytest.raises(ValueError, match="multiple of 3"):
        varpro([30, 5], x, y, family="emg")
    with pytest.raises(ValueError, match="`sdlog` must be positive"):
        varpro([5, 10, -0.3, 0.1], x, y)
    with pytest.raises(ValueError, match="`sd` must be positive"):
        varpro([30, -5, 0.1], x, y, family="emg")
    with pytest.raises(ValueError, match="`unit_area` must be TRUE or FALSE"):
        varpro(p, x, y, unit_area="yes")
    yna = y.copy(); yna[2] = np.nan
    for bad in (y[1:], "a", yna):
        with pytest.raises(ValueError, match="`y` must be a finite numeric vector"):
            varpro(p, x, bad)
    for kw, pat in ((dict(alpha=-1), "`alpha`"), (dict(alpha=0), "`alpha`"), (dict(alpha=np.nan), "`alpha`"),
                    (dict(intercept="yes"), "`intercept`"), (dict(nonnegative=np.nan), "`nonnegative`")):
        with pytest.raises(ValueError, match=pat):
            varpro(p, x, y, **kw)
    with pytest.raises(TypeError):
        varpro(p, x, y, accumulation_rate=2)
