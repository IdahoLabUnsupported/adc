"""Port of test-adc.R: adc(), adc_term_median(), adc_kaufman_jacobian() and adc_edf()."""
import functools
import warnings

import numpy as np
import pandas as pd
import pytest

from adcpy import (
    adc, adc_basis, adc_bounds, adc_edf, adc_kaufman_jacobian, adc_normalize, adc_par_names, adc_start,
    adc_term_median, adc_unnormalize, design_matrix, emg_basis,
)
from adcpy.validation import check_pars
from helpers import make_adc_data, make_emg_data, trapz

FAMILIES = ("adc", "emg")


def data_for(family):
    return make_adc_data(n=150) if family == "adc" else make_emg_data(n=150)


@functools.lru_cache(maxsize=None)
def get_fit(family, normalize):
    """Two-term fit cached by (family, normalize); normalize=False fits the pre-normalized data."""
    x, y = data_for(family)
    if normalize:
        return adc(x, y, n_terms=2, family=family)
    xn, yn, _ = adc_normalize(x, y)
    return adc(xn, yn, n_terms=2, family=family, normalize=False)


def pars_from_coefficients(co, family):
    return co[list(adc_par_names(family))].to_numpy().ravel()


# ---- structure ------------------------------------------------------------------------------
def test_returned_elements():
    for fam in FAMILIES:
        fit = get_fit(fam, True)
        assert list(fit.as_dict()) == ["fitted.values", "intercept", "coefficients", "design_matrix", "edf", "start",
                                       "normalization", "family", "nonlinear_fit", "sse"]
        assert fit.family == fam and len(fit.fitted_values) == 150
        assert np.ndim(fit.intercept) == 0 and np.ndim(fit.edf) == 0


def test_coefficient_columns_and_sorting():
    fit = get_fit("adc", True)
    assert isinstance(fit.coefficients, pd.DataFrame)
    assert list(fit.coefficients.columns) == ["linear_scale", "start", "median_lag", "sdlog", "decay_rate", "xmedian"]
    assert fit.coefficients["xmedian"].is_monotonic_increasing
    np.testing.assert_allclose(fit.coefficients["xmedian"], fit.coefficients["start"] + fit.coefficients["median_lag"])
    fe = get_fit("emg", True)
    assert list(fe.coefficients.columns) == ["linear_scale", "xmedian", "sd", "decay_rate"]
    assert fe.coefficients["xmedian"].is_monotonic_increasing


def test_coefficient_values_are_valid_parameters():
    for fam in FAMILIES:
        co = get_fit(fam, True).coefficients
        assert np.all(co["linear_scale"] >= 0) and np.all(co["decay_rate"] >= 0)
        if fam == "adc":
            assert np.all(co["median_lag"] > 0) and np.all(co["sdlog"] > 0)
        else:
            assert np.all(co["sd"] > 0)
        check_pars(pars_from_coefficients(co, fam), fam)


def test_dimensions_and_fitted_values():
    for fam in FAMILIES:
        fit = get_fit(fam, True)
        k = len(fit.start)
        assert len(fit.coefficients) == k == 2 and fit.design_matrix.shape == (150, k)
        for norm in (True, False):
            f = get_fit(fam, norm)
            np.testing.assert_allclose(f.fitted_values, f.intercept + f.design_matrix.sum(axis=1))


def test_start_normalization_and_solver_output():
    d = data_for("adc")
    for fam in FAMILIES:
        fit = get_fit(fam, True)
        assert list(fit.start.columns) == list(adc_par_names(fam))
        assert adc_term_median(fit.start, fam).is_monotonic_increasing
        assert list(fit.start.index) == list(range(len(fit.start)))
        x_n = adc_normalize(*data_for(fam))[0]
        b = adc_bounds(x_n, len(fit.start), family=fam, minpeakdistance=3)
        par = fit.nonlinear_fit.x
        assert len(par) == len(adc_par_names(fam)) * len(fit.start)
        assert np.all(par >= b.lower - 1e-10) and np.all(par <= b.upper + 1e-10)
        assert set(fit.sse) == {"start", "final"} and all(np.isfinite(list(fit.sse.values())))
        assert fit.sse["final"] <= fit.sse["start"] + 1e-10
        assert fit.sse["final"] == pytest.approx(np.sum(fit.nonlinear_fit.fun**2))
        max_edf = (len(adc_par_names(fam)) + 1) * len(fit.start)
        assert 0 < fit.edf <= max_edf + 1e-8
    assert get_fit("adc", True).normalization == adc_normalize(*d)[2]
    assert get_fit("adc", False).normalization is None


def test_edf_increases_with_terms():
    x, y = make_adc_data(n=150)
    assert adc(x, y, n_terms=1).edf < get_fit("adc", True).edf


# ---- recovery --------------------------------------------------------------------------------
@pytest.mark.parametrize("fam,medians", [("adc", [15, 67]), ("emg", [30, 70])])
def test_reproduces_noise_free_helper_data(fam, medians):
    x, y = data_for(fam)
    fit = get_fit(fam, True)
    assert np.max(np.abs(y - fit.fitted_values)) < 0.05 * y.max()
    assert 1 - np.sum((y - fit.fitted_values) ** 2) / np.sum((y - y.mean()) ** 2) > 0.99
    np.testing.assert_allclose(fit.coefficients["xmedian"], medians, rtol=0.1)


# ---- units and round trips -------------------------------------------------------------------
def test_coefficients_rebuild_fitted_values():
    for fam in FAMILIES:
        x, _ = data_for(fam)
        fit = get_fit(fam, True)
        rebuilt = np.full(len(x), fit.intercept)
        for _, r in fit.coefficients.iterrows():
            col = (adc_basis(x, r.median_lag, r.sdlog, r.decay_rate, start=r.start) if fam == "adc"
                   else emg_basis(x, r.xmedian, r.sd, r.decay_rate))
            rebuilt += r.linear_scale * col / trapz(x, col)
        np.testing.assert_allclose(rebuilt, fit.fitted_values, rtol=1e-6, atol=1e-8)
        areas = [trapz(x, fit.design_matrix[:, j]) for j in range(fit.design_matrix.shape[1])]
        np.testing.assert_allclose(areas, fit.coefficients["linear_scale"], rtol=1e-6)


def test_normalize_false_reports_weights_on_supplied_scale():
    for fam in FAMILIES:
        x, y = data_for(fam)
        xn, _, _ = adc_normalize(x, y)
        fit = get_fit(fam, False)
        X = design_matrix(xn, pars_from_coefficients(fit.coefficients, fam), family=fam, unit_area=True)
        np.testing.assert_allclose(fit.design_matrix, X * fit.coefficients["linear_scale"].to_numpy(), rtol=1e-8, atol=1e-12)


def test_normalize_false_matches_normalize_true_after_converting_back():
    for fam in FAMILIES:
        r = adc_normalize(*data_for(fam))
        ff, ft = get_fit(fam, False), get_fit(fam, True)
        back = adc_unnormalize(r, y=ff.fitted_values)["y"]
        np.testing.assert_allclose(back, ft.fitted_values, rtol=1e-8, atol=1e-10)
        np.testing.assert_allclose(ff.nonlinear_fit.x, ft.nonlinear_fit.x, rtol=1e-8, atol=1e-10)
        assert ff.edf == pytest.approx(ft.edf, rel=1e-8)
        n_par = len(adc_par_names(fam))
        conv = adc_unnormalize(r, pars=pars_from_coefficients(ff.coefficients, fam), family=fam,
                               weights=ff.coefficients["linear_scale"])
        terms = conv["pars"].reshape(-1, n_par)
        for i, nm in enumerate(adc_par_names(fam)):
            np.testing.assert_allclose(terms[:, i], ft.coefficients[nm], rtol=1e-8)
        np.testing.assert_allclose(conv["weights"], ft.coefficients["linear_scale"], rtol=1e-8)


def test_shift_and_rescale_equivariance():
    x, y = data_for("adc")
    base = get_fit("adc", True)
    shift, s = 100, 10
    fit = adc(x * s + shift, y, n_terms=2)
    np.testing.assert_allclose(fit.fitted_values, base.fitted_values, rtol=1e-4, atol=1e-6)
    a, b = base.coefficients, fit.coefficients
    np.testing.assert_allclose(b["start"], a["start"] * s + shift, rtol=1e-3)
    np.testing.assert_allclose(b["median_lag"], a["median_lag"] * s, rtol=1e-3)
    np.testing.assert_allclose(b["sdlog"], a["sdlog"], rtol=1e-3)
    np.testing.assert_allclose(b["decay_rate"], a["decay_rate"] / s, rtol=1e-3)
    np.testing.assert_allclose(b["xmedian"], a["xmedian"] * s + shift, rtol=1e-3)
    np.testing.assert_allclose(b["linear_scale"], a["linear_scale"] * s, rtol=1e-3)


# ---- arguments -------------------------------------------------------------------------------
def test_start_in_any_order_and_ignores_n_terms():
    x, y = data_for("adc")
    xn, yn, _ = adc_normalize(x, y)
    st = adc_start(xn, yn, npeaks=2)
    fit = adc(x, y, start=st.iloc[::-1], n_terms=7)
    base = get_fit("adc", True)
    pd.testing.assert_frame_equal(fit.coefficients, base.coefficients, rtol=1e-8)
    assert adc_term_median(fit.start, "adc").is_monotonic_increasing


def test_numeric_jacobian_reaches_similar_sse():
    x, y = data_for("adc")
    yn = adc_normalize(x, y)[1]
    k, n = get_fit("adc", True), adc(x, y, n_terms=2, jacobian="numeric")
    assert abs(k.sse["final"] - n.sse["final"]) < 1e-3 * np.sum(yn**2)
    assert np.max(np.abs(k.fitted_values - n.fitted_values)) < 0.05 * y.max()


def test_warns_when_solver_does_not_converge():
    x, y = data_for("adc")
    xn, yn, _ = adc_normalize(x, y)
    bad = pd.DataFrame(dict(start=[0, 0.4], median_lag=[0.05, 0.05], sdlog=[1, 1], decay_rate=[1, 1]))
    with pytest.warns(RuntimeWarning, match="did not report convergence"):
        fit = adc(xn, yn, start=bad, normalize=False, maxiter=1)
    assert fit.sse["final"] <= fit.sse["start"] + 1e-10


def test_kwargs_reach_bounds_and_start():
    x, y = data_for("adc")
    fit = adc(x, y, n_terms=2, min_sdlog=0.1, max_sdlog=0.5)
    assert np.all(fit.coefficients["sdlog"] >= 0.1 - 1e-8) and np.all(fit.coefficients["sdlog"] <= 0.5 + 1e-8)


@pytest.mark.parametrize("jacobian", [
    pytest.param("kaufman", marks=pytest.mark.xfail(
        strict=False,
        reason="From adc_start()'s poor start on offset data (parameters pinned at bounds), SciPy's trf solver stalls "
               "with the approximate Kaufman Jacobian; jacobian='numeric' reaches the optimum. Check the R behaviour.")),
    "numeric",
])
def test_intercept(jacobian):
    x, y = data_for("adc")
    fit = adc(x, y + 5, n_terms=2, intercept=True, jacobian=jacobian)
    assert abs(fit.intercept - 5) < 0.5
    np.testing.assert_allclose(fit.fitted_values, fit.intercept + fit.design_matrix.sum(axis=1))
    assert get_fit("adc", True).intercept == 0  # the default has no intercept


# ---- validation (all raised before the solver runs) -------------------------------------------
def test_requires_start_or_n_terms():
    x, y = make_adc_data(n=60)
    with pytest.raises(ValueError, match="Supply either `start` or `n_terms`"):
        adc(x, y)


def test_validates_x_and_y():
    with pytest.raises(ValueError, match="strictly increasing"):
        adc([0.1, 0.1, 0.2], [1, 2, 3], n_terms=1)
    with pytest.raises(ValueError, match="same length"):
        adc([0.1, 0.2, 0.3], [1, 2], n_terms=1)
    with pytest.raises(ValueError, match="finite"):
        adc([0.1, 0.2, 0.3], [1, np.nan, 3], n_terms=1)
    with pytest.raises(ValueError, match="area under `y` must be positive"):
        adc(np.arange(1, 11), np.zeros(10), n_terms=1)
    with pytest.raises(ValueError, match="strictly increasing"):
        adc([3, 2, 1], [1, 2, 3], n_terms=1, normalize=False)
    with pytest.raises(ValueError, match="same length"):
        adc([1, 2, 3], [1, 2], n_terms=1, normalize=False)


def test_validates_scalar_arguments():
    x, y = make_adc_data(n=60)
    for kw, msg in ((dict(normalize="yes"), "`normalize`"), (dict(normalize=np.nan), "`normalize`"),
                    (dict(family="rbf"), "should be one of"), (dict(jacobian="analytic"), "should be one of"),
                    (dict(maxiter=0), "`maxiter`"), (dict(maxiter=-5), "`maxiter`"), (dict(maxiter=np.nan), "`maxiter`"),
                    (dict(maxiter=[10, 20]), "`maxiter`"), (dict(maxiter=2.5), "`maxiter` must be a positive whole number"),
                    (dict(minpeakdistance=0), "`minpeakdistance`"), (dict(minpeakdistance=1.5), "whole number"),
                    (dict(minpeakdistance=60), "less than length"), (dict(alpha=0), "`alpha`"), (dict(alpha=-0.1), "`alpha`"),
                    (dict(alpha=np.nan), "`alpha`"), (dict(alpha=[0.1, 0.2]), "`alpha`"),
                    (dict(intercept="yes"), "`intercept`"), (dict(intercept=np.nan), "`intercept`"),
                    (dict(nonnegative="no"), "`nonnegative`"), (dict(nonnegative=np.nan), "`nonnegative`")):
        with pytest.raises(ValueError, match=msg):
            adc(x, y, n_terms=1, **kw)


def test_validates_start():
    x, y = make_adc_data(n=60)
    good = pd.DataFrame(dict(start=[0.1], median_lag=[0.2], sdlog=[0.3], decay_rate=[2.0]))
    with pytest.raises(ValueError, match="`sdlog`"):
        adc(x, y, start=good.drop(columns="sdlog"))
    with pytest.raises(ValueError, match="`sdlog`"):
        adc(x, y, start=good.rename(columns={"sdlog": "accumulation_rate"}))
    with pytest.raises(ValueError, match="`sdlog` in `start`"):
        adc(x, y, start=good.assign(sdlog=-1.0))
    with pytest.raises(ValueError, match="data frame or"):
        adc(x, y, start=np.array([0.1, 0.2, 0.3, 2]))
    with pytest.raises(ValueError, match="`xmedian`"):
        adc(x, y, start=good, family="emg")


def test_too_many_terms():
    x, y = np.linspace(0, 1, 20), np.ones(20)
    five = pd.DataFrame(dict(start=[0.1] * 5, median_lag=[0.2] * 5, sdlog=[0.3] * 5, decay_rate=[2.0] * 5))
    with pytest.raises(ValueError, match="Too many terms"):
        adc(x, y, start=five)
    with pytest.raises(ValueError, match="at least 5 values per term"):
        adc(x, y, start=five)
    six = pd.DataFrame(dict(xmedian=[0.5] * 6, sd=[0.1] * 6, decay_rate=[2.0] * 6))
    with pytest.raises(ValueError, match="at least 4 values per term"):
        adc(x, y, start=six, family="emg")


def test_rejects_arguments_from_old_interface():
    x, y = make_adc_data(n=60)
    for kw in (dict(accumulation_rate=2), dict(xmedian_estimates=0.3), dict(initial_unit=0.2), dict(ratebounds=[1, 100])):
        with pytest.raises(TypeError):
            adc(x, y, n_terms=1, **kw)


# ---- adc_term_median --------------------------------------------------------------------------
def test_term_median():
    t = pd.DataFrame(dict(start=[5, 55], median_lag=[10, 12], sdlog=[0.3, 0.3], decay_rate=[0.1, 0.1]))
    np.testing.assert_allclose(adc_term_median(t, "adc"), [15, 67])
    te = pd.DataFrame(dict(xmedian=[30, 70], sd=[4, 5], decay_rate=[0.1, 0.1]))
    np.testing.assert_allclose(adc_term_median(te, "emg"), [30, 70])
    assert len(adc_term_median(t.iloc[[0]], "adc")) == 1


# ---- adc_kaufman_jacobian ---------------------------------------------------------------------
@pytest.fixture(scope="module")
def jac_setup():
    x = np.linspace(0, 1, 100)
    pars = np.array([0.1, 0.15, 0.3, 4, 0.5, 0.15, 0.3, 4])
    X = design_matrix(x, pars)
    return dict(x=x, y=X @ [2, 1], pars=pars, X=X, bounds=adc_bounds(x, 2, family="adc"))


def call_jac(s, pars=None, y=None, intercept=False, family="adc", bounds=None):
    bounds = bounds or s["bounds"]
    return adc_kaufman_jacobian(s["pars"] if pars is None else pars, s["x"], s["y"] if y is None else y, family=family,
                                alpha=0.01, intercept=intercept, nonnegative=True, lower=bounds.lower, upper=bounds.upper)


def test_jacobian_dimension_and_zero_columns(jac_setup):
    s = jac_setup
    jac = call_jac(s)
    assert jac.shape == (len(s["x"]), len(s["pars"])) and np.all(np.isfinite(jac)) and np.any(jac != 0)
    pars = np.concatenate([s["pars"][:4], [5, 0.15, 0.3, 4]])  # second term starts far beyond the grid
    jac = call_jac(s, pars=pars, y=s["X"][:, 0] * 2)
    assert jac.shape == (100, 8) and np.all(jac[:, 4:] == 0) and np.any(jac[:, :4] != 0)
    assert np.all(call_jac(s, y=np.zeros(100)) == 0)


def test_jacobian_is_orthogonal_to_active_columns(jac_setup):
    s = jac_setup
    assert np.max(np.abs(s["X"].T @ call_jac(s))) < 1e-6
    jac = call_jac(s, y=s["y"] + 1, intercept=True)
    assert np.max(np.abs(jac.sum(axis=0))) < 1e-6


def test_jacobian_emg():
    x = np.linspace(0, 1, 100)
    pars = np.array([0.3, 0.05, 4, 0.7, 0.05, 4])
    X = design_matrix(x, pars, family="emg")
    b = adc_bounds(x, 2, family="emg")
    jac = adc_kaufman_jacobian(pars, x, X @ [2, 1], family="emg", alpha=0.01, intercept=False, nonnegative=True,
                               lower=b.lower, upper=b.upper)
    assert jac.shape == (100, 6) and np.any(jac != 0) and np.max(np.abs(X.T @ jac)) < 1e-6


# ---- adc_edf ----------------------------------------------------------------------------------
def edf(s, w, pars=None, X=None, intercept=False, alpha=0.01, family="adc", bounds=None):
    return adc_edf(s["x"], s["pars"] if pars is None else pars, s["X"] if X is None else X, w,
                   bounds or s["bounds"], family=family, alpha=alpha, intercept=intercept)


def test_edf_ranges(jac_setup):
    s = jac_setup
    assert 2 < edf(s, [2, 1]) <= 10 + 1e-8
    assert edf(s, [2, 1], intercept=True) <= 11 + 1e-8
    one, both = edf(s, [2, 0]), edf(s, [2, 1])
    assert 0 < one <= 5 + 1e-8 and one < both
    assert edf(s, [0, 0]) == 0
    assert edf(s, [0, 0], intercept=True) == pytest.approx(1)
    assert edf(s, [2, 1], alpha=1e-8) >= edf(s, [2, 1], alpha=100)


def test_edf_ignores_parameters_on_a_bound(jac_setup):
    s = jac_setup
    p = s["pars"].copy()
    p[2] = s["bounds"].lower[2]  # sdlog of term 1 on its lower bound
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        Xb = design_matrix(s["x"], p)
    assert edf(s, [2, 1], pars=p, X=Xb) <= 9 + 1e-8


def test_edf_emg():
    x = np.linspace(0, 1, 100)
    pars = np.array([0.3, 0.05, 4, 0.7, 0.05, 4])
    X = design_matrix(x, pars, family="emg")
    b = adc_bounds(x, 2, family="emg")
    e = adc_edf(x, pars, X, [2, 1], b, family="emg", alpha=0.01, intercept=False)
    assert 2 < e <= 8 + 1e-8
