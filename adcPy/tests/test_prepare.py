"""Port of test-prepare.R: adc_normalize(), adc_unnormalize() and adc_start()."""
import warnings

import numpy as np
import pandas as pd
import pytest

from adcpy import (
    adc_basis, adc_bounds, adc_normalize, adc_par_names, adc_start, adc_unnormalize, design_matrix,
)
from adcpy.validation import check_start
from helpers import make_adc_data, make_emg_data, trapz

SCALING_50 = dict(x_offset=10, x_scale=50, y_offset=2, y_scale=4)


def adc_pars_to_original(p, offset, scale):
    p = np.asarray(p, float).reshape(-1, 4)
    return np.column_stack([p[:, 0] * scale + offset, p[:, 1] * scale, p[:, 2], p[:, 3] / scale]).ravel()


def emg_pars_to_original(p, offset, scale):
    p = np.asarray(p, float).reshape(-1, 3)
    return np.column_stack([p[:, 0] * scale + offset, p[:, 1] * scale, p[:, 2] / scale]).ravel()


# ---- adc_normalize ----------------------------------------------------------------------------
def test_normalize_structure_and_endpoints():
    x, y = make_adc_data(n=100)
    r = adc_normalize(x, y)
    assert r._fields == ("x", "y", "scaling") and len(r.x) == len(r.y) == 100
    assert tuple(vars(r.scaling)) == ("x_offset", "x_scale", "y_offset", "y_scale")
    for xs in (np.linspace(0, 100, 200), np.arange(1, 8) / 10, np.linspace(-5, 5, 37), [3, 4, 9, 30]):
        xs = np.asarray(xs, float)
        n = adc_normalize(xs, np.ones(len(xs))).x
        assert n[0] == 0 and n[-1] == 1 and np.all(np.diff(n) > 0)


def test_normalize_scaling_and_area():
    x, y = make_adc_data()
    r = adc_normalize(x, y)
    assert trapz(r.x, r.y) == pytest.approx(1, abs=1e-10)
    assert r.scaling.x_offset == x[0] and r.scaling.x_scale == pytest.approx(x[-1] - x[0]) and r.scaling.y_offset == 0
    assert r.scaling.y_scale == pytest.approx(trapz(r.x, y))
    np.testing.assert_allclose(r.y, y / r.scaling.y_scale)
    np.testing.assert_allclose(r.x, (x - x[0]) / (x[-1] - x[0]))
    xo = np.linspace(-5, 15, 60)
    ro = adc_normalize(xo, np.exp(-0.5 * ((xo - 5) / 2) ** 2))
    assert (ro.scaling.x_offset, ro.scaling.x_scale) == (-5, 20) and trapz(ro.x, ro.y) == pytest.approx(1, abs=1e-10)


def test_normalize_baseline_and_equivariance():
    x, y = make_adc_data()
    y5 = y + 5
    r = adc_normalize(x, y5, baseline=True)
    assert r.scaling.y_offset == y5.min() and r.y.min() == pytest.approx(0, abs=1e-12)
    assert trapz(r.x, r.y) == pytest.approx(1, abs=1e-10)
    assert r.scaling.y_scale == pytest.approx(trapz(r.x, y5 - y5.min()))
    x, y = make_adc_data(n=120)
    r1, r2 = adc_normalize(x, y), adc_normalize(x * 10 + 100, y)
    np.testing.assert_allclose(r2.x, r1.x); np.testing.assert_allclose(r2.y, r1.y)
    assert r2.scaling.x_offset == pytest.approx(100) and r2.scaling.x_scale == pytest.approx(10 * r1.scaling.x_scale)
    assert r2.scaling.y_scale == pytest.approx(r1.scaling.y_scale)
    r3 = adc_normalize(x, 7 * y)
    assert r3.scaling.y_scale == pytest.approx(7 * r1.scaling.y_scale)
    np.testing.assert_allclose(r3.y, r1.y)


def test_normalize_errors():
    x = np.linspace(0, 1, 20)
    for bad in (np.zeros(20), -np.ones(20)):
        with pytest.raises(ValueError, match="area under `y` must be positive"):
            adc_normalize(x, bad)
    with pytest.raises(ValueError, match="area under `y` must be positive"):  # constant: zero area without the baseline
        adc_normalize(x, np.full(20, 3.0), baseline=True)
    adc_normalize(x, np.full(20, 3.0), baseline=False)
    for xs, ys, msg in (([1, 1, 2], [1, 2, 3], "strictly increasing"), ([3, 2, 1], [1, 2, 3], "strictly increasing"),
                        ([1], [1], "length >= 2"), ("a", [1, 2, 3], "numeric vector"),
                        ([1, np.nan, 3], [1, 2, 3], "finite"), ([1, 2, 3], [1, 2], "same length"),
                        ([1, 2, 3], [1, np.nan, 3], "`y`.*finite"), ([1, 2, 3], ["a", "b", "c"], "`y`.*numeric vector")):
        with pytest.raises(ValueError, match=msg):
            adc_normalize(xs, ys)
    adc_normalize([-2, 0, 2], [1, 2, 1]); adc_normalize([0, 1, 2], [1, 2, 1])
    for bad in ("yes", np.nan, [True, False]):
        with pytest.raises(ValueError, match="`baseline`"):
            adc_normalize(np.linspace(0, 1, 10), np.ones(10), baseline=bad)


# ---- adc_unnormalize --------------------------------------------------------------------------
def test_unnormalize_outputs_and_formulas():
    r = adc_unnormalize(SCALING_50)
    assert list(r) == ["x", "y", "pars", "weights"] and all(v is None for v in r.values())
    r = adc_unnormalize(SCALING_50, x=[0, 1])
    assert r["x"] is not None and r["y"] is None
    r = adc_unnormalize(SCALING_50, x=[0, 0.5, 1], y=[0, 1, 2])
    np.testing.assert_allclose(r["x"], np.array([0, 0.5, 1]) * 50 + 10); np.testing.assert_allclose(r["y"], np.array([0, 1, 2]) * 4 + 2)
    np.testing.assert_allclose(adc_unnormalize(SCALING_50, weights=[0.1, 2])["weights"], np.array([0.1, 2]) * 50 * 4)


def test_unnormalize_round_trip_and_input_forms():
    x, y = make_adc_data()
    for baseline in (False, True):
        r = adc_normalize(x, y + 3, baseline=baseline)
        back = adc_unnormalize(r, x=r.x, y=r.y)
        np.testing.assert_allclose(back["x"], x, atol=1e-10); np.testing.assert_allclose(back["y"], y + 3, atol=1e-10)
    x, y = make_adc_data(n=80)
    r = adc_normalize(x, y)
    full = adc_unnormalize(r, x=r.x)
    for other in (adc_unnormalize(r.scaling, x=r.x), adc_unnormalize(vars(r.scaling), x=r.x)):
        np.testing.assert_allclose(other["x"], full["x"])
    np.testing.assert_allclose(full["x"], x)


def test_unnormalize_errors():
    for bad in (None, 1, "a", {}, dict(x_offset=0, x_scale=1), {k: v for k, v in SCALING_50.items() if k != "y_scale"}):
        with pytest.raises(ValueError, match="`scaling` must come from"):
            adc_unnormalize(bad)
    for kw, name in ((dict(x="a"), "x"), (dict(y=True), "y"), (dict(pars=["1", "2", "3", "4"]), "pars"), (dict(weights="a"), "weights")):
        with pytest.raises(ValueError, match=f"`{name}` must be NULL or numeric"):
            adc_unnormalize(SCALING_50, **kw)
    with pytest.raises(ValueError, match="should be one of"):
        adc_unnormalize(SCALING_50, pars=[1, 1, 1, 1], family="rbf")
    with pytest.raises(ValueError, match='multiple of 4 for family "adc"'):
        adc_unnormalize(SCALING_50, pars=[1, 2, 3])
    with pytest.raises(ValueError, match="multiple of 4"):
        adc_unnormalize(SCALING_50, pars=[])
    with pytest.raises(ValueError, match='multiple of 3 for family "emg"'):
        adc_unnormalize(SCALING_50, pars=[1, 2, 3, 4], family="emg")


def test_unnormalize_parameter_units():
    r = adc_unnormalize(SCALING_50, pars=[0.1, 0.2, 0.35, 2], family="adc")["pars"]
    np.testing.assert_allclose(r, [0.1 * 50 + 10, 0.2 * 50, 0.35, 2 / 50])  # sdlog unchanged
    r = adc_unnormalize(SCALING_50, pars=[0.3, 0.05, 2], family="emg")["pars"]
    np.testing.assert_allclose(r, [0.3 * 50 + 10, 0.05 * 50, 2 / 50])
    p = [0.1, 0.2, 0.35, 2, 0.6, 0.1, 0.25, 4]
    np.testing.assert_allclose(adc_unnormalize(SCALING_50, pars=p, family="adc")["pars"], adc_pars_to_original(p, 10, 50))
    pe = [0.3, 0.05, 2, 0.7, 0.04, 3]
    np.testing.assert_allclose(adc_unnormalize(SCALING_50, pars=pe, family="emg")["pars"], emg_pars_to_original(pe, 10, 50))
    np.testing.assert_allclose(adc_unnormalize(SCALING_50, pars=p[:4])["pars"], adc_unnormalize(SCALING_50, pars=p[:4], family="adc")["pars"])


def test_converted_parameters_give_the_same_curves():
    x = np.linspace(20, 120, 150)
    y = np.exp(-0.5 * ((x - 60) / 15) ** 2) + np.exp(-0.5 * ((x - 95) / 8) ** 2)
    r = adc_normalize(x, y)
    for fam, p_n in (("adc", [-0.10, 0.20, 0.30, 3, 0.50, 0.15, 0.25, 6]), ("emg", [0.30, 0.06, 3, 0.70, 0.04, 6])):
        p_o = adc_unnormalize(r, pars=p_n, family=fam)["pars"]
        raw_n = design_matrix(r.x, p_n, family=fam, unit_area=False)
        raw_o = design_matrix(x, p_o, family=fam, unit_area=False)
        np.testing.assert_allclose(raw_o, raw_n, rtol=1e-8, atol=1e-12)
        X_n, X_o = design_matrix(r.x, p_n, family=fam), design_matrix(x, p_o, family=fam)
        np.testing.assert_allclose(X_o, X_n / r.scaling.x_scale, rtol=1e-8, atol=1e-12)  # unit area -> factor 1 / x_scale


def test_converted_parameters_and_weights_reproduce_the_data():
    x0, y = make_adc_data()
    x = x0 + 20
    p_orig = np.array([25, 10, 0.35, 0.1, 75, 12, 0.3, 0.12])
    r = adc_normalize(x, y)
    assert r.scaling.x_offset == 20
    p_n = [(25 - 20) / 100, 10 / 100, 0.35, 0.1 * 100, (75 - 20) / 100, 12 / 100, 0.3, 0.12 * 100]
    X_n = design_matrix(r.x, p_n)
    w_n = np.linalg.lstsq(X_n, r.y, rcond=None)[0]  # exact: the data are noise free
    back = adc_unnormalize(r, pars=p_n, weights=w_n)
    np.testing.assert_allclose(back["pars"], p_orig, rtol=1e-8)
    raw = design_matrix(x, p_orig, unit_area=False)
    areas = np.array([trapz(x, raw[:, j]) for j in range(2)])
    np.testing.assert_allclose(back["weights"], np.array([3, 2]) * areas, rtol=1e-6)
    np.testing.assert_allclose(design_matrix(x, back["pars"]) @ back["weights"], y, rtol=1e-6, atol=1e-9)


# ---- adc_start --------------------------------------------------------------------------------
def check_start_frame(s, family):
    assert isinstance(s, pd.DataFrame)
    assert {*adc_par_names(family), "x_begin", "x_peak", "x_end"} <= set(s.columns)
    assert s["x_peak"].is_monotonic_increasing and list(s.index) == list(range(len(s)))


def norm_data(family):
    x, y = make_adc_data() if family == "adc" else make_emg_data()
    r = adc_normalize(x, y)
    return r.x, r.y


def test_start_columns_and_peak_locations():
    for fam in ("adc", "emg"):
        xn, yn = norm_data(fam)
        s = adc_start(xn, yn, npeaks=2, family=fam, smooth=False)
        check_start_frame(s, fam)
        assert list(s.columns) == list(adc_par_names(fam)) + ["x_begin", "x_peak", "x_end"]
        assert len(s) == 2 and not s.isna().any().any()
    xn, yn = norm_data("adc")
    s = adc_start(xn, yn, npeaks=2, smooth=False)
    assert np.all(s["x_begin"] <= s["x_peak"]) and np.all(s["x_peak"] <= s["x_end"])
    assert 0.05 < s["x_peak"][0] < 0.30 and 0.50 < s["x_peak"][1] < 0.80
    xe, ye = norm_data("emg")
    se = adc_start(xe, ye, npeaks=2, family="emg", smooth=False)
    assert 0.15 < se["x_peak"][0] < 0.50 and 0.55 < se["x_peak"][1] < 0.90


def test_start_with_smoothing_returns_a_valid_frame():
    xn, yn = norm_data("adc")
    s = adc_start(xn, yn, npeaks=2, smooth=True)
    check_start_frame(s, "adc")
    assert 1 <= len(s) <= 3


def test_start_values_lie_inside_bounds_and_options_reach_bounds():
    for fam in ("adc", "emg"):
        xn, yn = norm_data(fam)
        s = adc_start(xn, yn, npeaks=2, family=fam, smooth=False)
        b = adc_bounds(xn, 1, family=fam, minpeakdistance=3)
        for j, nm in enumerate(adc_par_names(fam)):
            assert np.all(s[nm] >= b.lower[j] - 1e-12) and np.all(s[nm] <= b.upper[j] + 1e-12), (fam, nm)
    xn, yn = norm_data("adc")
    s = adc_start(xn, yn, npeaks=2, smooth=False, min_sdlog=0.1, max_sdlog=0.5)
    assert np.all(s["sdlog"] >= 0.1 - 1e-12) and np.all(s["sdlog"] <= 0.5 + 1e-12)
    with pytest.raises(ValueError, match="`min_sdlog` must be less than `max_sdlog`"):
        adc_start(xn, yn, npeaks=2, smooth=False, min_sdlog=2, max_sdlog=1)


def test_start_output_is_usable_downstream():
    for fam in ("adc", "emg"):
        xn, yn = norm_data(fam)
        s = adc_start(xn, yn, npeaks=2, family=fam, smooth=False)
        assert check_start(s, fam) is None
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            X = design_matrix(xn, s[list(adc_par_names(fam))].to_numpy().ravel(), family=fam)
        assert X.shape[1] == len(s)


def test_start_warnings_and_no_peaks():
    xn, yn = norm_data("adc")
    with pytest.warns(RuntimeWarning, match="Only 2 of 5 peaks were found"):
        s = adc_start(xn, yn, npeaks=5, smooth=False)
    assert len(s) == 2
    x = np.linspace(0, 1, 100)
    with pytest.raises(ValueError, match="No peaks were found"):
        adc_start(x, x, npeaks=1, smooth=False)


def test_start_leading_term():
    x = np.linspace(0, 1, 200)
    y = (3 * adc_basis(x, median_lag=0.1, sdlog=0.3, decay_rate=10, start=-0.3)
         + 1.5 * adc_basis(x, median_lag=0.1, sdlog=0.3, decay_rate=10, start=0.5))
    s = adc_start(x, y, npeaks=1, smooth=False)
    assert len(s) == 2                                   # npeaks + 1
    assert np.isnan(s["x_begin"][0]) and s["x_peak"][0] == x[0]
    assert not np.isnan(s["x_begin"][1]) and s["x_end"][0] > s["x_peak"][0] and s["x_peak"].is_monotonic_increasing
    none = adc_start(x, y, npeaks=1, smooth=False, leading_threshold=np.inf)  # never adds a leading term
    assert len(none) == 1 and not none.isna().any().any()
    xn, yn = norm_data("adc")
    assert not adc_start(xn, yn, npeaks=2, smooth=False)["x_begin"].isna().any()  # none for the helper data


def test_start_validation():
    x, y = make_adc_data(n=60)
    r = adc_normalize(x, y)
    n = len(r.x)
    with pytest.raises(ValueError, match="strictly increasing"):
        adc_start([1, 1, 2, 3, 4, 5], np.arange(1, 7), npeaks=1)
    with pytest.raises(ValueError, match="same length"):
        adc_start(r.x, r.y[1:], npeaks=1)
    yna = r.y.copy(); yna[2] = np.nan
    with pytest.raises(ValueError, match="`y`.*finite"):
        adc_start(r.x, yna, npeaks=1)
    with pytest.raises(ValueError, match="should be one of"):
        adc_start(r.x, r.y, npeaks=1, family="rbf")
    with pytest.raises(TypeError, match="npeaks"):
        adc_start(r.x, r.y)
    for bad in (0, -1, np.nan):
        with pytest.raises(ValueError, match="`npeaks`"):
            adc_start(r.x, r.y, npeaks=bad)
    with pytest.raises(ValueError, match="`npeaks` must be a positive whole number"):
        adc_start(r.x, r.y, npeaks=1.5)
    for kw, msg in ((dict(peak_spacing=0), "`peak_spacing`"), (dict(peak_spacing=2.5), "whole number"),
                    (dict(peak_spacing=n), "less than length"), (dict(smooth="yes"), "`smooth`"), (dict(smooth=np.nan), "`smooth`"),
                    (dict(minpeakdistance=0), "`minpeakdistance`"), (dict(minpeakdistance=1.5), "whole number"),
                    (dict(minpeakdistance=n), "less than length")):
        with pytest.raises(ValueError, match=msg):
            adc_start(r.x, r.y, npeaks=1, **kw)
    for bad in (-1, np.nan, "a", [0.1, 0.2]):
        with pytest.raises(ValueError, match="`leading_threshold` must be a single non-negative number"):
            adc_start(r.x, r.y, npeaks=1, leading_threshold=bad)
    xs, ys = make_adc_data(n=100)
    rr = adc_normalize(xs, ys)
    for thr in (0, np.inf):
        adc_start(rr.x, rr.y, npeaks=2, smooth=False, leading_threshold=thr)
    with pytest.raises(ValueError, match="needs at least 5 points"):
        adc_start(np.linspace(0, 1, 4), [0, 1, 0.5, 0.2], npeaks=1, family="adc")
    with pytest.raises(ValueError, match="needs at least 4 points"):
        adc_start([0, 0.5, 1], [0, 1, 0.5], npeaks=1, family="emg", minpeakdistance=1)


# ---- findpeaks (pracma semantics): kept from the earlier stand-in tests; not in the R suite ------
from adcpy import findpeaks  # noqa: E402


def test_findpeaks_pracma_example_and_ordering():
    # pracma: findpeaks(c(0,1,3,2,1,2,4,1,0), sortstr = TRUE) -> rows (4,7,5,9), (3,3,1,5) (1-based)
    x = np.array([0, 1, 3, 2, 1, 2, 4, 1, 0.0])
    np.testing.assert_array_equal(findpeaks(x, sortstr=True), [[4, 6, 4, 8], [3, 2, 0, 4]])
    np.testing.assert_array_equal(findpeaks(x, sortstr=False)[:, 1], [2, 6])


def test_findpeaks_plateaus_distance_npeaks_and_none():
    assert findpeaks(np.array([0, 1, 1, 0.0])) is None and findpeaks(np.arange(5.0)) is None
    x = np.array([0, 5, 0, 4, 0, 3, 0.0])
    assert findpeaks(x).shape[0] == 3
    assert sorted(findpeaks(x, minpeakdistance=3)[:, 1]) == [1, 5]
    one = findpeaks(x, npeaks=1)
    assert one.shape[0] == 1 and one[0, 0] == 5
