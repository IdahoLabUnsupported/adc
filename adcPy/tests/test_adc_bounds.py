"""Port of test-adc_bounds.R (adc_par_names() and adc_bounds())."""
import numpy as np
import pytest

from adcpy import adc_bounds, adc_par_names
from helpers import make_adc_data, make_emg_data

X_REG = np.arange(0, 101.0)               # dx = 1, span = 100
X_IRR = np.array([0, 1, 2, 3, 5, 8, 20.0])  # median step 1.5, span 20


def test_par_names():
    assert adc_par_names("adc") == ("start", "median_lag", "sdlog", "decay_rate")
    assert adc_par_names("emg") == ("xmedian", "sd", "decay_rate")
    assert adc_par_names() == adc_par_names("adc")
    assert "accumulation_rate" not in adc_par_names("adc") + adc_par_names("emg")
    for bad in ("rbf", "lognormal"):
        with pytest.raises(ValueError, match="should be one of"):
            adc_par_names(bad)
    with pytest.raises(ValueError, match="character"):
        adc_par_names(1)


def test_structure():
    b = adc_bounds(X_REG, n_terms=2)
    assert b.lower.dtype == float and b.upper.dtype == float and b.family == "adc"
    for k in (1, 2, 3):
        for fam, size in (("adc", 4), ("emg", 3)):
            b = adc_bounds(X_REG, n_terms=k, family=fam)
            assert len(b.lower) == len(b.upper) == len(b.names) == size * k
    d, e = adc_bounds(X_REG), adc_bounds(X_REG, n_terms=1, family="adc")
    np.testing.assert_array_equal(d.lower, e.lower)
    np.testing.assert_array_equal(d.upper, e.upper)
    assert len(d.lower) == 4
    assert adc_bounds(X_REG, n_terms=2).names == (
        "start1", "median_lag1", "sdlog1", "decay_rate1", "start2", "median_lag2", "sdlog2", "decay_rate2")
    assert adc_bounds(X_REG, n_terms=2, family="emg").names == (
        "xmedian1", "sd1", "decay_rate1", "xmedian2", "sd2", "decay_rate2")


def test_lower_below_upper_and_terms_repeat():
    configs = [dict(x=X_REG, family="adc"), dict(x=X_REG, family="emg"), dict(x=X_IRR, family="adc"),
               dict(x=X_IRR, family="emg"), dict(x=X_REG, family="adc", margin=0),
               dict(x=X_REG, family="adc", minpeakdistance=5), dict(x=X_REG, family="emg", minpeakdistance=5),
               dict(x=np.linspace(-50, 50, 80), family="adc")]
    for cfg in configs:
        b = adc_bounds(n_terms=2, **cfg)
        assert np.all(np.isfinite(b.lower)) and np.all(np.isfinite(b.upper)) and np.all(b.lower < b.upper)
    b = adc_bounds(X_REG, n_terms=3, family="adc")
    np.testing.assert_array_equal(b.lower[:4], b.lower[4:8]); np.testing.assert_array_equal(b.lower[:4], b.lower[8:])
    np.testing.assert_array_equal(b.upper[:4], b.upper[4:8])
    b = adc_bounds(X_REG, n_terms=2, family="emg")
    np.testing.assert_array_equal(b.lower[:3], b.lower[3:])


def test_ignores_order_and_duplicates():
    ref = adc_bounds(X_IRR, n_terms=2)
    for x in (X_IRR[::-1], np.concatenate([X_IRR, X_IRR])):
        b = adc_bounds(x, n_terms=2)
        np.testing.assert_array_equal(b.lower, ref.lower); np.testing.assert_array_equal(b.upper, ref.upper)


def test_documented_formulas():
    mpd, margin, efold, vanish, sd_lo, sd_hi = 2, 0.25, 2, 4, 0.02, 2
    xs = X_IRR
    dx, span, n = np.median(np.diff(xs)), np.ptp(xs), len(xs)
    b = adc_bounds(xs, family="adc", minpeakdistance=mpd, min_sdlog=sd_lo, max_sdlog=sd_hi, max_efold=efold,
                   steps_to_vanish=vanish, margin=margin)
    np.testing.assert_allclose(b.lower, [xs.min() - margin * span, mpd * dx, sd_lo, 1 / (efold * span)])
    np.testing.assert_allclose(b.upper, [xs.max() - mpd * dx, (1 + margin) * span, sd_hi, vanish / dx])
    b = adc_bounds(xs, family="emg", minpeakdistance=mpd, max_efold=efold, steps_to_vanish=vanish)
    np.testing.assert_allclose(b.lower, [xs.min(), dx, 1 / (efold * span)])
    np.testing.assert_allclose(b.upper, [xs[n - mpd - 1], span / 2, vanish / dx])  # R: xs[n - mpd] (1-based)


def test_regular_grid_values():
    b = adc_bounds(X_REG, family="adc", min_sdlog=0.01, max_sdlog=3, max_efold=1, steps_to_vanish=5, margin=0.5)
    np.testing.assert_allclose(b.lower, [-50, 1, 0.01, 0.01]); np.testing.assert_allclose(b.upper, [99, 150, 3, 5])
    b = adc_bounds(X_REG, family="emg", max_efold=1, steps_to_vanish=5)
    np.testing.assert_allclose(b.lower, [0, 1, 0.01]); np.testing.assert_allclose(b.upper, [99, 50, 5])


def test_sdlog_and_emg_sd_bounds():
    b = adc_bounds(X_REG, family="adc", min_sdlog=0.02, max_sdlog=2)
    assert b.lower[2] == 0.02 and b.upper[2] == 2
    b2 = adc_bounds(X_REG, n_terms=2, family="adc", min_sdlog=0.1, max_sdlog=1.5)
    np.testing.assert_allclose(b2.lower[[2, 6]], 0.1); np.testing.assert_allclose(b2.upper[[2, 6]], 1.5)
    d = adc_bounds(X_REG)
    assert d.lower[2] == 0.005 and d.upper[2] == 5.0  # the function's own defaults
    s = adc_bounds(X_REG * 10 + 100)
    assert (s.lower[2], s.upper[2]) == (d.lower[2], d.upper[2])
    for xs in (X_REG, X_IRR, np.linspace(-20, 5, 60)):
        b = adc_bounds(xs, family="emg")
        assert b.lower[1] == pytest.approx(np.median(np.diff(np.unique(xs)))) and b.upper[1] == pytest.approx(np.ptp(xs) / 2)


def test_decay_bounds_and_minpeakdistance_and_margin():
    xs = X_IRR
    dx, span = np.median(np.diff(xs)), np.ptp(xs)
    for fam in ("adc", "emg"):
        b = adc_bounds(xs, family=fam, max_efold=3, steps_to_vanish=7)
        i = len(adc_par_names(fam)) - 1
        assert b.lower[i] == pytest.approx(1 / (3 * span)) and b.upper[i] == pytest.approx(7 / dx)
    xs = np.arange(0, 21.0)
    b1, b4 = adc_bounds(xs, minpeakdistance=1), adc_bounds(xs, minpeakdistance=4)
    assert (b1.upper[0], b4.upper[0], b1.lower[1], b4.lower[1]) == (19, 16, 1, 4)
    e1, e4 = adc_bounds(xs, family="emg", minpeakdistance=1), adc_bounds(xs, family="emg", minpeakdistance=4)
    assert (e1.upper[0], e4.upper[0]) == (19, 16)
    b = adc_bounds(X_REG, margin=0)
    assert b.lower[0] == X_REG.min() and b.upper[1] == np.ptp(X_REG)


def test_shift_and_rescale_equivariance():
    for fam in ("adc", "emg"):
        b0, b1 = adc_bounds(X_REG, family=fam), adc_bounds(X_REG + 1000, family=fam)
        assert b1.lower[0] == pytest.approx(b0.lower[0] + 1000) and b1.upper[0] == pytest.approx(b0.upper[0] + 1000)
        np.testing.assert_allclose(b1.lower[1:], b0.lower[1:]); np.testing.assert_allclose(b1.upper[1:], b0.upper[1:])
    s = 10
    b0, b1 = adc_bounds(X_REG), adc_bounds(X_REG * s)
    np.testing.assert_allclose(b1.lower[:2], b0.lower[:2] * s); np.testing.assert_allclose(b1.upper[:2], b0.upper[:2] * s)
    np.testing.assert_allclose(b1.lower[2], b0.lower[2]); np.testing.assert_allclose(b1.lower[3], b0.lower[3] / s)
    np.testing.assert_allclose(b1.upper[3], b0.upper[3] / s)
    e0, e1 = adc_bounds(X_REG, family="emg"), adc_bounds(X_REG * s, family="emg")
    np.testing.assert_allclose(e1.lower[:2], e0.lower[:2] * s); np.testing.assert_allclose(e1.upper[2], e0.upper[2] / s)


def test_contains_true_parameters_and_documented_risk():
    x, _ = make_adc_data()
    b = adc_bounds(x, n_terms=2)
    p = np.array([5, 10, 0.35, 0.1, 55, 12, 0.3, 0.12])
    assert np.all((p >= b.lower) & (p <= b.upper))
    xe, _ = make_emg_data()
    be = adc_bounds(xe, n_terms=2, family="emg")
    pe = np.array([30, 4, 0.10, 70, 5, 0.12])
    assert np.all((pe >= be.lower) & (pe <= be.upper))
    b = adc_bounds(X_REG)  # rise width can fall below one grid step: documented behaviour
    assert b.lower[2] * b.upper[1] < 1.0


def test_minimal_grids():
    assert len(adc_bounds(np.arange(11)).lower) == 4
    assert len(adc_bounds([0, 1, 2], minpeakdistance=1).lower) == 4
    assert len(adc_bounds(np.arange(5), minpeakdistance=3).lower) == 4


def test_errors():
    with pytest.raises(ValueError, match="should be one of"):
        adc_bounds(X_REG, family="rbf")
    for bad in ("a", None, [0, np.nan, 2, 3], [0, np.inf, 2, 3]):
        with pytest.raises(ValueError, match="`x` must be a numeric vector of finite values"):
            adc_bounds(bad)
    msg = "at least `minpeakdistance \\+ 2` distinct values"
    for x, kw in (([0, 1], {}), ([0], {}), ([1, 1, 1, 2, 2], {}), (np.arange(4), dict(minpeakdistance=3))):
        with pytest.raises(ValueError, match=msg):
            adc_bounds(x, **kw)
    for nm in ("n_terms", "minpeakdistance"):
        for bad in (0, -1, 1.5, np.nan, [1, 2], "2", np.inf):
            with pytest.raises(ValueError, match=f"`{nm}` must be a single positive whole number"):
                adc_bounds(X_REG, **{nm: bad})
    for nm in ("min_sdlog", "max_sdlog", "max_efold", "steps_to_vanish"):
        for bad in (0, -1, np.nan, np.inf, [1, 2], "a"):
            with pytest.raises(ValueError, match=f"`{nm}` must be a single positive number"):
                adc_bounds(X_REG, **{nm: bad})
    for bad in (-0.1, np.nan, [0, 1], "a"):
        with pytest.raises(ValueError, match="`margin` must be a single non-negative number"):
            adc_bounds(X_REG, margin=bad)
    adc_bounds(X_REG, margin=0)
    for kw in (dict(min_sdlog=1, max_sdlog=0.5), dict(min_sdlog=1, max_sdlog=1), dict(family="emg", min_sdlog=2, max_sdlog=1)):
        with pytest.raises(ValueError, match="`min_sdlog` must be less than `max_sdlog`"):
            adc_bounds(X_REG, **kw)
    for kw in (dict(ratebounds=[1e-3, 1e3]), dict(xbounds=[0.1, 0.9]), dict(accumulation_rate=1)):
        with pytest.raises(TypeError):
            adc_bounds(X_REG, **kw)
