"""Port of test-basis.R."""
import numpy as np
import pytest
from scipy.stats import lognorm, norm

from adcpy import adc_basis, emg_basis
from helpers import make_adc_data, make_emg_data

KW = dict(median_lag=5, sdlog=0.3, decay_rate=0.1)


# ---- adc_basis ------------------------------------------------------------------------------
def test_adc_zero_up_to_start_and_positive_after():
    x = np.arange(0, 50.5, 0.5)
    b = adc_basis(x, median_lag=10, sdlog=0.35, decay_rate=0.1, start=5)
    assert b.shape == x.shape
    assert np.all(b[x <= 5] == 0) and np.all(b[x > 5] > 0)


def test_adc_matches_plnorm_times_exp():
    x = np.linspace(0, 100, 150)
    b = adc_basis(x, median_lag=10, sdlog=0.35, decay_rate=0.1, start=5)
    after = x > 5
    want = lognorm.cdf(x[after] - 5, s=0.35, scale=10) * np.exp(-0.1 * (x[after] - 5))
    np.testing.assert_allclose(b[after], want, rtol=1e-8)


def test_adc_default_start_zero_and_median_location():
    x = np.arange(0, 21.0)
    np.testing.assert_allclose(adc_basis(x, 4, 0.4, 0.1), adc_basis(x, 4, 0.4, 0.1, start=0))
    assert adc_basis(7 + 12, median_lag=12, sdlog=0.3, decay_rate=0, start=7)[0] == pytest.approx(0.5)


def test_adc_decay_shape():
    x = np.linspace(0, 200, 300)
    b = adc_basis(x, median_lag=10, sdlog=0.3, decay_rate=0, start=5)
    assert np.all(np.isfinite(b)) and np.all(np.diff(b) >= 0)
    assert b[-1] == pytest.approx(1, abs=1e-8)
    x = np.arange(0, 100.05, 0.1)
    b = adc_basis(x, median_lag=10, sdlog=0.35, decay_rate=0.1, start=5)
    ipk = int(np.argmax(b))
    assert x[ipk] > 5 and ipk < len(x) - 1 and b[-1] < b[ipk]


def test_adc_vectorised_and_empty():
    assert adc_basis(np.array([]), **KW).size == 0
    assert adc_basis(3, **KW).size == 1


def test_adc_validates_x():
    for bad in ("a", None, True):
        with pytest.raises(ValueError, match="numeric"):
            adc_basis(bad, **KW)


def test_adc_parameter_validation():
    x = np.arange(1, 11)
    for nm, bad, msg in (("median_lag", 0, "`median_lag` must be positive"), ("median_lag", -1, "`median_lag` must be positive"),
                         ("sdlog", 0, "`sdlog` must be positive"), ("sdlog", -0.3, "`sdlog` must be positive"),
                         ("decay_rate", -0.1, "`decay_rate` must be non-negative")):
        with pytest.raises(ValueError, match=msg):
            adc_basis(x, **{**KW, nm: bad})
    for nm in ("median_lag", "sdlog", "decay_rate", "start"):
        for bad in ([1, 2], np.nan, np.inf, "5"):
            with pytest.raises(ValueError, match=f"`{nm}` must be a single finite number"):
                adc_basis(x, **{**KW, "start": 0, nm: bad})


def test_adc_allows_negative_start_and_rejects_removed_argument():
    b = adc_basis(np.array([-10, -5, 0, 5.0]), median_lag=5, sdlog=0.3, decay_rate=0.1, start=-8)
    assert b[0] == 0 and np.all(b[1:] > 0)
    with pytest.raises(TypeError):
        adc_basis(np.arange(1, 11), accumulation_rate=2, **KW)
    with pytest.raises(TypeError):
        adc_basis(np.arange(1, 11), median_lag=5, decay_rate=0.1)


# ---- emg_basis ------------------------------------------------------------------------------
def test_emg_matches_pnorm_times_exp():
    x = np.linspace(-20, 120, 200)
    b = emg_basis(x, xmedian=30, sd=5, decay_rate=0.05)
    np.testing.assert_allclose(b, norm.cdf(x, 30, 5) * np.exp(-0.05 * (x - 30)), rtol=1e-8, atol=1e-300)


def test_emg_value_at_median():
    assert emg_basis(30, xmedian=30, sd=5, decay_rate=0)[0] == pytest.approx(0.5)
    assert emg_basis(30, xmedian=30, sd=5, decay_rate=0.2)[0] == pytest.approx(0.5)


def test_emg_extreme_x_is_finite_and_nonnegative():
    x = np.array([-1e6, -1e3, 0, 1e3, 1e6])
    for rate in (0.05, 0, 10):
        b = emg_basis(x, xmedian=30, sd=5, decay_rate=rate)
        assert np.all(np.isfinite(b)) and np.all(b >= 0)
    b0 = emg_basis(x, xmedian=30, sd=5, decay_rate=0)
    assert b0[-1] == pytest.approx(1) and b0[0] == 0


def test_emg_shape_and_empty():
    x = np.arange(0, 100.05, 0.1)
    b = emg_basis(x, xmedian=30, sd=5, decay_rate=0.05)
    ipk = int(np.argmax(b))
    assert x[ipk] > 10 and ipk < len(x) - 1 and b[-1] < b[ipk]
    assert np.all(np.diff(emg_basis(np.linspace(0, 100, 200), 30, 5, 0)) >= 0)
    assert emg_basis(np.array([]), 30, 5, 0.05).size == 0
    b = emg_basis(np.array([-10, 0, 10.0]), xmedian=-5, sd=2, decay_rate=0.1)
    assert np.all(np.isfinite(b)) and np.all(b >= 0)


def test_emg_validation():
    for bad in ("a", None):
        with pytest.raises(ValueError, match="numeric"):
            emg_basis(bad, xmedian=30, sd=5, decay_rate=0.05)
    x = np.arange(1, 11)
    with pytest.raises(ValueError, match="`sd` must be positive"):
        emg_basis(x, xmedian=5, sd=0, decay_rate=0.1)
    with pytest.raises(ValueError, match="`sd` must be positive"):
        emg_basis(x, xmedian=5, sd=-1, decay_rate=0.1)
    with pytest.raises(ValueError, match="`decay_rate` must be non-negative"):
        emg_basis(x, xmedian=5, sd=1, decay_rate=-0.1)
    base = dict(xmedian=5, sd=1, decay_rate=0.1)
    for nm in base:
        for bad in ([1, 2], np.nan, np.inf, "5"):
            with pytest.raises(ValueError, match=f"`{nm}` must be a single finite number"):
                emg_basis(x, **{**base, nm: bad})
    with pytest.raises(TypeError):
        emg_basis(x, accumulation_rate=2, **base)
    with pytest.raises(TypeError):
        emg_basis(x, xmedian=5, decay_rate=0.1)


def test_helper_data_is_valid():
    for fn in (make_adc_data, make_emg_data):
        x, y = fn(n=120)
        assert len(x) == len(y) == 120 and np.all(np.isfinite(y)) and np.all(y >= 0) and np.all(np.diff(x) > 0)
