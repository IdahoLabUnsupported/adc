"""Regression tests for the smoothing step of adc_start (prepare._smooth)."""
import numpy as np
import pytest

from adcpy.prepare import _smooth, adc_normalize, adc_start, findpeaks


def _uneven_skewed_series(seed=0):
    """Fine grid steps at one end, a skewed hump near the left edge, spiky on the short side.

    Mimics a solar spectrum: the smoothing step of adc_start used to return a curve with no
    interior peak (oscillating at the left edge) for data like this.
    """
    rng = np.random.default_rng(seed)
    segments = [(0.20, 0.25, 1e-4), (0.25, 0.40, 5e-4), (0.40, 0.80, 2e-3), (0.80, 2.0, 1e-2), (2.0, 4.0, 5e-2)]
    x = np.unique(np.concatenate([np.arange(a, b, s) for a, b, s in segments]))
    y = 2100 * np.exp(-0.5 * (np.log(x / 0.45) / 0.55) ** 2)
    y = np.where(x < 0.5, y * rng.uniform(0.45, 1.0, x.size), y)
    return x, y


def test_smooth_keeps_the_main_peak_on_uneven_grid():
    x, y = _uneven_skewed_series()
    xn, yn, _ = adc_normalize(x, y)
    smoothed = _smooth(xn, yn)
    assert np.all(np.isfinite(smoothed))
    assert abs(xn[np.argmax(smoothed)] - xn[np.argmax(yn)]) < 0.05
    assert smoothed.min() > -0.05 * yn.max()          # no large oscillations at the edges


def test_adc_start_finds_the_peak_on_uneven_grid():
    x, y = _uneven_skewed_series()
    xn, yn, _ = adc_normalize(x, y)
    start = adc_start(xn, yn, npeaks=1)
    assert abs(start["x_peak"].iloc[0] - xn[np.argmax(yn)]) < 0.05


def test_smooth_recovers_a_smooth_curve():
    rng = np.random.default_rng(1)
    x = np.linspace(0, 1, 300)
    truth = np.exp(-((x - 0.3) / 0.1) ** 2) + 0.5 * np.exp(-((x - 0.7) / 0.08) ** 2)
    smoothed = _smooth(x, truth + rng.normal(0, 0.05, x.size))
    assert np.sqrt(np.mean((smoothed - truth) ** 2)) < 0.03
    assert findpeaks(smoothed, minpeakdistance=10, npeaks=2).shape[0] == 2


def test_smooth_short_series_is_returned_unchanged():
    y = np.array([1.0, 2.0, 1.5, 3.0])
    assert np.array_equal(_smooth(np.arange(4.0), y), y)