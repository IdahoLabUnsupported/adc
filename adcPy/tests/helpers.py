"""Shared test data (mirrors helper-data.R)."""
import numpy as np

from adcpy import adc_basis, emg_basis


def make_adc_data(n: int = 200):
    """Two well-separated lognormal-accumulation peaks, noise-free. True medians: 15 and 67."""
    x = np.linspace(0, 100, n)
    y = 3 * adc_basis(x, median_lag=10, sdlog=0.35, decay_rate=0.1, start=5) + 2 * adc_basis(
        x, median_lag=12, sdlog=0.3, decay_rate=0.12, start=55
    )
    return x, y


def make_emg_data(n: int = 200):
    """Two well-separated EMG-type peaks, noise-free. True medians: 30 and 70."""
    x = np.linspace(0, 100, n)
    y = 3 * emg_basis(x, xmedian=30, sd=4, decay_rate=0.10) + 2 * emg_basis(x, xmedian=70, sd=5, decay_rate=0.12)
    return x, y


def trapz(x, col):
    return float(np.trapezoid(col, x))
