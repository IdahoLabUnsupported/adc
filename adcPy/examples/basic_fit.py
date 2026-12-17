"""Fit a two-term accumulation-decay curve and report fit quality."""
import numpy as np

import adcpy
#from adcPy import adc, adc_metrics, design_matrix

# Simulate: each column of the design matrix is a unit-area curve, so the weights below
# are the areas of the two terms. Parameters are stacked per term as
# (start, median_lag, sdlog, decay_rate).
x = np.linspace(0.01, 1.0, 200)
true_pars = [0.00, 0.20, 0.30, 5.0,   # term 1
             0.40, 0.15, 0.30, 8.0]   # term 2
y = adcpy.design_matrix(x, true_pars) @ np.array([2.0, 1.5])

# Let adc() locate the two peaks itself ...
fit = adcpy.adc(x, y, n_terms=2)
print(fit.coefficients)
print(adcpy.adc_metrics(y, fit.fitted_values, edf=fit.edf))

# ... or supply the starting values yourself (in normalized units: x scaled to [0, 1] by its
# range and y to unit area when normalize=True, the default).
# fit = adc(x, y, start=my_start_table)
