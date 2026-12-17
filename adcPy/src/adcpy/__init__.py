"""Python implementation of the Accumulation-Decay Curves (ADC) framework."""
from adcpy.basis import adc_basis, emg_basis
from adcpy.bounds import ADCBounds, adc_bounds, adc_par_names
from adcpy.compare import ADCCompare, adc_compare, adc_compare_plot
from adcpy.design import design_matrix
from adcpy.fit import ADCFitResult, adc, adc_edf, adc_kaufman_jacobian, adc_term_median
from adcpy.metrics import adc_metrics
from adcpy.prepare import ADCScaling, adc_normalize, adc_start, adc_unnormalize, findpeaks
from adcpy.regression import RidgeResult, ridge, varpro

__all__ = [
    "ADCBounds", "ADCCompare", "ADCFitResult", "ADCScaling", "RidgeResult",
    "adc", "adc_basis", "adc_bounds", "adc_compare", "adc_compare_plot", "adc_edf",
    "adc_kaufman_jacobian", "adc_metrics",
    "adc_normalize", "adc_par_names", "adc_start", "adc_term_median", "adc_unnormalize",
    "design_matrix", "emg_basis", "findpeaks", "ridge", "varpro",
]

__version__ = "0.2.0"
