# adcPy

Production-oriented Python implementation of the **Accumulation-Decay Curves (ADC)** framework, kept alongside the reference R implementation (the `adc` R package) in this repository.

`adcPy` is an **R-compatible univariate ADC core**: it ports the current R `adc` architecture: two curve families (`adc`, `emg`), unit-area design matrices, non-negative ridge variable projection, bounded nonlinear optimization with data-driven bounds, automatic starting values, normalization, effective degrees of freedom, fit metrics, and a comparison against other curve-fitting methods.

## Installation

The package uses a `src/` layout (`src/adcpy/`), so install it from the `adcPy` folder (the one containing `pyproject.toml`):

```bash
cd adcPy
python -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[dev]"
```

Core-only installation (NumPy, SciPy, pandas, PyYAML):

```bash
python -m pip install -e .
```

Plotting `adc_compare` results needs matplotlib, available as the `plot` extra (it is also included in `dev` and `all`):

```bash
python -m pip install -e ".[plot]"
```
Check the install:

```bash
python -c "import adcpy; print(adcpy.__version__)"
adc --help
```

If the install succeeds but `import adcpy` fails, `python -m pip show -f adcpy` should list `adcpy/*.py` files; if it lists only a `.dist-info` folder, the package directory is not at `src/adcpy/`.

## Quick start: R-compatible univariate API

```python
import numpy as np
from adcpy import adc, adc_metrics, design_matrix

x = np.linspace(0.01, 1.0, 200)
# Columns of design_matrix() have unit area, so the weights are the term areas.
true_pars = [0.00, 0.20, 0.30, 5.0,    # (start, median_lag, sdlog, decay_rate) for term 1
             0.40, 0.15, 0.30, 8.0]    # term 2
y = design_matrix(x, true_pars) @ np.array([2.0, 1.5])

fit = adc(x, y, n_terms=2)               # peaks are located automatically
print(fit.coefficients)
print(adc_metrics(y, fit.fitted_values, edf=fit.edf))
```

Pass `start=` (a table with one row per term) instead of `n_terms=` to supply your own starting values.

### The model

Each term is a unit-area curve scaled by a non-negative weight (`linear_scale`). With `family="adc"` a term has parameters `start`, `median_lag`, `sdlog`, `decay_rate`:

```text
d = max(x - start, 0)
LogNormalCDF(d; meanlog=log(median_lag), sdlog) * exp(-decay_rate * d)
```

With `family="emg"` the parameters are `xmedian`, `sd`, `decay_rate`:

```text
NormalCDF(x; xmedian, sd) * exp(-decay_rate * (x - xmedian))
```

Fitting proceeds by variable projection: for each candidate set of nonlinear parameters the weights (and optional intercept) are profiled out with non-negative ridge regression (`alpha` is the ridge penalty), and the nonlinear parameters are optimized within data-driven bounds (`adc_bounds()`). By default `x` is rescaled to [0, 1] and `y` to unit area, and all results are reported in the original units.

Main functions: `adc`, `adc_start`, `adc_bounds`, `adc_normalize`, `adc_unnormalize`, `adc_metrics`, `adc_compare`, `adc_compare_plot`, `design_matrix`, `ridge`, `varpro`, `adc_basis`, `emg_basis`.

### ADC core

Use `adcpy.adc_basis()` / `adcpy.emg_basis()` (formulas above).

### Comparing ADC with other curve-fitting methods

`adc_compare()` fits ADC and a smoothing spline, a GAM, a positivity-constrained GAM, and a Fourier regression to the same data, and reports the same metrics for each (`edf`, `rmse`, `rel_error`, `ccc`, `aic`, roughness, total-variation ratio, turning points, and fit time). It makes two comparisons: each method at its own selected complexity, and each method forced to the `edf` of the ADC fit. Passing `frontier_terms` repeats the matched comparison over several ADC term counts.

```python
from adcpy import adc, adc_compare, adc_compare_plot

fit = adc(x, y, n_terms=2)
cmp = adc_compare(x, y, adc_fit=fit, methods=["spline", "gam", "fft"])
print(cmp)                                        # selected and matched tables
cmp.matched                                       # DataFrame
adc_compare_plot(cmp, "fit", which="matched")     # also "acf" and "frontier"
```

The comparison methods are implemented in Python (`src/adcpy/compare.py`) because SciPy has no equivalent of R's `smooth.spline` or `mgcv`. The spline and Fourier methods follow the R definitions; the GAM mirrors `mgcv::gam(s(x, bs = "bs"), method = "REML")`. The `scasm` method is an approximation (non-negative penalized B-spline, GCV selection) and supports only the `"+"` constraint. Results are close to, but not identical with, R for the spline and GAM.

### Univariate configuration

```yaml
pipeline: univariate
input:
  path: data.csv
  x_column: x
  y_column: y
model:
  n_terms: 2               # or `start:` (see the schema)
  family: adc              # adc | emg
  normalize: true
  minpeakdistance: 3
  alpha: 0.01              # ridge penalty on the term weights
  intercept: false
  nonnegative: true
  jacobian: kaufman        # kaufman | numeric
  maxiter: 200
  options: {}              # extra adc() arguments (peak_spacing, min_sdlog, max_sdlog, ...)
output:
  directory: output/univariate
```

Outputs are `fit.csv`, `coefficients.csv`, and `metrics.json` (metrics, `edf`, `sse`, `normalization`, and the starting values used). Information criteria use the fit's effective degrees of freedom. A user-supplied `start` is interpreted in normalized units when `normalize: true`, as in the R package.

Configuration keys from the earlier GDC release (`basis`, `peak_estimates`, `peak_detection`, `ridge_lambda`, `initial_rate`, `bounds`, `seed`, and the univariate `preprocess` block) are no longer accepted by the schema.


## Architecture

```text
adcPy/
├── src/adcpy/
│   ├── validation.py         # input checks (check_vector, check_scalar, ...)
│   ├── basis.py              # adc_basis, emg_basis
│   ├── bounds.py             # adc_par_names, adc_bounds
│   ├── design.py             # unit-area design matrix
│   ├── regression.py         # ridge (non-negative) + variable-projection residual
│   ├── prepare.py            # normalize/unnormalize, findpeaks, automatic starting values
│   ├── fit.py                # adc(), Kaufman Jacobian, effective degrees of freedom
│   ├── metrics.py            # fit metrics
│   ├── compare.py            # adc_compare(), adc_compare_plot()
│   ├── cli.py                # `adc run --config ...`
├── tests/
├── examples/
└── pyproject.toml
```

## Tests

```bash
pytest
# or
make test
```

The unit suite mirrors the R test files: input validation, basis curves, bounds, design matrices, ridge and variable projection, normalization and starting values, fitting (including the Jacobian and effective degrees of freedom), metrics, comparison methods, endpoint edge cases.

## Development

```bash
make install
make test
make lint
```

Python CI is defined in `.github/workflows/python-ci.yml` for Python 3.10-3.12.

## License

MIT License. Copyright (c) 2026 Battelle Energy Alliance, LLC.