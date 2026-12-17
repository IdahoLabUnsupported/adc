# Accumulation-Decay Curves (ADC)

This repository keeps the reference R package and the production Python implementation side by side:

```text
adc/
├── adcR/   # reference R implementation
└── adcPy/  # Python port 
```

ADC models a signal as a sum of non-negative, unit-area curves, each rising as a lognormal accumulation and then decaying exponentially (or, for the `emg` family, a normal accumulation with exponential decay). Each term has a weight (`linear_scale`) and a few shape parameters; the number of terms is chosen by the user, and starting values can be found automatically.

## `adcR`

`adcR` is the reference implementation. It provides:

- two curve families: `adc` (`start`, `median_lag`, `sdlog`, `decay_rate`) and `emg` (`xmedian`, `sd`, `decay_rate`);
- unit-area design-matrix construction (`design_matrix()`);
- non-negative ridge regression (`ridge()`) used inside a variable-projection objective (`varpro()`);
- bounded nonlinear fitting with data-driven bounds (`adc_bounds()`), an optional Kaufman Jacobian, and normalization of `x` and `y` that is undone on output (`adc()`, `adc_normalize()`, `adc_unnormalize()`);
- automatic starting values from detected peaks (`adc_start()`);
- fit metrics, including effective degrees of freedom and generalized cross-validation (`adc_metrics()`);
- a comparison harness against spline, GAM, `scasm` and Fourier fits (`adc_compare()`), used by the vignettes;
- `testthat` tests and vignettes.

See the `adcR` package documentation and vignettes for R usage.

## `adcPy`

`adcPy` ports the current `adcR` functionality to Python.

The Python core mirrors the R functions one for one (`adc`, `adc_start`, `adc_bounds`, `adc_normalize`, `adc_metrics`, ...), using SciPy in place of `minpack.lm`, `nnls`, `pracma` and `smooth.spline`. `adc_compare()` is not ported. Exact coefficients can differ slightly between the two languages; see [`adcPy/R_PARITY.md`](adcPy/R_PARITY.md).

Key additions for production use include:

- installable Python package (`src/` layout) with an `adc` command-line interface;
- config-driven univariate and spectral pipelines, with a JSON Schema for the configuration;
- matrix and long-form spectral input support;
- unit tests that mirror the R tests, plus an R-to-Python reference comparison, and CI;
- Docker and Docker Compose setup;
- examples and migration documentation.

Start with [`adcPy/README.md`](adcPy/README.md). If you are coming from the earlier GDC release, see [`adcPy/MIGRATION.md`](adcPy/MIGRATION.md): the package, CLI, configuration keys and several defaults changed with the move from growth-decay to accumulation-decay curves.

## Verifying the two implementations agree

`adcPy/tests/reference/make_reference.R` runs the R package on a deterministic data set and writes `reference.json`; `adcPy/tests/test_reference.py` then compares the Python results against it (tight tolerances for the deterministic pieces, looser ones for optimizer output).

## License

MIT License. See [`LICENSE`](LICENSE).

## AI / SI Usage

AI tools (Claude Sonnet 5.5) were used during development to assist with boilerplate drafting, refactoring, debugging, testing ideas, and documenting. All generated code was reviewed, modified, tested, and verified by the authors, who take full responsibility for the codebase.