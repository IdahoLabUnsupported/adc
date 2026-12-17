"""Port of test-design_matrix.R."""
import numpy as np
import pytest

from adcpy import adc_basis, design_matrix, emg_basis
from helpers import make_adc_data, make_emg_data, trapz

ADC_P1, ADC_P2 = [5, 10, 0.35, 0.05], [50, 15, 0.25, 0.10]
ADC_PARS = ADC_P1 + ADC_P2
EMG_P1, EMG_P2 = [30, 5, 0.05], [70, 6, 0.10]
EMG_PARS = EMG_P1 + EMG_P2


def areas(x, X):
    return np.array([trapz(x, X[:, j]) for j in range(X.shape[1])])


def test_shape_and_term_size():
    x = np.linspace(0, 100, 120)
    assert design_matrix(x, ADC_PARS).shape == (120, 2)
    assert design_matrix(x, EMG_PARS, family="emg").shape == (120, 2)
    assert design_matrix(x, ADC_P1).shape == (120, 1)
    assert design_matrix(x, ADC_PARS + [20, 8, 0.4, 0.02]).shape == (120, 3)
    assert design_matrix(x, ADC_P1 * 3).shape[1] == 3
    assert design_matrix(x, EMG_P1 * 4, family="emg").shape[1] == 4  # 12 values: 3 adc terms but 4 emg terms


def test_defaults_integer_and_nonpositive_x():
    x = np.linspace(0, 100, 80)
    np.testing.assert_allclose(design_matrix(x, ADC_PARS), design_matrix(x, ADC_PARS, family="adc", unit_area=True))
    assert design_matrix(np.arange(1, 51), [5, 10, 0.35, 0.05]).shape == (50, 1)
    xn = np.linspace(-10, 10, 80)
    X = design_matrix(xn, [-5, 4, 0.3, 0.1])
    assert np.all(np.isfinite(X)) and np.all(X[xn <= -5, 0] == 0) and np.any(X[:, 0] > 0)


def test_raw_columns_match_basis_functions():
    x = np.linspace(0, 100, 150)
    X = design_matrix(x, ADC_PARS, unit_area=False)
    np.testing.assert_allclose(X[:, 0], adc_basis(x, median_lag=10, sdlog=0.35, decay_rate=0.05, start=5))
    np.testing.assert_allclose(X[:, 1], adc_basis(x, median_lag=15, sdlog=0.25, decay_rate=0.10, start=50))
    E = design_matrix(x, EMG_PARS, family="emg", unit_area=False)
    np.testing.assert_allclose(E[:, 0], emg_basis(x, xmedian=30, sd=5, decay_rate=0.05))
    np.testing.assert_allclose(E[:, 1], emg_basis(x, xmedian=70, sd=6, decay_rate=0.10))


def test_unit_area_columns():
    x = np.linspace(0, 100, 150)
    for fam, pars in (("adc", ADC_PARS), ("emg", EMG_PARS)):
        X = design_matrix(x, pars, family=fam)
        np.testing.assert_allclose(areas(x, X), 1.0, rtol=1e-10)
        raw = design_matrix(x, pars, family=fam, unit_area=False)
        for j in range(raw.shape[1]):
            np.testing.assert_allclose(X[:, j], raw[:, j] / trapz(x, raw[:, j]), rtol=1e-8)


def test_non_uniform_grid():
    rng = np.random.default_rng(1)
    x = np.sort(np.concatenate([[0, 100], rng.uniform(0, 100, 120)]))
    np.testing.assert_allclose(areas(x, design_matrix(x, ADC_PARS)), 1.0, rtol=1e-10)


def test_reproduces_helper_data():
    x, y = make_adc_data()
    pars = [5, 10, 0.35, 0.1, 55, 12, 0.3, 0.12]
    raw = design_matrix(x, pars, unit_area=False)
    np.testing.assert_allclose(raw @ [3, 2], y, rtol=1e-8)
    X = design_matrix(x, pars)
    np.testing.assert_allclose(X @ (np.array([3, 2]) * areas(x, raw)), y, rtol=1e-8)
    xe, ye = make_emg_data()
    eraw = design_matrix(xe, [30, 4, 0.10, 70, 5, 0.12], family="emg", unit_area=False)
    np.testing.assert_allclose(eraw @ [3, 2], ye, rtol=1e-8)


def test_degenerate_terms_are_zeroed_with_warning():
    x = np.linspace(0, 100, 100)
    with pytest.warns(RuntimeWarning, match="Term 2 has zero area"):
        X = design_matrix(x, ADC_P1 + [500, 10, 0.3, 0.1])
    assert not np.isnan(X).any() and np.all(X[:, 1] == 0) and np.any(X[:, 0] > 0)
    assert trapz(x, X[:, 0]) == pytest.approx(1, abs=1e-10)
    with pytest.warns(RuntimeWarning, match="Term 1 has zero area"):  # median far beyond the grid
        assert np.all(design_matrix(x, [5, 1e6, 0.05, 0.1]) == 0)
    with pytest.warns(RuntimeWarning, match="Term 2 has zero area"):
        X = design_matrix(x, EMG_P1 + [1e6, 1, 0.1], family="emg")
    assert np.all(X[:, 1] == 0) and np.any(X[:, 0] > 0)
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert np.all(design_matrix(x, [500, 10, 0.3, 0.1], unit_area=False) == 0)


def test_argument_validation():
    x = np.linspace(0, 100, 20)
    with pytest.raises(ValueError, match="should be one of"):
        design_matrix(x, ADC_P1, family="rbf")
    msg = "strictly increasing numeric vector"
    for bad in ([0.1, 0.1, 0.2], [3, 2, 1], [1, 3, 2], [1], [], [1, np.nan, 3], [1, np.inf, 3], ["a", "b", "c"], None):
        with pytest.raises(ValueError, match=msg):
            design_matrix(bad, ADC_P1)
    for bad in ("yes", np.nan, 1, [True, False], None):
        with pytest.raises(ValueError, match="`unit_area` must be TRUE or FALSE"):
            design_matrix(x, ADC_P1, unit_area=bad)


def test_pars_validation():
    x = np.linspace(0, 100, 20)
    for pars, fam, k in (([5, 10, 0.3], "adc", 4), (ADC_P1 + [1], "adc", 4), ([], "adc", 4),
                         ([30, 5], "emg", 3), (EMG_P1 + [1], "emg", 3), ([], "emg", 3), ([0.2, 20, 30], "adc", 4)):
        with pytest.raises(ValueError, match=f"multiple of {k}"):
            design_matrix(x, pars, family=fam)
    with pytest.raises(ValueError, match='family "adc"'):
        design_matrix(x, [1, 2], family="adc")
    with pytest.raises(ValueError, match='family "emg"'):
        design_matrix(x, [1, 2], family="emg")
    for bad in (["a", "b", "c", "d"], None):
        with pytest.raises(ValueError, match="`pars`"):
            design_matrix(x, bad)
    for pars, fam in (([5, 10, 0.3, np.nan], "adc"), ([5, 10, 0.3, np.inf], "adc"), ([30, np.nan, 0.1], "emg")):
        with pytest.raises(ValueError, match="finite"):
            design_matrix(x, pars, family=fam)
    with pytest.raises(TypeError):
        design_matrix(x, ADC_P1, accumulation_rate=2)


def test_parameter_errors_propagate_from_basis():
    x = np.linspace(0, 100, 20)
    for pars, fam, msg in ((ADC_P1 + [5, 0, 0.3, 0.1], "adc", "`median_lag` must be positive"),
                           (ADC_P1 + [5, -10, 0.3, 0.1], "adc", "`median_lag` must be positive"),
                           (ADC_P1 + [5, 10, 0, 0.1], "adc", "`sdlog` must be positive"),
                           ([5, 10, -0.3, 0.1], "adc", "`sdlog` must be positive"),
                           (ADC_P1 + [5, 10, 0.3, -0.1], "adc", "`decay_rate` must be non-negative"),
                           (EMG_P1 + [30, 0, 0.1], "emg", "`sd` must be positive"),
                           ([30, -5, 0.1], "emg", "`sd` must be positive"),
                           ([30, 5, -0.1], "emg", "`decay_rate` must be non-negative")):
        with pytest.raises(ValueError, match=msg):
            design_matrix(x, pars, family=fam)


def test_zero_decay_rate_allowed():
    x = np.linspace(0, 100, 60)
    assert design_matrix(x, [5, 10, 0.3, 0], unit_area=False)[-1, 0] == pytest.approx(1, abs=1e-6)
    assert np.all(np.isfinite(design_matrix(x, [30, 5, 0], family="emg")))
