"""Port of test-check_inputs.R."""
import numpy as np
import pytest

from adcpy import adc_par_names
from adcpy.validation import (
    check_basis_pars, check_flag, check_pars, check_scalar, check_start, check_steps, check_vector,
)

NA = np.nan


def pars_row(family, **over):
    defaults = (
        dict(start=5, median_lag=10, sdlog=0.3, decay_rate=0.1)
        if family == "adc"
        else dict(xmedian=30, sd=5, decay_rate=0.1)
    )
    defaults.update(over)
    return [defaults[n] for n in adc_par_names(family)]


# ---- check_vector ---------------------------------------------------------------------------
def test_check_vector_passes():
    assert check_vector([0.1, 0.2, 0.3]) is None
    assert check_vector(np.arange(1, 6)) is None
    assert check_vector([0.1, 0.2, 0.3], [0.5, 1.2, 3.7]) is None
    assert check_vector([0.1, 0.2], [-5, 100]) is None


def test_check_vector_allows_nonpositive_x_by_default():
    check_vector([-2, 0, 2])
    check_vector([0, 1, 2], positive=False)
    check_vector([0.1, 1, 2], positive=True)
    for bad in ([0, 1, 2], [-1, 2, 3]):
        with pytest.raises(ValueError, match="strictly positive"):
            check_vector(bad, positive=True)


@pytest.mark.parametrize("bad", [["a", "b"], True, None, np.eye(2), np.zeros((2, 3))])
def test_check_vector_x_must_be_numeric_vector(bad):
    with pytest.raises(ValueError, match="numeric vector"):
        check_vector(bad)


def test_check_vector_length_finite_order():
    for bad in ([], [1]):
        with pytest.raises(ValueError, match="length >= 2"):
            check_vector(bad)
    for bad in ([1, NA, 3], [1, np.inf, 3], [-np.inf, 1, 3]):
        with pytest.raises(ValueError, match="finite"):
            check_vector(bad)
    for bad in ([1, 1, 2], [3, 2, 1], [1, 3, 2]):
        with pytest.raises(ValueError, match="strictly increasing"):
            check_vector(bad)


def test_check_vector_max_is_strict_and_ordering_of_checks():
    check_vector([1, 2, 3], max=3)
    check_vector([1, 2, 3], max=np.inf)
    with pytest.raises(ValueError, match="above 2"):
        check_vector([1, 2, 3], max=2)
    with pytest.raises(ValueError, match="above 2.5"):
        check_vector([1, 2, 3], max=2.5)
    with pytest.raises(ValueError, match="strictly positive"):  # positivity before ordering
        check_vector([0, 2, 1], positive=True)
    with pytest.raises(ValueError, match="above 2"):  # max before ordering
        check_vector([3, 2, 1], max=2)


def test_check_vector_y_rules():
    check_vector([1, 2, 3], y=None)
    with pytest.raises(ValueError, match="`y`.*numeric vector"):
        check_vector([1, 2, 3], ["a", "b", "c"])
    with pytest.raises(ValueError, match="`y`.*numeric vector"):
        check_vector([1, 2, 3, 4], np.arange(1, 5).reshape(2, 2))
    for bad in ([1, NA, 3], [1, np.inf, 3]):
        with pytest.raises(ValueError, match="`y`.*finite"):
            check_vector([1, 2, 3], bad)
    for xs, ys in (([1, 2, 3], [1, 2]), ([1, 2], [1, 2, 3]), ([1, 2], [1])):
        with pytest.raises(ValueError, match="same length"):
            check_vector(xs, ys)
    with pytest.raises(ValueError, match="strictly increasing"):  # x is examined before y
        check_vector([1, 1, 2], ["not", "numeric", "y"])


# ---- check_scalar ---------------------------------------------------------------------------
def test_check_scalar_valid_and_invalid():
    for v in (1, 0.0001, 1e6, 3):
        assert check_scalar(v, "x") is None
    for bad in ("a", True, [1], None, [1, 2], [], NA, np.nan, np.inf, -np.inf):
        with pytest.raises(ValueError, match="`x`"):
            check_scalar(bad, "x")
    for bad in (0, -1):
        with pytest.raises(ValueError, match="strictly positive"):
            check_scalar(bad, "x")
    with pytest.raises(ValueError, match="`xmedian`"):
        check_scalar(-1, "xmedian")


def test_check_scalar_name_validation():
    for bad in (5, ["a", "b"], None, []):
        with pytest.raises(ValueError, match="non-missing character scalar"):
            check_scalar(1, bad)
    with pytest.raises(ValueError, match="non-missing character scalar"):  # name before value
        check_scalar(-1, None)


# ---- check_steps ----------------------------------------------------------------------------
def test_check_steps():
    for v in (3, 1, 9, 4):
        assert check_steps(v, "steps", n=10) is None
    check_steps(1, "steps", n=2)
    for bad in (0, -2):
        with pytest.raises(ValueError, match="`steps`.*strictly positive"):
            check_steps(bad, "steps", n=10)
    for bad in (NA, np.inf, [1, 2], "3"):
        with pytest.raises(ValueError, match="`steps`"):
            check_steps(bad, "steps", n=10)
    for bad in (2.5, 0.5):
        with pytest.raises(ValueError, match="whole number"):
            check_steps(bad, "steps", n=10)
    for v, n in ((10, 10), (11, 10), (2, 2)):
        with pytest.raises(ValueError, match="less than length"):
            check_steps(v, "steps", n=n)
    with pytest.raises(ValueError, match="`steps_to_vanish`"):
        check_steps(10, "steps_to_vanish", n=10)


# ---- check_flag -----------------------------------------------------------------------------
def test_check_flag():
    assert check_flag(True, "intercept") is None
    assert check_flag(False, "intercept") is None
    assert check_flag(np.True_, "intercept") is None
    for bad in ("yes", 1, NA, None, [True, False], []):
        with pytest.raises(ValueError, match="must be TRUE or FALSE"):
            check_flag(bad, "intercept")
    with pytest.raises(ValueError, match="`nonnegative`"):
        check_flag("a", "nonnegative")


# ---- check_basis_pars -----------------------------------------------------------------------
def test_check_basis_pars_passes_and_constraints():
    check_basis_pars(a=1, b=2)
    check_basis_pars()
    check_basis_pars(xmedian=-5, start=0)
    check_basis_pars(sd=1e-6, positive="sd")
    for bad in (0, -1):
        with pytest.raises(ValueError, match="`sd` must be positive"):
            check_basis_pars(sd=bad, positive="sd")
    check_basis_pars(sd=0, xmedian=-1, positive="other")
    check_basis_pars(decay_rate=0, nonnegative="decay_rate")
    check_basis_pars(decay_rate=2, nonnegative="decay_rate")
    with pytest.raises(ValueError, match="`decay_rate` must be non-negative"):
        check_basis_pars(decay_rate=-0.1, nonnegative="decay_rate")


@pytest.mark.parametrize("bad", [[1, 2], [], NA, np.inf, -np.inf, "1", True, None])
def test_check_basis_pars_requires_single_finite_number(bad):
    with pytest.raises(ValueError, match="`p` must be a single finite number"):
        check_basis_pars(p=bad)


def test_check_basis_pars_names_offender():
    with pytest.raises(ValueError, match="`b` must be a single finite number"):
        check_basis_pars(a=1, b=NA, c=3)
    with pytest.raises(ValueError, match="`b` must be positive"):
        check_basis_pars(a=1, b=-1, positive=("a", "b"))


# ---- check_pars -----------------------------------------------------------------------------
def test_check_pars_valid():
    assert check_pars(pars_row("adc"), "adc") is None
    assert check_pars(pars_row("emg"), "emg") is None
    check_pars(pars_row("adc"))  # default family
    check_pars(pars_row("adc") + pars_row("adc", start=55, median_lag=12), "adc")
    check_pars(pars_row("emg") + pars_row("emg", xmedian=70), "emg")
    check_pars(pars_row("adc", decay_rate=0), "adc")
    check_pars(pars_row("emg", decay_rate=0), "emg")
    check_pars(pars_row("adc", start=-10), "adc")
    check_pars(pars_row("emg", xmedian=-10), "emg")


def test_check_pars_type_and_family():
    with pytest.raises(ValueError, match="should be one of"):
        check_pars(pars_row("adc"), "rbf")
    for bad in ("a", None, np.array(pars_row("adc")).reshape(1, 4)):
        with pytest.raises(ValueError, match="`pars`.*numeric vector"):
            check_pars(bad, "adc")


def test_check_pars_length():
    for pars, fam, k in (([], "adc", 4), ([1, 2, 3], "adc", 4), (pars_row("adc") + [1], "adc", 4),
                         ([], "emg", 3), ([1, 2, 3, 4], "emg", 3), (pars_row("emg"), "adc", 4),
                         (pars_row("adc")[:3], "adc", 4)):
        with pytest.raises(ValueError, match=f"positive multiple of {k}"):
            check_pars(pars, fam)
    with pytest.raises(ValueError, match="start, median_lag, sdlog, decay_rate"):
        check_pars([1, 2], "adc")
    with pytest.raises(ValueError, match="xmedian, sd, decay_rate"):
        check_pars([1, 2], "emg")


def test_check_pars_values():
    for bad, fam in ((pars_row("adc", start=NA), "adc"), (pars_row("adc", median_lag=np.inf), "adc"),
                     (pars_row("emg", sd=np.nan), "emg"), (pars_row("emg", xmedian=-np.inf), "emg")):
        with pytest.raises(ValueError, match="finite"):
            check_pars(bad, fam)
    for nm, val, fam in (("median_lag", 0, "adc"), ("median_lag", -1, "adc"), ("sdlog", 0, "adc"),
                         ("sdlog", -0.3, "adc"), ("sd", 0, "emg"), ("sd", -5, "emg")):
        with pytest.raises(ValueError, match=f"`{nm}` in `pars` must be strictly positive"):
            check_pars(pars_row(fam, **{nm: val}), fam)
    for fam in ("adc", "emg"):
        with pytest.raises(ValueError, match="`decay_rate` in `pars` must be non-negative"):
            check_pars(pars_row(fam, decay_rate=-0.1), fam)


def test_check_pars_any_term_and_name():
    good, bad = pars_row("adc"), pars_row("adc", sdlog=-1)
    for combo in (good + bad, bad + good):
        with pytest.raises(ValueError, match="`sdlog`"):
            check_pars(combo, "adc")
    with pytest.raises(ValueError, match="`start`"):
        check_pars([1, 2], "adc", name="start")
    with pytest.raises(ValueError, match="`sdlog` in `start`"):
        check_pars(pars_row("adc", sdlog=-1), "adc", name="start")
    with pytest.raises(ValueError, match="`decay_rate` in `init`"):
        check_pars(pars_row("emg", decay_rate=-1), "emg", name="init")
    with pytest.raises(ValueError, match="`init`"):
        check_pars(good + [NA], "adc", name="init")


# ---- check_start ----------------------------------------------------------------------------
def adc_start_df():
    return {"start": [5, 55], "median_lag": [10, 12], "sdlog": [0.35, 0.3], "decay_rate": [0.1, 0.12]}


def emg_start_df():
    return {"xmedian": [30, 70], "sd": [4, 5], "decay_rate": [0.1, 0.12]}


def test_check_start_valid():
    import pandas as pd
    assert check_start(pd.DataFrame(adc_start_df()), "adc") is None
    check_start(adc_start_df(), "adc")
    check_start(emg_start_df(), "emg")
    check_start(adc_start_df())  # default family
    s = pd.DataFrame(adc_start_df())
    s["x_begin"], s["x_peak"], s["x_end"] = [0, 50], [15, 67], [40, 100]  # extra columns ignored
    check_start(s, "adc")
    check_start(pd.DataFrame(adc_start_df()).iloc[[0]], "adc")  # a single term
    check_start(pd.DataFrame(emg_start_df()).iloc[[1]], "emg")


def test_check_start_structure_errors():
    with pytest.raises(ValueError, match="should be one of"):
        check_start(adc_start_df(), "rbf")
    for bad in (np.array([5, 10, 0.3, 0.1]), None, "start"):
        with pytest.raises(ValueError, match="data frame or"):
            check_start(bad, "adc")
    s = adc_start_df(); del s["sdlog"]
    with pytest.raises(ValueError, match="`sdlog`"):
        check_start(s, "adc")
    s = adc_start_df(); s["accumulation_rate"] = s.pop("sdlog")  # the removed column name
    with pytest.raises(ValueError, match="`sdlog`"):
        check_start(s, "adc")
    with pytest.raises(ValueError, match="`xmedian`, `sd`, `decay_rate`"):
        check_start({}, "emg")
    with pytest.raises(ValueError, match="data frame or"):
        check_start(emg_start_df(), "adc")
    with pytest.raises(ValueError, match="data frame or"):
        check_start(adc_start_df(), "emg")


def test_check_start_column_type_and_length_errors():
    s = adc_start_df(); s["median_lag"] = ["10", "12"]
    with pytest.raises(ValueError, match="numeric vectors of one common"):
        check_start(s, "adc")
    s = adc_start_df(); s["start"] = [True, False]
    with pytest.raises(ValueError, match="numeric vectors of one common"):
        check_start(s, "adc")
    with pytest.raises(ValueError, match="common, non-zero length"):
        check_start({"start": [5, 55], "median_lag": 10, "sdlog": 0.3, "decay_rate": 0.1}, "adc")
    with pytest.raises(ValueError, match="common, non-zero length"):
        check_start({k: [] for k in adc_start_df()}, "adc")


def test_check_start_value_errors_are_attributed_to_the_right_column():
    s = adc_start_df(); s["sdlog"][1] = -1
    with pytest.raises(ValueError, match="`sdlog` in `start`"):
        check_start(s, "adc")
    s = adc_start_df(); s["median_lag"][0] = 0
    with pytest.raises(ValueError, match="`median_lag` in `start`"):
        check_start(s, "adc")
    s = adc_start_df(); s["decay_rate"][1] = -0.5
    with pytest.raises(ValueError, match="`decay_rate` in `start`"):
        check_start(s, "adc")
    s = adc_start_df(); s["start"][0] = NA
    with pytest.raises(ValueError, match="`start`.*finite"):
        check_start(s, "adc")
    e = emg_start_df(); e["sd"][0] = 0
    with pytest.raises(ValueError, match="`sd` in `start`"):
        check_start(e, "emg")
    s = adc_start_df(); s["sdlog"][1] = 0  # columns must be interleaved term by term
    with pytest.raises(ValueError, match="`sdlog` in `start` must be strictly positive"):
        check_start(s, "adc")
