# Tests for check_inputs.R: check_vector(), check_scalar(), check_steps(),
# check_flag(), check_basis_pars(), check_pars(), check_start().
# These are internal functions. testthat runs tests inside the package
# namespace, so they are called without a prefix (use adc::: if you ever run
# this file outside testthat).
#
# Expected messages are taken from the current check_inputs.R.
# Removed since the old tests: check_probability(), check_xbounds() and
# check_ratebounds() no longer exist (bounds are tested in test-adc_bounds.R).

# Build a valid stacked parameter vector for one term of `family`, overriding
# any named value. The order comes from adc_par_names(), so these tests do not
# hard-code the parameter order.
pars_row <- function(family, ...) {
  defaults <- if (family == "adc") {
    list(start = 5, median_lag = 10, sdlog = 0.3, decay_rate = 0.1)
  } else {
    list(xmedian = 30, sd = 5, decay_rate = 0.1)
  }
  over <- list(...)
  defaults[names(over)] <- over
  unlist(defaults[adc_par_names(family)], use.names = FALSE)
}

# check_vector -----------------------------------------------------------------

test_that("check_vector() passes on valid x with no y", {
  expect_invisible(check_vector(c(0.1, 0.2, 0.3)))
  expect_null(check_vector(c(0.1, 0.2, 0.5, 0.9)))
  expect_null(check_vector(1:5))
})

test_that("check_vector() passes on valid x and matching valid y", {
  expect_null(check_vector(c(0.1, 0.2, 0.3), c(0.5, 1.2, 3.7)))
  expect_null(check_vector(c(0.1, 0.2), c(-5, 100)))
})

test_that("check_vector() allows zero and negative x by default", {
  expect_null(check_vector(c(-2, 0, 2)))
  expect_null(check_vector(c(0, 1, 2)))
})

test_that("check_vector() rejects x <= 0 only when positive = TRUE", {
  expect_null(check_vector(c(0, 1, 2), positive = FALSE))
  expect_error(check_vector(c(0, 1, 2), positive = TRUE), "strictly positive")
  expect_error(check_vector(c(-1, 2, 3), positive = TRUE), "strictly positive")
  expect_null(check_vector(c(0.1, 1, 2), positive = TRUE))
})

test_that("check_vector() errors when x is non-numeric", {
  expect_error(check_vector(c("a", "b")), "numeric vector")
  expect_error(check_vector(TRUE), "numeric vector")
  expect_error(check_vector(list(1, 2)), "numeric vector")
  expect_error(check_vector(NULL), "numeric vector")
})

test_that("check_vector() errors when x is a matrix or array", {
  expect_error(check_vector(matrix(1:4, nrow = 2)), "numeric vector")
  expect_error(check_vector(array(1:6, dim = c(2, 3))), "numeric vector")
})

test_that("check_vector() errors when x has length < 2", {
  expect_error(check_vector(numeric(0)), "length >= 2")
  expect_error(check_vector(c(1)), "length >= 2")
})

test_that("check_vector() errors when x contains non-finite values", {
  expect_error(check_vector(c(1, NA, 3)), "finite")
  expect_error(check_vector(c(1, NaN, 3)), "finite")
  expect_error(check_vector(c(1, Inf, 3)), "finite")
  expect_error(check_vector(c(-Inf, 1, 3)), "finite")
})

test_that("check_vector() errors when x is not strictly increasing", {
  expect_error(check_vector(c(1, 1, 2)), "strictly increasing")
  expect_error(check_vector(c(3, 2, 1)), "strictly increasing")
  expect_error(check_vector(c(1, 3, 2)), "strictly increasing")
})

test_that("check_vector() enforces max with a strict inequality", {
  expect_null(check_vector(c(1, 2, 3), max = 3))
  expect_null(check_vector(c(1, 2, 3), max = Inf))
  expect_error(check_vector(c(1, 2, 3), max = 2), "above 2")
  expect_error(check_vector(c(1, 2, 3), max = 2.5), "above 2.5")
})

test_that("check_vector() checks positivity, then max, then ordering", {
  # Non-positive and unsorted: positivity is reported first.
  expect_error(check_vector(c(0, 2, 1), positive = TRUE), "strictly positive")
  # Above max and unsorted: max is reported first.
  expect_error(check_vector(c(3, 2, 1), max = 2), "above 2")
})

test_that("check_vector() treats y as optional and skips it when NULL", {
  expect_null(check_vector(c(1, 2, 3), y = NULL))
})

test_that("check_vector() errors when y is non-numeric", {
  expect_error(check_vector(c(1, 2, 3), c("a", "b", "c")), "`y`.*numeric vector")
})

test_that("check_vector() errors when y is a matrix or array", {
  expect_error(
    check_vector(c(1, 2, 3, 4), matrix(1:4, nrow = 2)),
    "`y`.*numeric vector"
  )
})

test_that("check_vector() errors when y contains non-finite values", {
  expect_error(check_vector(c(1, 2, 3), c(1, NA, 3)), "`y`.*finite")
  expect_error(check_vector(c(1, 2, 3), c(1, Inf, 3)), "`y`.*finite")
  expect_error(check_vector(c(1, 2, 3), c(1, NaN, 3)), "`y`.*finite")
})

test_that("check_vector() errors when x and y differ in length", {
  expect_error(check_vector(c(1, 2, 3), c(1, 2)), "same length")
  expect_error(check_vector(c(1, 2), c(1, 2, 3)), "same length")
  # y has no separate minimum-length check; a short y is a length mismatch
  expect_error(check_vector(c(1, 2), c(1)), "same length")
})

test_that("check_vector() examines x before y", {
  expect_error(
    check_vector(c(1, 1, 2), c("not", "numeric", "y")),
    "strictly increasing"
  )
})

# check_scalar -----------------------------------------------------------------

test_that("check_scalar() passes on valid strictly positive finite scalars", {
  expect_null(check_scalar(1, "x"))
  expect_null(check_scalar(0.0001, "tau"))
  expect_null(check_scalar(1e6, "rate"))
  expect_null(check_scalar(3L, "k"))
  expect_invisible(check_scalar(1, "x"))
})

test_that("check_scalar() errors when value is non-numeric", {
  expect_error(check_scalar("a", "x"), "`x`")
  expect_error(check_scalar(TRUE, "x"), "`x`")
  expect_error(check_scalar(list(1), "x"), "`x`")
  expect_error(check_scalar(NULL, "x"), "`x`")
})

test_that("check_scalar() errors when value has length != 1", {
  expect_error(check_scalar(c(1, 2), "x"), "`x`")
  expect_error(check_scalar(numeric(0), "x"), "`x`")
})

test_that("check_scalar() errors when value is NA", {
  expect_error(check_scalar(NA, "x"), "`x`")
  expect_error(check_scalar(NA_real_, "x"), "`x`")
})

test_that("check_scalar() errors when value is non-finite", {
  expect_error(check_scalar(Inf, "x"), "`x`")
  expect_error(check_scalar(-Inf, "x"), "`x`")
  expect_error(check_scalar(NaN, "x"), "`x`")
})

test_that("check_scalar() errors when value is zero or negative", {
  expect_error(check_scalar(0, "x"), "strictly positive")
  expect_error(check_scalar(-1, "x"), "strictly positive")
})

test_that("check_scalar() error message includes the supplied name", {
  expect_error(check_scalar(-1, "xmedian"), "`xmedian`")
  expect_error(check_scalar(-1, "alpha"), "`alpha`")
})

test_that("check_scalar() errors when name is not a valid character scalar", {
  expect_error(check_scalar(1, 5), "non-missing character scalar")
  expect_error(check_scalar(1, c("a", "b")), "non-missing character scalar")
  expect_error(check_scalar(1, NA_character_), "non-missing character scalar")
  expect_error(check_scalar(1, character(0)), "non-missing character scalar")
})

test_that("check_scalar() validates name before value", {
  expect_error(
    check_scalar(-1, NA_character_),
    "non-missing character scalar"
  )
})

# check_steps ------------------------------------------------------------------

test_that("check_steps() passes on whole numbers below n", {
  expect_null(check_steps(3, "steps", n = 10))
  expect_null(check_steps(1, "steps", n = 2))
  expect_null(check_steps(9, "steps", n = 10))
  expect_null(check_steps(4L, "steps", n = 10))
  expect_invisible(check_steps(3, "steps", n = 10))
})

test_that("check_steps() errors on values that fail check_scalar()", {
  expect_error(check_steps(0, "steps", n = 10), "`steps`.*strictly positive")
  expect_error(check_steps(-2, "steps", n = 10), "`steps`.*strictly positive")
  expect_error(check_steps(NA, "steps", n = 10), "`steps`")
  expect_error(check_steps(Inf, "steps", n = 10), "`steps`")
  expect_error(check_steps(c(1, 2), "steps", n = 10), "`steps`")
  expect_error(check_steps("3", "steps", n = 10), "`steps`")
})

test_that("check_steps() errors on non-whole values", {
  expect_error(check_steps(2.5, "steps", n = 10), "whole number")
  expect_error(check_steps(0.5, "steps", n = 10), "whole number")
})

test_that("check_steps() errors when value is not less than n", {
  expect_error(check_steps(10, "steps", n = 10), "less than length")
  expect_error(check_steps(11, "steps", n = 10), "less than length")
  expect_error(check_steps(2, "steps", n = 2), "less than length")
})

test_that("check_steps() error message includes the supplied name", {
  expect_error(check_steps(10, "steps_to_vanish", n = 10),
               "`steps_to_vanish`")
})

# check_flag -------------------------------------------------------------------

test_that("check_flag() passes on TRUE and FALSE", {
  expect_null(check_flag(TRUE, "intercept"))
  expect_null(check_flag(FALSE, "intercept"))
  expect_invisible(check_flag(TRUE, "intercept"))
})

test_that("check_flag() errors on anything other than a single TRUE or FALSE", {
  expect_error(check_flag("yes", "intercept"), "must be TRUE or FALSE")
  expect_error(check_flag(1, "intercept"), "must be TRUE or FALSE")
  expect_error(check_flag(NA, "intercept"), "must be TRUE or FALSE")
  expect_error(check_flag(c(TRUE, FALSE), "intercept"),
               "must be TRUE or FALSE")
  expect_error(check_flag(logical(0), "intercept"), "must be TRUE or FALSE")
  expect_error(check_flag(NULL, "intercept"), "must be TRUE or FALSE")
})

test_that("check_flag() error message includes the supplied name", {
  expect_error(check_flag("a", "nonnegative"), "`nonnegative`")
})

# check_basis_pars -------------------------------------------------------------

test_that("check_basis_pars() passes and invisibly returns TRUE", {
  expect_invisible(check_basis_pars(a = 1, b = 2))
  expect_true(check_basis_pars(a = 1, b = 2))
  expect_true(check_basis_pars())
})

test_that("check_basis_pars() allows any finite value when unconstrained", {
  expect_true(check_basis_pars(xmedian = -5, start = 0))
})

test_that("check_basis_pars() enforces positive", {
  expect_true(check_basis_pars(sd = 1e-6, positive = "sd"))
  expect_error(check_basis_pars(sd = 0, positive = "sd"),
               "`sd` must be positive")
  expect_error(check_basis_pars(sd = -1, positive = "sd"),
               "`sd` must be positive")
  # A parameter not named in `positive` may be zero or negative.
  expect_true(check_basis_pars(sd = 0, xmedian = -1, positive = "other"))
})

test_that("check_basis_pars() enforces nonnegative", {
  expect_true(check_basis_pars(decay_rate = 0, nonnegative = "decay_rate"))
  expect_true(check_basis_pars(decay_rate = 2, nonnegative = "decay_rate"))
  expect_error(check_basis_pars(decay_rate = -0.1, nonnegative = "decay_rate"),
               "`decay_rate` must be non-negative")
})

test_that("check_basis_pars() errors on non-scalar, non-finite and non-numeric", {
  msg <- "`p` must be a single finite number"
  expect_error(check_basis_pars(p = c(1, 2)), msg)
  expect_error(check_basis_pars(p = numeric(0)), msg)
  expect_error(check_basis_pars(p = NA_real_), msg)
  expect_error(check_basis_pars(p = NaN), msg)
  expect_error(check_basis_pars(p = Inf), msg)
  expect_error(check_basis_pars(p = -Inf), msg)
  expect_error(check_basis_pars(p = "1"), msg)
  expect_error(check_basis_pars(p = TRUE), msg)
  expect_error(check_basis_pars(p = NULL), msg)
})

test_that("check_basis_pars() names the offending parameter", {
  expect_error(
    check_basis_pars(a = 1, b = NA_real_, c = 3),
    "`b` must be a single finite number"
  )
  expect_error(
    check_basis_pars(a = 1, b = -1, positive = c("a", "b")),
    "`b` must be positive"
  )
})

# check_pars -------------------------------------------------------------------

test_that("check_pars() passes on valid parameters for both families", {
  expect_invisible(check_pars(pars_row("adc"), "adc"))
  expect_null(check_pars(pars_row("adc"), "adc"))
  expect_null(check_pars(pars_row("emg"), "emg"))
  # default family is "adc"
  expect_null(check_pars(pars_row("adc")))
})

test_that("check_pars() accepts several stacked terms", {
  two_adc <- c(pars_row("adc"), pars_row("adc", start = 55, median_lag = 12))
  two_emg <- c(pars_row("emg"), pars_row("emg", xmedian = 70))
  expect_null(check_pars(two_adc, "adc"))
  expect_null(check_pars(two_emg, "emg"))
})

test_that("check_pars() allows zero decay_rate and any start or xmedian", {
  expect_null(check_pars(pars_row("adc", decay_rate = 0), "adc"))
  expect_null(check_pars(pars_row("emg", decay_rate = 0), "emg"))
  expect_null(check_pars(pars_row("adc", start = -10), "adc"))
  expect_null(check_pars(pars_row("emg", xmedian = -10), "emg"))
})

test_that("check_pars() errors on an invalid family", {
  expect_error(check_pars(pars_row("adc"), "rbf"), "should be one of")
})

test_that("check_pars() errors on non-numeric, matrix or array input", {
  expect_error(check_pars("a", "adc"), "`pars`.*numeric vector")
  expect_error(check_pars(NULL, "adc"), "`pars`.*numeric vector")
  expect_error(check_pars(list(1, 2, 3, 4), "adc"), "numeric vector")
  expect_error(check_pars(matrix(pars_row("adc"), nrow = 1), "adc"),
               "numeric vector")
})

test_that("check_pars() errors when length is not a positive multiple of the term size", {
  # adc has 4 parameters per term, emg has 3
  expect_error(check_pars(numeric(0), "adc"), "positive multiple of 4")
  expect_error(check_pars(c(1, 2, 3), "adc"), "positive multiple of 4")
  expect_error(check_pars(c(pars_row("adc"), 1), "adc"),
               "positive multiple of 4")
  expect_error(check_pars(numeric(0), "emg"), "positive multiple of 3")
  expect_error(check_pars(c(1, 2, 3, 4), "emg"), "positive multiple of 3")
  # An emg-length vector is not valid for adc, and vice versa.
  expect_error(check_pars(pars_row("emg"), "adc"), "positive multiple of 4")
  expect_error(check_pars(pars_row("adc")[1:3], "adc"),
               "positive multiple of 4")
})

test_that("check_pars() length error lists the per-term parameter names", {
  expect_error(check_pars(c(1, 2), "adc"),
               "start, median_lag, sdlog, decay_rate", fixed = TRUE)
  expect_error(check_pars(c(1, 2), "emg"),
               "xmedian, sd, decay_rate", fixed = TRUE)
})

test_that("check_pars() errors on non-finite values", {
  expect_error(check_pars(pars_row("adc", start = NA_real_), "adc"),
               "`pars`.*finite")
  expect_error(check_pars(pars_row("adc", median_lag = Inf), "adc"), "finite")
  expect_error(check_pars(pars_row("emg", sd = NaN), "emg"), "finite")
  expect_error(check_pars(pars_row("emg", xmedian = -Inf), "emg"), "finite")
})

test_that("check_pars() errors on non-positive median_lag, sdlog and sd", {
  expect_error(check_pars(pars_row("adc", median_lag = 0), "adc"),
               "`median_lag` in `pars` must be strictly positive")
  expect_error(check_pars(pars_row("adc", median_lag = -1), "adc"),
               "`median_lag` in `pars` must be strictly positive")
  expect_error(check_pars(pars_row("adc", sdlog = 0), "adc"),
               "`sdlog` in `pars` must be strictly positive")
  expect_error(check_pars(pars_row("adc", sdlog = -0.3), "adc"),
               "`sdlog` in `pars` must be strictly positive")
  expect_error(check_pars(pars_row("emg", sd = 0), "emg"),
               "`sd` in `pars` must be strictly positive")
  expect_error(check_pars(pars_row("emg", sd = -5), "emg"),
               "`sd` in `pars` must be strictly positive")
})

test_that("check_pars() errors on negative decay_rate for both families", {
  expect_error(check_pars(pars_row("adc", decay_rate = -0.1), "adc"),
               "`decay_rate` in `pars` must be non-negative")
  expect_error(check_pars(pars_row("emg", decay_rate = -0.1), "emg"),
               "`decay_rate` in `pars` must be non-negative")
})

test_that("check_pars() flags a bad value in any term", {
  good <- pars_row("adc")
  bad <- pars_row("adc", sdlog = -1)
  expect_error(check_pars(c(good, bad), "adc"), "`sdlog`")
  expect_error(check_pars(c(bad, good), "adc"), "`sdlog`")
  expect_error(
    check_pars(c(pars_row("emg"), pars_row("emg", decay_rate = -1)), "emg"),
    "`decay_rate`"
  )
})

test_that("check_pars() uses the name argument in error messages", {
  expect_error(check_pars(c(1, 2), "adc", name = "start"), "`start`")
  expect_error(check_pars("a", "adc", name = "start"), "`start`")
  expect_error(
    check_pars(pars_row("adc", sdlog = -1), "adc", name = "start"),
    "`sdlog` in `start`"
  )
  expect_error(
    check_pars(pars_row("emg", decay_rate = -1), "emg", name = "init"),
    "`decay_rate` in `init`"
  )
  expect_error(check_pars(c(pars_row("adc"), NA), "adc", name = "init"),
               "`init`")
})

# check_start ------------------------------------------------------------------

adc_start_df <- function() {
  data.frame(
    start = c(5, 55),
    median_lag = c(10, 12),
    sdlog = c(0.35, 0.3),
    decay_rate = c(0.1, 0.12)
  )
}

emg_start_df <- function() {
  data.frame(
    xmedian = c(30, 70),
    sd = c(4, 5),
    decay_rate = c(0.1, 0.12)
  )
}

test_that("check_start() passes on valid data frames and lists", {
  expect_invisible(check_start(adc_start_df(), "adc"))
  expect_null(check_start(adc_start_df(), "adc"))
  expect_null(check_start(emg_start_df(), "emg"))
  expect_null(check_start(as.list(adc_start_df()), "adc"))
  # default family is "adc"
  expect_null(check_start(adc_start_df()))
})

test_that("check_start() ignores extra columns such as those from adc_start()", {
  s <- adc_start_df()
  s$x_begin <- c(0, 50)
  s$x_peak <- c(15, 67)
  s$x_end <- c(40, 100)
  expect_null(check_start(s, "adc"))
})

test_that("check_start() accepts a single term", {
  expect_null(check_start(adc_start_df()[1, ], "adc"))
  expect_null(check_start(emg_start_df()[2, ], "emg"))
})

test_that("check_start() errors on an invalid family", {
  expect_error(check_start(adc_start_df(), "rbf"), "should be one of")
})

test_that("check_start() errors when start is not a list or data frame", {
  expect_error(check_start(c(5, 10, 0.3, 0.1), "adc"), "data frame or list")
  expect_error(check_start(NULL, "adc"), "data frame or list")
  expect_error(check_start("start", "adc"), "data frame or list")
})

test_that("check_start() errors on missing columns and names them", {
  s <- adc_start_df()
  s$sdlog <- NULL
  expect_error(check_start(s, "adc"), "`sdlog`")
  s2 <- adc_start_df()
  s2$decay_rate <- NULL
  expect_error(check_start(s2, "adc"), "data frame or list")
  expect_error(check_start(list(), "emg"), "`xmedian`, `sd`, `decay_rate`")
})

test_that("check_start() rejects the old accumulation_rate column", {
  s <- adc_start_df()
  names(s)[names(s) == "sdlog"] <- "accumulation_rate"
  expect_error(check_start(s, "adc"), "`sdlog`")
})

test_that("check_start() rejects columns of the wrong family", {
  expect_error(check_start(emg_start_df(), "adc"), "data frame or list")
  expect_error(check_start(adc_start_df(), "emg"), "data frame or list")
})

test_that("check_start() errors on non-numeric columns", {
  s <- adc_start_df()
  s$median_lag <- c("10", "12")
  expect_error(check_start(s, "adc"), "numeric vectors of one common")
  s2 <- adc_start_df()
  s2$start <- c(TRUE, FALSE)
  expect_error(check_start(s2, "adc"), "numeric vectors of one common")
})

test_that("check_start() errors on unequal or zero column lengths", {
  expect_error(
    check_start(list(start = c(5, 55), median_lag = 10, sdlog = 0.3,
                     decay_rate = 0.1), "adc"),
    "common, non-zero length"
  )
  expect_error(
    check_start(list(start = numeric(0), median_lag = numeric(0),
                     sdlog = numeric(0), decay_rate = numeric(0)), "adc"),
    "common, non-zero length"
  )
})

test_that("check_start() errors when values fail check_pars()", {
  s <- adc_start_df()
  s$sdlog[2] <- -1
  expect_error(check_start(s, "adc"), "`sdlog` in `start`")

  s2 <- adc_start_df()
  s2$median_lag[1] <- 0
  expect_error(check_start(s2, "adc"), "`median_lag` in `start`")

  s3 <- adc_start_df()
  s3$decay_rate[2] <- -0.5
  expect_error(check_start(s3, "adc"), "`decay_rate` in `start`")

  s4 <- adc_start_df()
  s4$start[1] <- NA_real_
  expect_error(check_start(s4, "adc"), "`start`.*finite")

  e <- emg_start_df()
  e$sd[1] <- 0
  expect_error(check_start(e, "emg"), "`sd` in `start`")
})

test_that("check_start() stacks columns term by term before validating", {
  # A bad sdlog in term 2 must be attributed to sdlog, which only happens if
  # the columns are interleaved in adc_par_names() order.
  s <- adc_start_df()
  s$sdlog[2] <- 0
  expect_error(check_start(s, "adc"), "`sdlog` in `start` must be strictly positive")
})