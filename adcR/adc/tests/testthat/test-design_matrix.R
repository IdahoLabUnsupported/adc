# Tests for design_matrix.R: design_matrix().
# Parameter order per term (see adc_par_names()):
#   adc: (start, median_lag, sdlog, decay_rate)
#   emg: (xmedian, sd, decay_rate)
# Expected values are derived from the code (not from a run).

# Two-term parameter vectors shared by several tests.
adc_p1 <- c(5, 10, 0.35, 0.05)
adc_p2 <- c(50, 15, 0.25, 0.10)
adc_pars <- c(adc_p1, adc_p2)

emg_p1 <- c(30, 5, 0.05)
emg_p2 <- c(70, 6, 0.10)
emg_pars <- c(emg_p1, emg_p2)

trapz_area <- function(x, col) pracma::trapz(x, col)

# Structure --------------------------------------------------------------------

test_that("design_matrix() returns a matrix with one row per x and one column per term", {
  x <- seq(0, 100, length.out = 120)

  X <- design_matrix(x, adc_pars)
  expect_true(is.matrix(X))
  expect_true(is.numeric(X))
  expect_equal(dim(X), c(120L, 2L))

  X <- design_matrix(x, emg_pars, family = "emg")
  expect_true(is.matrix(X))
  expect_equal(dim(X), c(120L, 2L))
})

test_that("design_matrix() names the columns term1, term2, ...", {
  x <- seq(0, 100, length.out = 80)
  expect_equal(colnames(design_matrix(x, adc_pars)), c("term1", "term2"))
  expect_equal(
    colnames(design_matrix(x, c(adc_pars, 20, 8, 0.4, 0.02))),
    c("term1", "term2", "term3")
  )
  expect_equal(colnames(design_matrix(x, adc_p1)), "term1")
})

test_that("design_matrix() returns a one-column matrix for a single term", {
  x <- seq(0, 100, length.out = 50)
  X <- design_matrix(x, adc_p1)
  expect_true(is.matrix(X))
  expect_equal(dim(X), c(50L, 1L))

  X <- design_matrix(x, emg_p1, family = "emg")
  expect_equal(dim(X), c(50L, 1L))
})

test_that("design_matrix() uses 4 parameters per adc term and 3 per emg term", {
  x <- seq(0, 100, length.out = 60)
  expect_equal(ncol(design_matrix(x, rep(adc_p1, 3))), 3)
  expect_equal(ncol(design_matrix(x, rep(emg_p1, 3), family = "emg")), 3)
  # 12 values are three adc terms but four emg terms
  v <- rep(c(30, 5, 0.05), 4)
  expect_equal(ncol(design_matrix(x, v, family = "emg")), 4)
})

test_that("design_matrix() defaults to family = 'adc' and unit_area = TRUE", {
  x <- seq(0, 100, length.out = 80)
  expect_equal(design_matrix(x, adc_pars),
               design_matrix(x, adc_pars, family = "adc", unit_area = TRUE))
})

test_that("design_matrix() accepts integer x and non-positive x", {
  expect_equal(dim(design_matrix(1:50, c(5, 10, 0.35, 0.05))), c(50L, 1L))

  x <- seq(-10, 10, length.out = 80)
  X <- design_matrix(x, c(-5, 4, 0.3, 0.1))
  expect_true(all(is.finite(X)))
  expect_true(all(X[x <= -5, 1] == 0))
  expect_true(any(X[, 1] > 0))
})

# Values -----------------------------------------------------------------------

test_that("design_matrix(unit_area = FALSE) returns the raw adc_basis() values", {
  x <- seq(0, 100, length.out = 150)
  X <- design_matrix(x, adc_pars, unit_area = FALSE)

  expect_equal(
    X[, 1],
    adc_basis(x, median_lag = 10, sdlog = 0.35, decay_rate = 0.05, start = 5)
  )
  expect_equal(
    X[, 2],
    adc_basis(x, median_lag = 15, sdlog = 0.25, decay_rate = 0.10, start = 50)
  )
})

test_that("design_matrix(unit_area = FALSE) returns the raw emg_basis() values", {
  x <- seq(0, 100, length.out = 150)
  X <- design_matrix(x, emg_pars, family = "emg", unit_area = FALSE)

  expect_equal(X[, 1], emg_basis(x, xmedian = 30, sd = 5, decay_rate = 0.05))
  expect_equal(X[, 2], emg_basis(x, xmedian = 70, sd = 6, decay_rate = 0.10))
})

test_that("design_matrix() columns each have unit trapezoid area by default", {
  x <- seq(0, 100, length.out = 150)

  X <- design_matrix(x, adc_pars)
  areas <- apply(X, 2, function(col) trapz_area(x, col))
  expect_equal(unname(areas), c(1, 1), tolerance = 1e-10)

  X <- design_matrix(x, emg_pars, family = "emg")
  areas <- apply(X, 2, function(col) trapz_area(x, col))
  expect_equal(unname(areas), c(1, 1), tolerance = 1e-10)
})

test_that("design_matrix() unit-area columns are the raw columns divided by their area", {
  x <- seq(0, 100, length.out = 150)

  for (family in c("adc", "emg")) {
    pars <- if (family == "adc") adc_pars else emg_pars
    raw <- design_matrix(x, pars, family = family, unit_area = FALSE)
    X <- design_matrix(x, pars, family = family)
    for (j in seq_len(ncol(raw))) {
      expect_equal(X[, j], raw[, j] / trapz_area(x, raw[, j]),
                   info = paste(family, "column", j))
    }
  }
})

test_that("design_matrix() works on a non-uniform grid", {
  set.seed(1)
  x <- sort(c(0, 100, runif(120, 0, 100)))
  X <- design_matrix(x, adc_pars)
  areas <- apply(X, 2, function(col) trapz_area(x, col))
  expect_equal(unname(areas), c(1, 1), tolerance = 1e-10)
})

test_that("design_matrix() reproduces the helper data with weights scaled by area", {
  d <- make_adc_data()
  pars <- c(5, 10, 0.35, 0.1, 55, 12, 0.3, 0.12)

  raw <- design_matrix(d$x, pars, unit_area = FALSE)
  expect_equal(drop(raw %*% c(3, 2)), d$y)

  X <- design_matrix(d$x, pars)
  areas <- apply(raw, 2, function(col) trapz_area(d$x, col))
  expect_equal(drop(X %*% (c(3, 2) * areas)), d$y)

  e <- make_emg_data()
  epars <- c(30, 4, 0.10, 70, 5, 0.12)
  eraw <- design_matrix(e$x, epars, family = "emg", unit_area = FALSE)
  expect_equal(drop(eraw %*% c(3, 2)), e$y)
})

# Degenerate terms -------------------------------------------------------------

test_that("design_matrix() zeroes a term that starts beyond the grid and warns", {
  x <- seq(0, 100, length.out = 100)
  pars <- c(adc_p1, 500, 10, 0.3, 0.1)  # second term starts at 500

  expect_warning(X <- design_matrix(x, pars), "Term 2 has zero area")
  expect_false(anyNA(X))
  expect_true(all(X[, 2] == 0))
  expect_true(any(X[, 1] > 0))
  expect_equal(trapz_area(x, X[, 1]), 1, tolerance = 1e-10)
})

test_that("design_matrix() zeroes an adc term whose median is far beyond the grid", {
  x <- seq(0, 100, length.out = 100)
  # median at start + 1e6 with a tight spread: the curve underflows to zero.
  pars <- c(5, 1e6, 0.05, 0.1)

  expect_warning(X <- design_matrix(x, pars), "Term 1 has zero area")
  expect_true(all(X == 0))
})

test_that("design_matrix() zeroes an emg term whose median is far beyond the grid", {
  x <- seq(0, 100, length.out = 100)
  pars <- c(emg_p1, 1e6, 1, 0.1)

  expect_warning(X <- design_matrix(x, pars, family = "emg"),
                 "Term 2 has zero area")
  expect_false(anyNA(X))
  expect_true(all(X[, 2] == 0))
  expect_true(any(X[, 1] > 0))
})

test_that("design_matrix() does not warn about zero area when unit_area = FALSE", {
  x <- seq(0, 100, length.out = 100)
  pars <- c(500, 10, 0.3, 0.1)

  expect_no_warning(X <- design_matrix(x, pars, unit_area = FALSE))
  expect_true(all(X == 0))
})

# Argument validation ----------------------------------------------------------

test_that("design_matrix() errors on an invalid family", {
  x <- seq(0, 100, length.out = 20)
  expect_error(design_matrix(x, adc_p1, family = "rbf"), "should be one of")
  expect_error(design_matrix(x, adc_p1, family = c("adc", "emg", "x")),
               "should be one of|must be of length 1")
})

test_that("design_matrix() validates x", {
  msg <- "strictly increasing numeric vector"
  expect_error(design_matrix(c(0.1, 0.1, 0.2), adc_p1), msg)       # duplicate
  expect_error(design_matrix(c(3, 2, 1), adc_p1), msg)             # decreasing
  expect_error(design_matrix(c(1, 3, 2), adc_p1), msg)             # unsorted
  expect_error(design_matrix(1, adc_p1), msg)                      # too short
  expect_error(design_matrix(numeric(0), adc_p1), msg)
  expect_error(design_matrix(c(1, NA, 3), adc_p1), msg)
  expect_error(design_matrix(c(1, NaN, 3), adc_p1), msg)
  expect_error(design_matrix(c(1, Inf, 3), adc_p1), msg)
  expect_error(design_matrix(c("a", "b", "c"), adc_p1), msg)
  expect_error(design_matrix(NULL, adc_p1), msg)
})

test_that("design_matrix() validates unit_area", {
  x <- seq(0, 100, length.out = 20)
  msg <- "`unit_area` must be TRUE or FALSE"
  expect_error(design_matrix(x, adc_p1, unit_area = "yes"), msg)
  expect_error(design_matrix(x, adc_p1, unit_area = NA), msg)
  expect_error(design_matrix(x, adc_p1, unit_area = 1), msg)
  expect_error(design_matrix(x, adc_p1, unit_area = c(TRUE, FALSE)), msg)
  expect_error(design_matrix(x, adc_p1, unit_area = NULL), msg)
})

test_that("design_matrix() errors when pars length is not a positive multiple of the term size", {
  x <- seq(0, 100, length.out = 20)

  # adc: multiple of 4
  expect_error(design_matrix(x, c(5, 10, 0.3)), "multiple of 4")
  expect_error(design_matrix(x, c(adc_p1, 1)), "multiple of 4")
  expect_error(design_matrix(x, numeric(0)), "multiple of 4")

  # emg: multiple of 3
  expect_error(design_matrix(x, c(30, 5), family = "emg"), "multiple of 3")
  expect_error(design_matrix(x, c(emg_p1, 1), family = "emg"),
               "multiple of 3")
  expect_error(design_matrix(x, numeric(0), family = "emg"), "multiple of 3")
})

test_that("design_matrix() error for pars names the family", {
  x <- seq(0, 100, length.out = 20)
  expect_error(design_matrix(x, c(1, 2), family = "adc"), "family \"adc\"")
  expect_error(design_matrix(x, c(1, 2), family = "emg"), "family \"emg\"")
})

test_that("design_matrix() rejects the old 3-parameter adc term", {
  x <- seq(0, 100, length.out = 20)
  # (xmedian, accumulation_rate, decay_rate) is no longer a valid adc term
  expect_error(design_matrix(x, c(0.2, 20, 30)), "multiple of 4")
})

test_that("design_matrix() errors when pars is non-numeric or non-finite", {
  x <- seq(0, 100, length.out = 20)
  expect_error(design_matrix(x, c("a", "b", "c", "d")), "`pars`")
  expect_error(design_matrix(x, NULL), "`pars`")
  expect_error(design_matrix(x, c(5, 10, 0.3, NA)), "finite")
  expect_error(design_matrix(x, c(5, 10, 0.3, Inf)), "finite")
  expect_error(design_matrix(x, c(30, NaN, 0.1), family = "emg"), "finite")
})

test_that("design_matrix() propagates errors from invalid parameters in a term", {
  x <- seq(0, 100, length.out = 20)

  # adc: (start, median_lag, sdlog, decay_rate)
  expect_error(design_matrix(x, c(adc_p1, 5, 0, 0.3, 0.1)),
               "`median_lag` must be positive")
  expect_error(design_matrix(x, c(adc_p1, 5, -10, 0.3, 0.1)),
               "`median_lag` must be positive")
  expect_error(design_matrix(x, c(adc_p1, 5, 10, 0, 0.1)),
               "`sdlog` must be positive")
  expect_error(design_matrix(x, c(5, 10, -0.3, 0.1)),
               "`sdlog` must be positive")
  expect_error(design_matrix(x, c(adc_p1, 5, 10, 0.3, -0.1)),
               "`decay_rate` must be non-negative")

  # emg: (xmedian, sd, decay_rate)
  expect_error(design_matrix(x, c(emg_p1, 30, 0, 0.1), family = "emg"),
               "`sd` must be positive")
  expect_error(design_matrix(x, c(30, -5, 0.1), family = "emg"),
               "`sd` must be positive")
  expect_error(design_matrix(x, c(30, 5, -0.1), family = "emg"),
               "`decay_rate` must be non-negative")
})

test_that("design_matrix() allows zero decay_rate", {
  x <- seq(0, 100, length.out = 60)
  X <- design_matrix(x, c(5, 10, 0.3, 0), unit_area = FALSE)
  expect_equal(unname(X[length(x), 1]), 1, tolerance = 1e-6)

  Xe <- design_matrix(x, c(30, 5, 0), family = "emg")
  expect_true(all(is.finite(Xe)))
})

test_that("design_matrix() rejects the removed accumulation_rate argument", {
  x <- seq(0, 100, length.out = 20)
  expect_error(design_matrix(x, adc_p1, accumulation_rate = 2),
               "unused argument")
})