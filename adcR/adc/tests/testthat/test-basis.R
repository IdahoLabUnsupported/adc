# Tests for basis.R: adc_basis() and emg_basis().
# Expected values are derived from the code (not from a run).

# ---- adc_basis() ------------------------------------------------------------

test_that("adc_basis() is exactly zero for x <= start and positive after", {
  x <- seq(0, 50, by = 0.5)
  start <- 5
  b <- adc_basis(x, median_lag = 10, sdlog = 0.35,
                 decay_rate = 0.1, start = start)

  expect_length(b, length(x))
  expect_true(all(b[x <= start] == 0))
  expect_true(all(b[x > start] > 0))
})

test_that("adc_basis() matches the plnorm * exp formula for x > start", {
  x <- seq(0, 100, length.out = 150)
  start <- 5
  median_lag <- 10
  sdlog <- 0.35
  decay_rate <- 0.1

  b <- adc_basis(x, median_lag = median_lag, sdlog = sdlog,
                 decay_rate = decay_rate, start = start)

  after <- x > start
  expected <- stats::plnorm(x[after] - start,
                            meanlog = log(median_lag),
                            sdlog = sdlog) *
    exp(-decay_rate * (x[after] - start))
  expect_equal(b[after], expected)
})

test_that("adc_basis() defaults to start = 0", {
  x <- seq(0, 20, by = 1)
  expect_equal(
    adc_basis(x, median_lag = 4, sdlog = 0.4, decay_rate = 0.1),
    adc_basis(x, median_lag = 4, sdlog = 0.4, decay_rate = 0.1, start = 0)
  )
})

test_that("adc_basis() accumulation median sits at start + median_lag", {
  start <- 7
  median_lag <- 12
  # With no decay the basis is the lognormal CDF, which is 0.5 at the median.
  b <- adc_basis(start + median_lag, median_lag = median_lag, sdlog = 0.3,
                 decay_rate = 0, start = start)
  expect_equal(b, 0.5)
})

test_that("adc_basis() allows zero decay_rate and then rises monotonically to 1", {
  x <- seq(0, 200, length.out = 300)
  b <- adc_basis(x, median_lag = 10, sdlog = 0.3, decay_rate = 0, start = 5)

  expect_true(all(is.finite(b)))
  expect_true(all(diff(b) >= 0))
  expect_equal(b[length(b)], 1, tolerance = 1e-8)
})

test_that("adc_basis() with decay_rate > 0 peaks and then decays", {
  x <- seq(0, 100, by = 0.1)
  b <- adc_basis(x, median_lag = 10, sdlog = 0.35,
                 decay_rate = 0.1, start = 5)
  ipk <- which.max(b)

  expect_gt(x[ipk], 5)
  expect_lt(ipk, length(x))
  expect_lt(b[length(b)], b[ipk])
})

test_that("adc_basis() is vectorized over x and handles empty input", {
  expect_length(adc_basis(numeric(0), median_lag = 5, sdlog = 0.3,
                          decay_rate = 0.1), 0)
  expect_length(adc_basis(3, median_lag = 5, sdlog = 0.3,
                          decay_rate = 0.1), 1)
})

test_that("adc_basis() validates x", {
  expect_error(adc_basis("a", median_lag = 5, sdlog = 0.3, decay_rate = 0.1),
               "numeric")
  expect_error(adc_basis(list(1, 2), median_lag = 5, sdlog = 0.3,
                         decay_rate = 0.1),
               "numeric")
  expect_error(adc_basis(TRUE, median_lag = 5, sdlog = 0.3,
                         decay_rate = 0.1),
               "numeric")
})

test_that("adc_basis() rejects non-positive median_lag and sdlog", {
  x <- 1:10
  expect_error(adc_basis(x, median_lag = 0, sdlog = 0.3, decay_rate = 0.1),
               "`median_lag` must be positive")
  expect_error(adc_basis(x, median_lag = -1, sdlog = 0.3, decay_rate = 0.1),
               "`median_lag` must be positive")
  expect_error(adc_basis(x, median_lag = 5, sdlog = 0, decay_rate = 0.1),
               "`sdlog` must be positive")
  expect_error(adc_basis(x, median_lag = 5, sdlog = -0.3, decay_rate = 0.1),
               "`sdlog` must be positive")
})

test_that("adc_basis() rejects negative decay_rate", {
  expect_error(adc_basis(1:10, median_lag = 5, sdlog = 0.3,
                         decay_rate = -0.1),
               "`decay_rate` must be non-negative")
})

test_that("adc_basis() rejects non-scalar and non-finite parameters", {
  x <- 1:10
  # non-scalar
  expect_error(adc_basis(x, median_lag = c(5, 6), sdlog = 0.3,
                         decay_rate = 0.1),
               "`median_lag` must be a single finite number")
  expect_error(adc_basis(x, median_lag = 5, sdlog = c(0.3, 0.4),
                         decay_rate = 0.1),
               "`sdlog` must be a single finite number")
  expect_error(adc_basis(x, median_lag = 5, sdlog = 0.3,
                         decay_rate = c(0.1, 0.2)),
               "`decay_rate` must be a single finite number")
  expect_error(adc_basis(x, median_lag = 5, sdlog = 0.3, decay_rate = 0.1,
                         start = c(0, 1)),
               "`start` must be a single finite number")
  # non-finite
  expect_error(adc_basis(x, median_lag = NA_real_, sdlog = 0.3,
                         decay_rate = 0.1),
               "`median_lag` must be a single finite number")
  expect_error(adc_basis(x, median_lag = Inf, sdlog = 0.3,
                         decay_rate = 0.1),
               "`median_lag` must be a single finite number")
  expect_error(adc_basis(x, median_lag = 5, sdlog = NaN, decay_rate = 0.1),
               "`sdlog` must be a single finite number")
  expect_error(adc_basis(x, median_lag = 5, sdlog = 0.3,
                         decay_rate = Inf),
               "`decay_rate` must be a single finite number")
  expect_error(adc_basis(x, median_lag = 5, sdlog = 0.3, decay_rate = 0.1,
                         start = NA_real_),
               "`start` must be a single finite number")
  # non-numeric
  expect_error(adc_basis(x, median_lag = "5", sdlog = 0.3, decay_rate = 0.1),
               "`median_lag` must be a single finite number")
})

test_that("adc_basis() allows a negative start", {
  b <- adc_basis(c(-10, -5, 0, 5), median_lag = 5, sdlog = 0.3,
                 decay_rate = 0.1, start = -8)
  expect_equal(b[1], 0)
  expect_true(all(b[-1] > 0))
})

test_that("adc_basis() rejects the removed accumulation_rate argument", {
  expect_error(
    adc_basis(1:10, median_lag = 5, sdlog = 0.3, decay_rate = 0.1,
              accumulation_rate = 2),
    "unused argument"
  )
  # Without sdlog the old-style call is incomplete.
  expect_error(
    adc_basis(1:10, median_lag = 5, decay_rate = 0.1)
  )
})

# ---- emg_basis() ------------------------------------------------------------

test_that("emg_basis() matches pnorm * exp formula", {
  x <- seq(-20, 120, length.out = 200)
  xmedian <- 30
  sd <- 5
  decay_rate <- 0.05

  b <- emg_basis(x, xmedian = xmedian, sd = sd, decay_rate = decay_rate)
  expected <- stats::pnorm(x, xmedian, sd) * exp(-decay_rate * (x - xmedian))

  expect_length(b, length(x))
  expect_equal(b, expected)
})

test_that("emg_basis() equals 0.5 at xmedian when decay_rate = 0", {
  expect_equal(emg_basis(30, xmedian = 30, sd = 5, decay_rate = 0), 0.5)
})

test_that("emg_basis() equals pnorm(0) at xmedian for any decay_rate", {
  # exp(-decay_rate * 0) = 1
  expect_equal(emg_basis(30, xmedian = 30, sd = 5, decay_rate = 0.2), 0.5)
})

test_that("emg_basis() is finite and non-negative for extreme x", {
  x <- c(-1e6, -1e3, 0, 1e3, 1e6)

  b <- emg_basis(x, xmedian = 30, sd = 5, decay_rate = 0.05)
  expect_true(all(is.finite(b)))
  expect_true(all(b >= 0))

  # Also with no decay and with a large decay rate
  b0 <- emg_basis(x, xmedian = 30, sd = 5, decay_rate = 0)
  expect_true(all(is.finite(b0)))
  expect_equal(b0[length(b0)], 1)
  expect_equal(b0[1], 0)

  b2 <- emg_basis(x, xmedian = 30, sd = 5, decay_rate = 10)
  expect_true(all(is.finite(b2)))
})

test_that("emg_basis() peaks and then decays when decay_rate > 0", {
  x <- seq(0, 100, by = 0.1)
  b <- emg_basis(x, xmedian = 30, sd = 5, decay_rate = 0.05)
  ipk <- which.max(b)

  expect_gt(x[ipk], 30 - 20)
  expect_lt(ipk, length(x))
  expect_lt(b[length(b)], b[ipk])
})

test_that("emg_basis() allows zero decay_rate and is then monotone", {
  x <- seq(0, 100, length.out = 200)
  b <- emg_basis(x, xmedian = 30, sd = 5, decay_rate = 0)
  expect_true(all(diff(b) >= 0))
})

test_that("emg_basis() handles empty input", {
  expect_length(emg_basis(numeric(0), xmedian = 30, sd = 5,
                          decay_rate = 0.05), 0)
})

test_that("emg_basis() validates x", {
  expect_error(emg_basis("a", xmedian = 30, sd = 5, decay_rate = 0.05),
               "numeric")
  expect_error(emg_basis(NULL, xmedian = 30, sd = 5, decay_rate = 0.05),
               "numeric")
})

test_that("emg_basis() rejects non-positive sd and negative decay_rate", {
  x <- 1:10
  expect_error(emg_basis(x, xmedian = 5, sd = 0, decay_rate = 0.1),
               "`sd` must be positive")
  expect_error(emg_basis(x, xmedian = 5, sd = -1, decay_rate = 0.1),
               "`sd` must be positive")
  expect_error(emg_basis(x, xmedian = 5, sd = 1, decay_rate = -0.1),
               "`decay_rate` must be non-negative")
})

test_that("emg_basis() rejects non-scalar and non-finite parameters", {
  x <- 1:10
  msg <- function(p) paste0("`", p, "` must be a single finite number")
  expect_error(emg_basis(x, xmedian = c(1, 2), sd = 1, decay_rate = 0.1),
               msg("xmedian"))
  expect_error(emg_basis(x, xmedian = 5, sd = c(1, 2), decay_rate = 0.1),
               msg("sd"))
  expect_error(emg_basis(x, xmedian = 5, sd = 1, decay_rate = c(0.1, 0.2)),
               msg("decay_rate"))
  expect_error(emg_basis(x, xmedian = NA_real_, sd = 1, decay_rate = 0.1),
               msg("xmedian"))
  expect_error(emg_basis(x, xmedian = Inf, sd = 1, decay_rate = 0.1),
               msg("xmedian"))
  expect_error(emg_basis(x, xmedian = 5, sd = NA_real_, decay_rate = 0.1),
               msg("sd"))
  expect_error(emg_basis(x, xmedian = 5, sd = 1, decay_rate = NaN),
               msg("decay_rate"))
  expect_error(emg_basis(x, xmedian = "5", sd = 1, decay_rate = 0.1),
               msg("xmedian"))
})

test_that("emg_basis() allows a negative xmedian", {
  b <- emg_basis(c(-10, 0, 10), xmedian = -5, sd = 2, decay_rate = 0.1)
  expect_true(all(is.finite(b)))
  expect_true(all(b >= 0))
})

test_that("emg_basis() rejects the removed accumulation_rate argument", {
  expect_error(
    emg_basis(1:10, xmedian = 5, sd = 1, decay_rate = 0.1,
              accumulation_rate = 2),
    "unused argument"
  )
  expect_error(emg_basis(1:10, xmedian = 5, decay_rate = 0.1))
})

# ---- helper data sanity -----------------------------------------------------

test_that("make_adc_data() and make_emg_data() build valid data", {
  d <- make_adc_data(n = 120)
  expect_named(d, c("x", "y"))
  expect_length(d$x, 120)
  expect_length(d$y, 120)
  expect_true(all(is.finite(d$y)))
  expect_true(all(d$y >= 0))
  expect_false(is.unsorted(d$x, strictly = TRUE))

  e <- make_emg_data(n = 120)
  expect_named(e, c("x", "y"))
  expect_length(e$y, 120)
  expect_true(all(is.finite(e$y)))
  expect_true(all(e$y >= 0))
})