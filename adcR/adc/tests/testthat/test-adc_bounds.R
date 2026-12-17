# Tests for adc_bounds.R: adc_par_names() and adc_bounds().
# Expected values are derived from the code (not from a run).
#
# This replaces test-ratebounds.R. adc_ratebounds(), rate_from_unit(),
# unit_from_rate() and adc_scale() no longer exist: the rate bounds derived
# from xbounds and a tail probability were replaced by the direct bounds
# built here, and the unit-interval scaling is gone.
#
# Expectations are written from the argument values (or from formals()), not
# from literal defaults, so changing a default does not break the tests.

x_reg <- seq(0, 100, by = 1)          # regular grid: dx = 1, span = 100
x_irr <- c(0, 1, 2, 3, 5, 8, 20)      # irregular: median step 1.5, span 20

# adc_par_names() --------------------------------------------------------------

test_that("adc_par_names() returns the exact per-term names for each family", {
  expect_equal(adc_par_names("adc"),
               c("start", "median_lag", "sdlog", "decay_rate"))
  expect_equal(adc_par_names("emg"), c("xmedian", "sd", "decay_rate"))
})

test_that("adc_par_names() defaults to the adc family", {
  expect_equal(adc_par_names(), adc_par_names("adc"))
})

test_that("adc_par_names() has no accumulation_rate", {
  expect_false("accumulation_rate" %in% adc_par_names("adc"))
  expect_false("accumulation_rate" %in% adc_par_names("emg"))
})

test_that("adc_par_names() errors on an invalid family", {
  expect_error(adc_par_names("rbf"), "should be one of")
  expect_error(adc_par_names("lognormal"), "should be one of")
  expect_error(adc_par_names(1), "character")
})

# adc_bounds(): structure -------------------------------------------------------

test_that("adc_bounds() returns lower, upper, names and family", {
  b <- adc_bounds(x_reg, n_terms = 2)
  expect_type(b, "list")
  expect_named(b, c("lower", "upper", "names", "family"))
  expect_type(b$lower, "double")
  expect_type(b$upper, "double")
  expect_type(b$names, "character")
  expect_equal(b$family, "adc")
})

test_that("adc_bounds() lengths equal n_terms times the term size", {
  for (k in 1:3) {
    b <- adc_bounds(x_reg, n_terms = k, family = "adc")
    expect_length(b$lower, 4 * k)
    expect_length(b$upper, 4 * k)
    expect_length(b$names, 4 * k)

    b <- adc_bounds(x_reg, n_terms = k, family = "emg")
    expect_length(b$lower, 3 * k)
    expect_length(b$upper, 3 * k)
    expect_length(b$names, 3 * k)
  }
})

test_that("adc_bounds() defaults to one adc term", {
  b <- adc_bounds(x_reg)
  expect_equal(b$family, "adc")
  expect_length(b$lower, 4)
  expect_equal(b, adc_bounds(x_reg, n_terms = 1L, family = "adc"))
})

test_that("adc_bounds() names are stacked term by term", {
  expect_equal(
    adc_bounds(x_reg, n_terms = 2, family = "adc")$names,
    c("start1", "median_lag1", "sdlog1", "decay_rate1",
      "start2", "median_lag2", "sdlog2", "decay_rate2")
  )
  expect_equal(
    adc_bounds(x_reg, n_terms = 2, family = "emg")$names,
    c("xmedian1", "sd1", "decay_rate1", "xmedian2", "sd2", "decay_rate2")
  )
})

test_that("adc_bounds() lower is below upper for every parameter", {
  configs <- list(
    list(x = x_reg, family = "adc"),
    list(x = x_reg, family = "emg"),
    list(x = x_irr, family = "adc"),
    list(x = x_irr, family = "emg"),
    list(x = x_reg, family = "adc", margin = 0),
    list(x = x_reg, family = "adc", minpeakdistance = 5),
    list(x = x_reg, family = "emg", minpeakdistance = 5),
    list(x = seq(-50, 50, length.out = 80), family = "adc")
  )
  for (cfg in configs) {
    b <- do.call(adc_bounds, c(cfg, n_terms = 2))
    expect_true(all(is.finite(b$lower)))
    expect_true(all(is.finite(b$upper)))
    expect_true(all(b$lower < b$upper),
                info = paste(cfg$family, "length", length(cfg$x)))
  }
})

test_that("adc_bounds() repeats the same bounds for every term", {
  b <- adc_bounds(x_reg, n_terms = 3, family = "adc")
  expect_equal(b$lower[1:4], b$lower[5:8])
  expect_equal(b$lower[1:4], b$lower[9:12])
  expect_equal(b$upper[1:4], b$upper[5:8])

  b <- adc_bounds(x_reg, n_terms = 2, family = "emg")
  expect_equal(b$lower[1:3], b$lower[4:6])
  expect_equal(b$upper[1:3], b$upper[4:6])
})

test_that("adc_bounds() ignores input order and duplicate x values", {
  ref <- adc_bounds(x_irr, n_terms = 2)
  expect_equal(adc_bounds(rev(x_irr), n_terms = 2), ref)
  expect_equal(adc_bounds(c(x_irr, x_irr), n_terms = 2), ref)
})

# adc_bounds(): values ---------------------------------------------------------

test_that("adc_bounds() adc bounds follow the documented formulas", {
  mpd <- 2
  margin <- 0.25
  efold <- 2
  vanish <- 4
  sd_lo <- 0.02
  sd_hi <- 2
  xs <- x_irr
  dx <- stats::median(diff(xs))
  span <- diff(range(xs))

  b <- adc_bounds(xs, family = "adc", minpeakdistance = mpd,
                  min_sdlog = sd_lo, max_sdlog = sd_hi, max_efold = efold,
                  steps_to_vanish = vanish, margin = margin)

  expect_equal(
    b$lower,
    c(min(xs) - margin * span, mpd * dx, sd_lo, 1 / (efold * span))
  )
  expect_equal(
    b$upper,
    c(max(xs) - mpd * dx, (1 + margin) * span, sd_hi, vanish / dx)
  )
})

test_that("adc_bounds() emg bounds follow the documented formulas", {
  mpd <- 2
  efold <- 2
  vanish <- 4
  xs <- x_irr
  dx <- stats::median(diff(xs))
  span <- diff(range(xs))
  n <- length(xs)

  b <- adc_bounds(xs, family = "emg", minpeakdistance = mpd,
                  max_efold = efold, steps_to_vanish = vanish)

  expect_equal(b$lower, c(min(xs), dx, 1 / (efold * span)))
  expect_equal(b$upper, c(xs[n - mpd], span / 2, vanish / dx))
})

test_that("adc_bounds() gives the documented bounds for a regular grid", {
  # dx = 1, span = 100, n = 101, x_end = x[100] = 99 (minpeakdistance = 1)
  b <- adc_bounds(x_reg, n_terms = 1, family = "adc",
                  min_sdlog = 0.01, max_sdlog = 3, max_efold = 1,
                  steps_to_vanish = 5, margin = 0.5)
  expect_equal(b$lower, c(-50, 1, 0.01, 0.01))
  expect_equal(b$upper, c(99, 150, 3, 5))

  b <- adc_bounds(x_reg, n_terms = 1, family = "emg", max_efold = 1,
                  steps_to_vanish = 5)
  expect_equal(b$lower, c(0, 1, 0.01))
  expect_equal(b$upper, c(99, 50, 5))
})

test_that("adc_bounds() sdlog bounds equal min_sdlog and max_sdlog exactly", {
  b <- adc_bounds(x_reg, family = "adc", min_sdlog = 0.02, max_sdlog = 2)
  expect_identical(b$lower[3], 0.02)
  expect_identical(b$upper[3], 2)

  b2 <- adc_bounds(x_reg, n_terms = 2, family = "adc",
                   min_sdlog = 0.1, max_sdlog = 1.5)
  expect_equal(b2$lower[c(3, 7)], c(0.1, 0.1))
  expect_equal(b2$upper[c(3, 7)], c(1.5, 1.5))
})

test_that("adc_bounds() uses its own defaults for the sdlog bounds", {
  b <- adc_bounds(x_reg, family = "adc")
  expect_equal(b$lower[3], eval(formals(adc_bounds)$min_sdlog))
  expect_equal(b$upper[3], eval(formals(adc_bounds)$max_sdlog))
})

test_that("adc_bounds() sdlog bounds do not depend on x", {
  b1 <- adc_bounds(x_reg, family = "adc")
  b2 <- adc_bounds(x_reg * 10 + 100, family = "adc")
  expect_equal(b1$lower[3], b2$lower[3])
  expect_equal(b1$upper[3], b2$upper[3])
})

test_that("adc_bounds() emg sd bounds equal dx and span / 2", {
  for (xs in list(x_reg, x_irr, seq(-20, 5, length.out = 60))) {
    b <- adc_bounds(xs, family = "emg")
    expect_equal(b$lower[2], stats::median(diff(sort(unique(xs)))))
    expect_equal(b$upper[2], diff(range(xs)) / 2)
  }
})

test_that("adc_bounds() decay_rate bounds follow max_efold and steps_to_vanish", {
  xs <- x_irr
  dx <- stats::median(diff(xs))
  span <- diff(range(xs))

  for (family in c("adc", "emg")) {
    b <- adc_bounds(xs, family = family, max_efold = 3, steps_to_vanish = 7)
    i <- length(adc_par_names(family))  # decay_rate is the last parameter
    expect_equal(b$lower[i], 1 / (3 * span), info = family)
    expect_equal(b$upper[i], 7 / dx, info = family)
  }
})

test_that("adc_bounds() minpeakdistance moves the upper start / xmedian bound", {
  xs <- 0:20
  b1 <- adc_bounds(xs, family = "adc", minpeakdistance = 1)
  b4 <- adc_bounds(xs, family = "adc", minpeakdistance = 4)
  expect_equal(b1$upper[1], 20 - 1)
  expect_equal(b4$upper[1], 20 - 4)
  expect_equal(b1$lower[2], 1)
  expect_equal(b4$lower[2], 4)

  e1 <- adc_bounds(xs, family = "emg", minpeakdistance = 1)
  e4 <- adc_bounds(xs, family = "emg", minpeakdistance = 4)
  expect_equal(e1$upper[1], 19)
  expect_equal(e4$upper[1], 16)
})

test_that("adc_bounds() margin = 0 puts start at the data range", {
  b <- adc_bounds(x_reg, family = "adc", margin = 0)
  expect_equal(b$lower[1], min(x_reg))
  expect_equal(b$upper[2], diff(range(x_reg)))
})

test_that("adc_bounds() shifting x shifts only the location bounds", {
  shift <- 1000
  for (family in c("adc", "emg")) {
    b0 <- adc_bounds(x_reg, family = family)
    b1 <- adc_bounds(x_reg + shift, family = family)
    expect_equal(b1$lower[1], b0$lower[1] + shift, info = family)
    expect_equal(b1$upper[1], b0$upper[1] + shift, info = family)
    expect_equal(b1$lower[-1], b0$lower[-1], info = family)
    expect_equal(b1$upper[-1], b0$upper[-1], info = family)
  }
})

test_that("adc_bounds() rescaling x rescales the unit-bearing bounds", {
  s <- 10
  b0 <- adc_bounds(x_reg, family = "adc")
  b1 <- adc_bounds(x_reg * s, family = "adc")
  # start, median_lag in units of x; sdlog dimensionless; decay_rate in 1 / x
  expect_equal(b1$lower[c(1, 2)], b0$lower[c(1, 2)] * s)
  expect_equal(b1$upper[c(1, 2)], b0$upper[c(1, 2)] * s)
  expect_equal(b1$lower[3], b0$lower[3])
  expect_equal(b1$upper[3], b0$upper[3])
  expect_equal(b1$lower[4], b0$lower[4] / s)
  expect_equal(b1$upper[4], b0$upper[4] / s)

  e0 <- adc_bounds(x_reg, family = "emg")
  e1 <- adc_bounds(x_reg * s, family = "emg")
  expect_equal(e1$lower[1:2], e0$lower[1:2] * s)
  expect_equal(e1$upper[1:2], e0$upper[1:2] * s)
  expect_equal(e1$lower[3], e0$lower[3] / s)
  expect_equal(e1$upper[3], e0$upper[3] / s)
})

test_that("adc_bounds() contain the true parameters of the helper data", {
  d <- make_adc_data()
  b <- adc_bounds(d$x, n_terms = 2, family = "adc")
  p <- c(5, 10, 0.35, 0.1, 55, 12, 0.3, 0.12)
  expect_true(all(p >= b$lower & p <= b$upper))

  e <- make_emg_data()
  be <- adc_bounds(e$x, n_terms = 2, family = "emg")
  pe <- c(30, 4, 0.10, 70, 5, 0.12)
  expect_true(all(pe >= be$lower & pe <= be$upper))
})

test_that("adc_bounds() lets the rise width fall below one grid step (documented behavior)", {
  # The smallest sdlog combined with the largest median_lag gives a rise
  # width, roughly sdlog * median_lag, that can be narrower than the grid
  # step. Box bounds cannot rule this out; see the 'Known risks' notes.
  b <- adc_bounds(x_reg, family = "adc")
  dx <- stats::median(diff(x_reg))
  expect_lt(b$lower[3] * b$upper[2], dx)
})

test_that("adc_bounds() accepts integer x and a minimal grid", {
  expect_length(adc_bounds(0:10)$lower, 4)
  # minpeakdistance + 2 distinct values is the minimum
  expect_length(adc_bounds(c(0, 1, 2), minpeakdistance = 1)$lower, 4)
  expect_length(adc_bounds(0:4, minpeakdistance = 3)$lower, 4)
})

# adc_bounds(): errors ---------------------------------------------------------

test_that("adc_bounds() errors on an invalid family", {
  expect_error(adc_bounds(x_reg, family = "rbf"), "should be one of")
})

test_that("adc_bounds() errors on non-numeric or non-finite x", {
  msg <- "`x` must be a numeric vector of finite values"
  expect_error(adc_bounds("a"), msg)
  expect_error(adc_bounds(NULL), msg)
  expect_error(adc_bounds(c(0, NA, 2, 3)), msg)
  expect_error(adc_bounds(c(0, Inf, 2, 3)), msg)
  expect_error(adc_bounds(c(0, NaN, 2, 3)), msg)
})

test_that("adc_bounds() errors when there are too few distinct x values", {
  msg <- "at least `minpeakdistance \\+ 2` distinct values"
  expect_error(adc_bounds(c(0, 1)), msg)
  expect_error(adc_bounds(0), msg)
  expect_error(adc_bounds(c(1, 1, 1, 2, 2)), msg)          # 2 distinct
  expect_error(adc_bounds(0:3, minpeakdistance = 3), msg)  # needs 5
})

test_that("adc_bounds() errors when n_terms or minpeakdistance is not a positive whole number", {
  msg_n <- "`n_terms` must be a single positive whole number"
  expect_error(adc_bounds(x_reg, n_terms = 0), msg_n)
  expect_error(adc_bounds(x_reg, n_terms = -1), msg_n)
  expect_error(adc_bounds(x_reg, n_terms = 1.5), msg_n)
  expect_error(adc_bounds(x_reg, n_terms = NA), msg_n)
  expect_error(adc_bounds(x_reg, n_terms = c(1, 2)), msg_n)
  expect_error(adc_bounds(x_reg, n_terms = "2"), msg_n)
  expect_error(adc_bounds(x_reg, n_terms = Inf), msg_n)

  msg_m <- "`minpeakdistance` must be a single positive whole number"
  expect_error(adc_bounds(x_reg, minpeakdistance = 0), msg_m)
  expect_error(adc_bounds(x_reg, minpeakdistance = 1.5), msg_m)
  expect_error(adc_bounds(x_reg, minpeakdistance = -2), msg_m)
})

test_that("adc_bounds() errors when a positive scalar argument is invalid", {
  for (nm in c("min_sdlog", "max_sdlog", "max_efold", "steps_to_vanish")) {
    msg <- paste0("`", nm, "` must be a single positive number")
    for (bad in list(0, -1, NA_real_, Inf, c(1, 2), "a")) {
      args <- list(x = x_reg)
      args[[nm]] <- bad
      expect_error(do.call(adc_bounds, args), msg, info = nm)
    }
  }
})

test_that("adc_bounds() errors when margin is negative or invalid, but allows zero", {
  msg <- "`margin` must be a single non-negative number"
  expect_error(adc_bounds(x_reg, margin = -0.1), msg)
  expect_error(adc_bounds(x_reg, margin = NA_real_), msg)
  expect_error(adc_bounds(x_reg, margin = c(0, 1)), msg)
  expect_error(adc_bounds(x_reg, margin = "a"), msg)
  expect_no_error(adc_bounds(x_reg, margin = 0))
})

test_that("adc_bounds() errors when min_sdlog is not less than max_sdlog", {
  msg <- "`min_sdlog` must be less than `max_sdlog`"
  expect_error(adc_bounds(x_reg, min_sdlog = 1, max_sdlog = 0.5), msg)
  expect_error(adc_bounds(x_reg, min_sdlog = 1, max_sdlog = 1), msg)
  # The sdlog arguments are validated even for the emg family.
  expect_error(adc_bounds(x_reg, family = "emg",
                          min_sdlog = 2, max_sdlog = 1), msg)
})

test_that("adc_bounds() rejects the removed rate-bound arguments", {
  expect_error(adc_bounds(x_reg, ratebounds = c(1e-3, 1e3)),
               "unused argument")
  expect_error(adc_bounds(x_reg, xbounds = c(0.1, 0.9)), "unused argument")
  expect_error(adc_bounds(x_reg, accumulation_rate = 1), "unused argument")
})