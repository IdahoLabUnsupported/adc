# Tests for compare.R: adc_compare(), adc_compare_plot(), print.adc_compare()
# and the internal .cmp_* helpers.
# Expected values are derived from the code (not from a run). There was no old
# test file for this code, so everything here is new.
#
# Only "gam" and "scasm" need mgcv, and only the plots need ggplot2. Most
# tests use the spline and Fourier methods, so they run without either
# package. Tests that fit models are skipped on CRAN.

# Helpers ----------------------------------------------------------------------

cmp_cache <- new.env()

cmp_data <- function() make_adc_data(n = 150)

# One ADC fit, reused through adc_fit so that the comparison itself is cheap.
cmp_adc_fit <- function() {
  if (is.null(cmp_cache$fit)) {
    d <- cmp_data()
    cmp_cache$fit <- adc(d$x, d$y, n_terms = 2)
  }
  cmp_cache$fit
}

# Settings that keep the comparison fast and deterministic.
cmp_args <- list(reps = 1, slow_reps = 1, single_thread = FALSE,
                 acf_lag_max = 20)

# Spline and Fourier only (no suggested packages needed).
cmp_light <- function() {
  if (is.null(cmp_cache$light)) {
    d <- cmp_data()
    cmp_cache$light <- do.call(
      adc_compare,
      c(list(d$x, d$y, adc_fit = cmp_adc_fit(),
             methods = c("spline", "fft")), cmp_args)
    )
  }
  cmp_cache$light
}

# Spline, GAM and Fourier.
cmp_full <- function() {
  if (is.null(cmp_cache$full)) {
    d <- cmp_data()
    cmp_cache$full <- do.call(
      adc_compare,
      c(list(d$x, d$y, adc_fit = cmp_adc_fit(),
             methods = c("spline", "gam", "fft")), cmp_args)
    )
  }
  cmp_cache$full
}

# Light comparison with a frontier over one and two ADC terms.
cmp_frontier <- function() {
  if (is.null(cmp_cache$frontier)) {
    d <- cmp_data()
    cmp_cache$frontier <- do.call(
      adc_compare,
      c(list(d$x, d$y, adc_fit = cmp_adc_fit(), methods = "spline",
             frontier_terms = c(1, 2),
             frontier_methods = c("spline", "fft")), cmp_args)
    )
  }
  cmp_cache$frontier
}

table_columns <- c("method", "edf", "rmse", "rel_error", "ccc", "aic",
                   "roughness", "tv_ratio", "turning_points", "seconds")

# .cmp_smoothness() ------------------------------------------------------------

test_that(".cmp_smoothness() of a straight line is perfectly smooth and monotone", {
  xn <- seq(0, 1, length.out = 50)
  s <- .cmp_smoothness(xn, 2 * xn + 1, y_range = 2)
  expect_equal(s$roughness, 0, tolerance = 1e-8)
  expect_equal(s$tv_ratio, 1)
  expect_equal(s$turning_points, 0)
})

test_that(".cmp_smoothness() has tv_ratio 1 and no turning points for a monotone curve", {
  xn <- seq(0, 1, length.out = 80)
  s <- .cmp_smoothness(xn, xn^2, y_range = 1)
  expect_equal(s$tv_ratio, 1)
  expect_equal(s$turning_points, 0)
  expect_gt(s$roughness, 0)
})

test_that(".cmp_smoothness() counts 2k turning points for a sine with k periods", {
  xn <- seq(0, 1, length.out = 1001)
  for (k in 1:3) {
    s <- .cmp_smoothness(xn, sin(2 * pi * k * xn), y_range = 2)
    expect_equal(s$turning_points, 2 * k, info = paste("k =", k))
    # total variation is 4k and the range is 2
    expect_equal(s$tv_ratio, 2 * k, tolerance = 1e-2, info = paste("k =", k))
  }
})

test_that(".cmp_smoothness() matches a hand calculation for a single peak", {
  # fitted 0, 1, 0 on xn 0, 0.5, 1 with y_range 1:
  # slopes 2 and -2, width 0.5, curvature -8, roughness 64 * 0.5
  s <- .cmp_smoothness(c(0, 0.5, 1), c(0, 1, 0), y_range = 1)
  expect_equal(s$roughness, 32)
  expect_equal(s$tv_ratio, 2)
  expect_equal(s$turning_points, 1)
})

test_that(".cmp_smoothness() roughness is dimensionless", {
  xn <- seq(0, 1, length.out = 200)
  f <- sin(2 * pi * 2 * xn)
  base <- .cmp_smoothness(xn, f, y_range = 2)
  # Rescaling the fit together with y_range, or shifting it, changes nothing.
  expect_equal(.cmp_smoothness(xn, 5 * f, y_range = 10)$roughness,
               base$roughness)
  expect_equal(.cmp_smoothness(xn, f + 100, y_range = 2)$roughness,
               base$roughness)
})

test_that(".cmp_smoothness() ignores flat steps below 1e-6 of the range", {
  xn <- seq(0, 1, length.out = 30)
  ramp <- seq(0, 1, length.out = 20)
  plateau <- 1 + 1e-9 * c(1, -1, 1, -1, 1, -1, 1, -1, 1, -1)
  s <- .cmp_smoothness(xn, c(ramp, plateau), y_range = 1)
  expect_equal(s$turning_points, 0)
})

test_that(".cmp_smoothness() handles a constant curve", {
  xn <- seq(0, 1, length.out = 20)
  s <- .cmp_smoothness(xn, rep(3, 20), y_range = 1)
  expect_equal(s$roughness, 0)
  expect_identical(s$tv_ratio, NA_real_)
  expect_equal(s$turning_points, 0)
})

# Other helpers ----------------------------------------------------------------

test_that(".cmp_labels maps method names to display labels", {
  expect_equal(.cmp_labels[["spline"]], "Spline")
  expect_equal(.cmp_labels[["gam"]], "GAM")
  expect_equal(.cmp_labels[["scasm"]], "scasm")
  expect_equal(.cmp_labels[["fft"]], "FFT")
  expect_false("rbf" %in% names(.cmp_labels))
})

test_that(".cmp_score() returns one row whose metrics agree with adc_metrics()", {
  set.seed(5)
  d <- cmp_data()
  fitted <- d$y + rnorm(length(d$y), sd = 0.05)
  xn <- (d$x - min(d$x)) / diff(range(d$x))

  row <- .cmp_score("Test", d$y, fitted, edf = 7.5, seconds = 1.25, xn = xn)
  m <- adc_metrics(d$y, fitted, edf = 7.5)

  expect_s3_class(row, "data.frame")
  expect_equal(nrow(row), 1)
  expect_named(row, table_columns)
  expect_equal(row$method, "Test")
  expect_equal(row$edf, m$edf)
  expect_equal(row$rmse, m$rmse)
  expect_equal(row$rel_error, m$rel_error)
  expect_equal(row$ccc, m$ccc)
  expect_equal(row$aic, m$aic)
  expect_equal(row$seconds, 1.25)

  s <- .cmp_smoothness(xn, fitted, diff(range(d$y)))
  expect_equal(row$roughness, s$roughness)
  expect_equal(row$tv_ratio, s$tv_ratio)
  expect_equal(row$turning_points, s$turning_points)
})

test_that(".cmp_score() accepts a missing time", {
  set.seed(5)
  d <- cmp_data()
  fitted <- d$y + rnorm(length(d$y), sd = 0.05)
  xn <- (d$x - min(d$x)) / diff(range(d$x))
  row <- .cmp_score("Test", d$y, fitted, 5, NA_real_, xn)
  expect_true(is.na(row$seconds))
})

test_that(".cmp_round() rounds every column except the first", {
  df <- data.frame(method = "a", v = 1.23456, w = 9.87654)
  out <- .cmp_round(df, 2)
  expect_equal(out$method, "a")
  expect_equal(out$v, 1.23)
  expect_equal(out$w, 9.88)
})

test_that(".cmp_reps() uses reps for fast methods and slow_reps for slow ones", {
  expect_equal(.cmp_reps("spline", 10, 3), 10)
  expect_equal(.cmp_reps("gam", 10, 3), 10)
  expect_equal(.cmp_reps("scasm", 10, 3), 3)
  expect_equal(.cmp_reps("fft", 10, 3), 3)
})

test_that(".cmp_timed() evaluates the expression reps times and returns the last value", {
  counter <- new.env()
  counter$n <- 0
  run <- .cmp_timed({
    counter$n <- counter$n + 1
    counter$n
  }, reps = 3)

  expect_equal(counter$n, 3)
  expect_equal(run$value, 3)
  expect_named(run, c("value", "seconds"))
  expect_length(run$seconds, 1)
  expect_gte(run$seconds, 0)
})

test_that(".cmp_require() passes for an installed package and errors naming a missing one", {
  expect_true(.cmp_require("stats", "for testing"))
  expect_error(
    .cmp_require("notapackage123", "for testing"),
    "Package 'notapackage123' is required for testing"
  )
  expect_error(.cmp_require("notapackage123", "for testing"),
               "install.packages")
})

test_that(".cmp_acf() returns the residual autocorrelation and the 95% band", {
  set.seed(9)
  y <- rnorm(100)
  out <- .cmp_acf(y, list(A = rep(0, 100), B = rep(mean(y), 100)),
                  "selected", lag_max = 10)

  expect_s3_class(out, "data.frame")
  expect_named(out, c("method", "fit", "lag", "acf", "ci"))
  expect_equal(nrow(out), 20)
  expect_equal(unique(out$method), c("A", "B"))
  expect_equal(unique(out$fit), "selected")
  expect_equal(out$lag[out$method == "A"], 1:10)
  expect_equal(unique(out$ci), qnorm(0.975) / sqrt(100))
  expect_true(all(abs(out$acf) <= 1))
})

# Fourier helpers --------------------------------------------------------------

fourier_ctx <- function(y, sizes = c(3, 5, 9, 31, 61)) {
  n <- length(y)
  list(xn = seq(0, 1, length.out = n), y = y, n = n, fourier_sizes = sizes)
}

test_that(".cmp_fourier_fit() fits a constant for size 1 and has rank equal to the size", {
  set.seed(2)
  ctx <- fourier_ctx(rnorm(100))

  f1 <- .cmp_fourier_fit(ctx, 1)
  expect_equal(f1$rank, 1)
  expect_equal(f1$fitted, rep(mean(ctx$y), 100))

  for (k in c(3, 7, 15)) {
    expect_equal(.cmp_fourier_fit(ctx, k)$rank, k, info = paste("size", k))
  }
})

test_that(".cmp_fourier_fit() recovers a low-frequency signal exactly", {
  xn <- seq(0, 1, length.out = 120)
  y <- 2 + 3 * sin(2 * pi * xn) - 1.5 * cos(2 * pi * 2 * xn)
  fit <- .cmp_fourier_fit(fourier_ctx(y), 5)
  expect_equal(fit$fitted, y, tolerance = 1e-8)
})

test_that(".cmp_fourier_select() returns one of the sizes and avoids overfitting", {
  set.seed(4)
  xn <- seq(0, 1, length.out = 200)
  y <- sin(2 * pi * 2 * xn) + rnorm(200, sd = 0.3)
  ctx <- fourier_ctx(y)

  size <- .cmp_fourier_select(ctx)
  expect_true(size %in% ctx$fourier_sizes)
  expect_lt(size, 31)
  expect_gte(size, 5)
})

# adc_compare(): arguments ------------------------------------------------------

test_that("adc_compare() requires n_terms or adc_fit", {
  d <- make_adc_data(n = 60)
  expect_error(adc_compare(d$x, d$y, methods = "spline",
                           single_thread = FALSE),
               "Supply either `n_terms` or `adc_fit`")
})

test_that("adc_compare() validates x and y", {
  expect_error(adc_compare(c(1, 1, 2), c(1, 2, 3), n_terms = 1,
                           methods = "spline"),
               "strictly increasing")
  expect_error(adc_compare(1:5, 1:4, n_terms = 1, methods = "spline"),
               "same length")
})

test_that("adc_compare() validates adc_args, k_factor and methods", {
  d <- make_adc_data(n = 60)
  expect_error(adc_compare(d$x, d$y, n_terms = 1, methods = "spline",
                           adc_args = "intercept"),
               "`adc_args` must be a list")
  expect_error(adc_compare(d$x, d$y, n_terms = 1, methods = "spline",
                           k_factor = 0),
               "`k_factor`")
  expect_error(adc_compare(d$x, d$y, n_terms = 1, methods = "spline",
                           k_factor = NA),
               "`k_factor`")
  expect_error(adc_compare(d$x, d$y, n_terms = 1, methods = "rbf"),
               "should be one of")
  expect_error(adc_compare(d$x, d$y, n_terms = 1, methods = "spline",
                           frontier_methods = "rbf"),
               "should be one of")
})

test_that("adc_compare() rejects the removed rbf arguments", {
  d <- make_adc_data(n = 60)
  expect_error(adc_compare(d$x, d$y, n_terms = 1, rbf_centers = 10),
               "unused argument")
  expect_error(adc_compare(d$x, d$y, n_terms = 1, rbf_sizes = 10),
               "unused argument")
})

test_that("adc_compare() validates fourier_sizes before fitting", {
  d <- make_adc_data(n = 60)
  msg <- "`fourier_sizes` must be odd and smaller than length\\(x\\)"
  expect_error(adc_compare(d$x, d$y, n_terms = 1, methods = "spline",
                           single_thread = FALSE,
                           fourier_sizes = c(5, 10)), msg)
  expect_error(adc_compare(d$x, d$y, n_terms = 1, methods = "spline",
                           single_thread = FALSE,
                           fourier_sizes = c(5, 61)), msg)
})

# adc_compare(): structure -----------------------------------------------------

test_that("adc_compare() returns an adc_compare object with the documented elements", {
  skip_on_cran()
  cmp <- cmp_light()
  expect_s3_class(cmp, "adc_compare")
  expect_named(cmp, c("selected", "matched", "frontier", "fitted", "acf",
                      "data", "settings", "adc"))
  expect_null(cmp$frontier)
  expect_named(cmp$fitted, c("selected", "matched"))
  expect_named(cmp$settings,
               c("k_basis", "fourier_basis", "fourier_max", "edf_target"))
})

test_that("adc_compare() tables have one row per method, ADC first, with the documented columns", {
  skip_on_cran()
  cmp <- cmp_light()
  for (tab in list(cmp$selected, cmp$matched)) {
    expect_s3_class(tab, "data.frame")
    expect_named(tab, table_columns)
    expect_equal(tab$method, c("ADC", "Spline", "FFT"))
    expect_true(all(is.finite(as.matrix(tab[c("edf", "rmse", "rel_error",
                                               "ccc", "aic", "roughness",
                                               "tv_ratio")]))))
  }
})

test_that("adc_compare() orders the methods canonically regardless of the order requested", {
  skip_on_cran()
  d <- cmp_data()
  cmp <- do.call(adc_compare,
                 c(list(d$x, d$y, adc_fit = cmp_adc_fit(),
                        methods = c("fft", "spline")), cmp_args))
  expect_equal(cmp$selected$method, c("ADC", "Spline", "FFT"))
})

test_that("adc_compare() with one method gives two rows", {
  skip_on_cran()
  d <- cmp_data()
  cmp <- do.call(adc_compare,
                 c(list(d$x, d$y, adc_fit = cmp_adc_fit(),
                        methods = "spline"), cmp_args))
  expect_equal(cmp$selected$method, c("ADC", "Spline"))
  expect_equal(cmp$matched$method, c("ADC", "Spline"))
})

test_that("adc_compare() stores the data, the ADC fit and the settings", {
  skip_on_cran()
  d <- cmp_data()
  cmp <- cmp_light()
  fit <- cmp_adc_fit()

  expect_equal(cmp$data, list(x = d$x, y = d$y))
  expect_identical(cmp$adc, fit)
  expect_equal(cmp$settings$edf_target, fit$edf)
  expect_type(cmp$settings$k_basis, "integer")
  expect_lte(cmp$settings$k_basis, length(d$y) %/% 2)
  expect_equal(cmp$settings$fourier_basis %% 2, 1)
  expect_equal(cmp$settings$fourier_max, 71)  # seq(11, 75, by = 10)
})

test_that("adc_compare() fitted values are stored per method for both fits", {
  skip_on_cran()
  d <- cmp_data()
  cmp <- cmp_light()
  for (which in c("selected", "matched")) {
    expect_named(cmp$fitted[[which]], c("ADC", "Spline", "FFT"))
    for (f in cmp$fitted[[which]]) {
      expect_length(f, length(d$y))
      expect_true(all(is.finite(f)))
    }
  }
  expect_equal(cmp$fitted$selected$ADC, cmp_adc_fit()$fitted.values)
})

test_that("adc_compare() residual autocorrelation covers both fits and every method", {
  skip_on_cran()
  cmp <- cmp_light()
  expect_named(cmp$acf, c("method", "fit", "lag", "acf", "ci"))
  expect_equal(nrow(cmp$acf), 2 * 3 * 20)
  expect_equal(sort(unique(cmp$acf$fit)), c("matched", "selected"))
  expect_equal(unique(cmp$acf$method), c("ADC", "Spline", "FFT"))
  expect_equal(range(cmp$acf$lag), c(1, 20))
  expect_equal(unique(cmp$acf$ci), qnorm(0.975) / sqrt(150))
})

# adc_compare(): ADC and method rows -------------------------------------------

test_that("adc_compare() ADC row uses the fit's edf and metrics", {
  skip_on_cran()
  d <- cmp_data()
  fit <- cmp_adc_fit()
  cmp <- cmp_light()
  m <- adc_metrics(d$y, fit$fitted.values, edf = fit$edf)

  row <- cmp$selected[cmp$selected$method == "ADC", ]
  expect_equal(row$edf, fit$edf)
  expect_equal(row$rmse, m$rmse)
  expect_equal(row$rel_error, m$rel_error)
  expect_equal(row$ccc, m$ccc)
  expect_equal(row$aic, m$aic)

  # ADC is the same in both comparisons.
  expect_equal(cmp$matched[1, ], cmp$selected[1, ])
})

test_that("adc_compare() reports NA timing for ADC when adc_fit is given", {
  skip_on_cran()
  cmp <- cmp_light()
  expect_true(is.na(cmp$selected$seconds[1]))
  expect_true(is.na(cmp$matched$seconds[1]))
})

test_that("adc_compare() timing columns are non-negative for the other methods", {
  skip_on_cran()
  cmp <- cmp_light()
  expect_true(all(cmp$selected$seconds[-1] >= 0))
  expect_true(all(cmp$matched$seconds[-1] >= 0))
})

test_that("adc_compare() table metrics agree with adc_metrics() for every method", {
  skip_on_cran()
  d <- cmp_data()
  cmp <- cmp_light()
  for (which in c("selected", "matched")) {
    tab <- cmp[[which]]
    for (i in seq_len(nrow(tab))) {
      fitted <- cmp$fitted[[which]][[tab$method[i]]]
      m <- adc_metrics(d$y, fitted, edf = tab$edf[i])
      expect_equal(tab$rmse[i], m$rmse, info = paste(which, tab$method[i]))
      expect_equal(tab$rel_error[i], m$rel_error,
                   info = paste(which, tab$method[i]))
      expect_equal(tab$ccc[i], m$ccc, info = paste(which, tab$method[i]))
      expect_equal(tab$aic[i], m$aic, info = paste(which, tab$method[i]))
    }
  }
})

test_that("adc_compare() smoothness columns are consistent", {
  skip_on_cran()
  cmp <- cmp_light()
  for (tab in list(cmp$selected, cmp$matched)) {
    expect_true(all(tab$roughness >= 0))
    expect_true(all(tab$tv_ratio >= 1 - 1e-8))
    expect_true(all(tab$turning_points >= 0))
    expect_true(all(tab$turning_points == round(tab$turning_points)))
  }
})

test_that("adc_compare() selected spline is smooth.spline() with its own df", {
  skip_on_cran()
  d <- cmp_data()
  cmp <- cmp_light()
  sp <- stats::smooth.spline(d$x, d$y)
  expect_equal(cmp$selected$edf[cmp$selected$method == "Spline"], sp$df)
  expect_equal(cmp$fitted$selected$Spline, as.numeric(stats::fitted(sp)))
})

test_that("adc_compare() selected Fourier fit has the GCV-minimizing odd size", {
  skip_on_cran()
  d <- cmp_data()
  cmp <- cmp_light()
  n <- length(d$y)
  xn <- (d$x - min(d$x)) / diff(range(d$x))
  size <- cmp$settings$fourier_basis

  gcv <- vapply(seq(11, 71, by = 10), function(k) {
    angle <- outer(2 * pi * xn, seq_len((k - 1) / 2))
    fit <- stats::lm.fit(cbind(1, sin(angle), cos(angle)), d$y)
    n * sum(fit$residuals^2) / (n - fit$rank)^2
  }, numeric(1))
  expect_equal(size, seq(11, 71, by = 10)[which.min(gcv)])

  expect_equal(cmp$selected$edf[cmp$selected$method == "FFT"], size)
  expect_equal(size %% 2, 1)
})

test_that("adc_compare() matched comparison puts each method near the ADC edf", {
  skip_on_cran()
  cmp <- cmp_light()
  target <- cmp_adc_fit()$edf
  tab <- cmp$matched

  expect_lt(abs(tab$edf[tab$method == "Spline"] - target), 1)
  # The Fourier basis uses the nearest odd size.
  fft_edf <- tab$edf[tab$method == "FFT"]
  expect_lte(abs(fft_edf - target), 1 + 1e-8)
  expect_equal(fft_edf %% 2, 1)
})

test_that("adc_compare() accepts custom fourier_sizes", {
  skip_on_cran()
  d <- cmp_data()
  cmp <- do.call(adc_compare,
                 c(list(d$x, d$y, adc_fit = cmp_adc_fit(), methods = "fft",
                        fourier_sizes = c(5, 9, 15)), cmp_args))
  expect_true(cmp$settings$fourier_basis %in% c(5, 9, 15))
  expect_equal(cmp$settings$fourier_max, 15)
})

test_that("adc_compare() fits ADC itself and passes adc_args to adc()", {
  skip_on_cran()
  e <- make_emg_data(n = 150)
  cmp <- do.call(
    adc_compare,
    c(list(e$x, e$y, n_terms = 2, adc_args = list(family = "emg"),
           methods = "spline"), cmp_args)
  )
  expect_equal(cmp$adc$family, "emg")
  expect_false(is.na(cmp$selected$seconds[1]))
  expect_gte(cmp$selected$seconds[1], 0)
  expect_equal(cmp$selected$edf[1], cmp$adc$edf)
})

# Frontier ---------------------------------------------------------------------

test_that("adc_compare() frontier has a setting column and the requested methods", {
  skip_on_cran()
  fr <- cmp_frontier()$frontier
  expect_s3_class(fr, "data.frame")
  expect_named(fr, c(table_columns, "setting"))
  expect_true(all(c(1, 2) %in% fr$setting))
  expect_setequal(unique(fr$method), c("ADC", "Spline", "FFT"))
  expect_false("GAM" %in% fr$method)
  expect_equal(rownames(fr), as.character(seq_len(nrow(fr))))
  expect_true(all(is.na(fr$seconds)))
})

test_that("adc_compare() frontier ADC edf grows with the number of terms", {
  skip_on_cran()
  fr <- cmp_frontier()$frontier
  adc_rows <- fr[fr$method == "ADC", ]
  adc_rows <- adc_rows[order(adc_rows$setting), ]
  expect_equal(adc_rows$setting, c(1, 2))
  expect_lt(adc_rows$edf[1], adc_rows$edf[2])
})

test_that("adc_compare() frontier methods are matched to the ADC edf at each setting", {
  skip_on_cran()
  fr <- cmp_frontier()$frontier
  for (k in unique(fr$setting)) {
    rows <- fr[fr$setting == k, ]
    target <- rows$edf[rows$method == "ADC"]
    expect_lt(abs(rows$edf[rows$method == "Spline"] - target), 1,
              label = paste("spline, setting", k))
    expect_lte(abs(rows$edf[rows$method == "FFT"] - target), 1 + 1e-8,
               label = paste("fft, setting", k))
  }
})

# mgcv methods -----------------------------------------------------------------

test_that("adc_compare() fits a GAM and matches its edf to the ADC edf", {
  skip_on_cran()
  skip_if_not_installed("mgcv")
  cmp <- cmp_full()
  expect_equal(cmp$selected$method, c("ADC", "Spline", "GAM", "FFT"))
  expect_equal(cmp$matched$method, c("ADC", "Spline", "GAM", "FFT"))

  sel <- cmp$selected[cmp$selected$method == "GAM", ]
  expect_gt(sel$edf, 1)
  expect_lte(sel$edf, cmp$settings$k_basis + 1)
  expect_true(all(is.finite(unlist(sel[-1]))) || is.na(sel$seconds))

  target <- cmp_adc_fit()$edf
  mat <- cmp$matched[cmp$matched$method == "GAM", ]
  expect_lt(abs(mat$edf - target), 2)
  expect_equal(length(cmp$fitted$matched$GAM), 150)
})

test_that(".cmp_formula() builds the unconstrained and constrained mgcv formulas", {
  skip_if_not_installed("mgcv")
  ctx <- list(k_basis = 20L, constraint = "+")

  f <- paste(deparse(.cmp_formula(ctx, FALSE)), collapse = "")
  expect_match(f, "s(x, k = 20, bs = \"bs\")", fixed = TRUE)

  g <- paste(deparse(.cmp_formula(ctx, TRUE)), collapse = "")
  expect_match(g, "bs = \"sc\"", fixed = TRUE)
  expect_match(g, "xt = \"+\"", fixed = TRUE)
  expect_match(g, "- 1", fixed = TRUE)
})

test_that("adc_compare() fits scasm() when mgcv provides it", {
  skip_on_cran()
  skip_if_not_installed("mgcv")
  skip_if_not("scasm" %in% getNamespaceExports("mgcv"),
              "mgcv::scasm() is not available")

  d <- cmp_data()
  cmp <- do.call(adc_compare,
                 c(list(d$x, d$y, adc_fit = cmp_adc_fit(),
                        methods = c("spline", "scasm")), cmp_args))
  expect_equal(cmp$selected$method, c("ADC", "Spline", "scasm"))

  # The edf is approximate when constraints are active: check it loosely.
  edf <- cmp$selected$edf[cmp$selected$method == "scasm"]
  expect_true(is.finite(edf))
  expect_gt(edf, 1)
  expect_equal(length(cmp$fitted$selected$scasm), 150)
})

test_that("adc_compare() names the missing package when mgcv is unavailable", {
  skip_on_cran()
  d <- make_adc_data(n = 60)

  mocked <- tryCatch({
    testthat::local_mocked_bindings(
      requireNamespace = function(package, ..., quietly = FALSE) FALSE,
      .package = "base"
    )
    TRUE
  }, error = function(e) FALSE)
  skip_if_not(mocked, "this testthat version cannot mock base functions")

  expect_error(
    adc_compare(d$x, d$y, n_terms = 1, methods = c("spline", "gam"),
                single_thread = FALSE),
    "Package 'mgcv' is required"
  )
})

# print() ----------------------------------------------------------------------

test_that("print.adc_compare() prints both tables and returns the object invisibly", {
  skip_on_cran()
  cmp <- cmp_light()
  expect_output(print(cmp), "Selected complexity")
  expect_output(print(cmp), "Matched to the ADC edf")
  expect_invisible(print(cmp))
  expect_no_error(capture.output(print(cmp, digits = 1)))
})

test_that("print.adc_compare() mentions the frontier when there is one", {
  skip_on_cran()
  expect_output(print(cmp_frontier()), "Frontier: ")
  expect_false(any(grepl("Frontier", capture.output(print(cmp_light())))))
})

# adc_compare_plot() -----------------------------------------------------------

test_that("adc_compare_plot() returns a ggplot for each type and which", {
  skip_on_cran()
  skip_if_not_installed("ggplot2")
  cmp <- cmp_light()

  for (type in c("fit", "acf")) {
    for (which in c("selected", "matched")) {
      p <- adc_compare_plot(cmp, type = type, which = which)
      expect_s3_class(p, "ggplot")
      expect_no_error(ggplot2::ggplot_build(p))
    }
  }
})

test_that("adc_compare_plot() uses one panel per method with the expected data", {
  skip_on_cran()
  skip_if_not_installed("ggplot2")
  cmp <- cmp_light()

  p_fit <- adc_compare_plot(cmp, "fit")
  expect_equal(nrow(p_fit$data), 150 * 3)
  expect_equal(levels(p_fit$data$method), c("ADC", "Spline", "FFT"))

  p_acf <- adc_compare_plot(cmp, "acf", which = "matched")
  expect_equal(nrow(p_acf$data), 3 * 20)
  expect_equal(unique(as.character(p_acf$data$method)),
               c("ADC", "Spline", "FFT"))
})

test_that("adc_compare_plot() draws the frontier when frontier_terms were given", {
  skip_on_cran()
  skip_if_not_installed("ggplot2")
  cmp <- cmp_frontier()
  p <- adc_compare_plot(cmp, "frontier")
  expect_s3_class(p, "ggplot")
  expect_equal(nrow(p$data), nrow(cmp$frontier))
  expect_no_error(ggplot2::ggplot_build(p))
})

test_that("adc_compare_plot() errors for a frontier without frontier_terms", {
  skip_on_cran()
  skip_if_not_installed("ggplot2")
  expect_error(adc_compare_plot(cmp_light(), "frontier"),
               "Set `frontier_terms`")
})

test_that("adc_compare_plot() accepts dates of the right length and rejects others", {
  skip_on_cran()
  skip_if_not_installed("ggplot2")
  cmp <- cmp_light()

  dates <- as.Date("2020-01-01") + seq_len(150) - 1
  p <- adc_compare_plot(cmp, "fit", dates = dates)
  expect_s3_class(p, "ggplot")
  expect_no_error(ggplot2::ggplot_build(p))

  expect_error(adc_compare_plot(cmp, "fit", dates = dates[-1]),
               "`dates` must have the same length as `x`")
})

test_that("adc_compare_plot() validates object, type and which", {
  skip_on_cran()
  skip_if_not_installed("ggplot2")
  cmp <- cmp_light()
  expect_error(adc_compare_plot(list()), "must come from `adc_compare\\(\\)`")
  expect_error(adc_compare_plot("a"), "must come from `adc_compare\\(\\)`")
  expect_error(adc_compare_plot(cmp, type = "scatter"), "should be one of")
  expect_error(adc_compare_plot(cmp, which = "best"), "should be one of")
})

test_that("adc_compare_plot() names ggplot2 when it is unavailable", {
  skip_on_cran()
  mocked <- tryCatch({
    testthat::local_mocked_bindings(
      requireNamespace = function(package, ..., quietly = FALSE) FALSE,
      .package = "base"
    )
    TRUE
  }, error = function(e) FALSE)
  skip_if_not(mocked, "this testthat version cannot mock base functions")

  expect_error(adc_compare_plot(structure(list(), class = "adc_compare")),
               "Package 'ggplot2' is required to plot comparisons")
})
