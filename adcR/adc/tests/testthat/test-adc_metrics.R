# Tests for adc_metrics.R: adc_metrics().
# Expected values are derived from the code (not from a run).
#
# Changes from the old test-adc_metrics.R:
#   * new elements: rel_error, edf, gcv (the old names test no longer matches);
#   * adjusted R-squared is now 1 - (1 - R2) * (n - 1) / (n - k), where k
#     counts every parameter (the old tests used n - k - 1);
#   * n_params may be as large as n - 1 (the old limit was n - 2);
#   * `edf` can be supplied instead of n_params;
#   * a constant `fitted_values` now warns and returns NA for the correlation
#     metrics instead of raising an error;
#   * the adc() example uses the new interface.

y_ref <- c(1, 2, 3, 4, 5)
fit_ref <- c(1, 2, 3, 4, 6)

# For y_ref and fit_ref: residuals are 0, 0, 0, 0, -1, so
# ss_res = 1, ss_tot = 10, sum(y^2) = 55, n = 5.

# Structure --------------------------------------------------------------------

test_that("adc_metrics() returns the documented named list", {
  res <- adc_metrics(y_ref, fit_ref)
  expect_type(res, "list")
  expect_named(res, c(
    "mse", "rmse", "mae", "max_error", "rel_error", "r.squared",
    "adj.r.squared", "aic", "bic", "edf", "gcv", "ccc", "pearson.rho",
    "bias.correct"
  ))
  expect_true(all(vapply(res, is.numeric, logical(1))))
  expect_true(all(lengths(res) == 1L))
})

test_that("adc_metrics() accepts integer input", {
  res <- adc_metrics(1:5, c(1L, 2L, 3L, 4L, 6L))
  expect_equal(res$mse, 0.2)
})

# Error measures ---------------------------------------------------------------

test_that("adc_metrics() computes the error measures and R-squared", {
  res <- adc_metrics(y_ref, fit_ref)
  expect_equal(res$mse, 0.2)
  expect_equal(res$rmse, sqrt(0.2))
  expect_equal(res$mae, 0.2)
  expect_equal(res$max_error, 1)
  expect_equal(res$r.squared, 0.9)
})

test_that("adc_metrics() computes the relative error", {
  res <- adc_metrics(y_ref, fit_ref)
  expect_equal(res$rel_error, sqrt(1 / 55))

  # General formula, on data with negative values.
  set.seed(3)
  y <- rnorm(40)
  fitted <- y + rnorm(40, sd = 0.2)
  expect_equal(adc_metrics(y, fitted)$rel_error,
               sqrt(sum((y - fitted)^2) / sum(y^2)))
})

test_that("adc_metrics() reports a perfect fit", {
  res <- adc_metrics(y_ref, y_ref)
  expect_equal(res$mse, 0)
  expect_equal(res$rmse, 0)
  expect_equal(res$mae, 0)
  expect_equal(res$max_error, 0)
  expect_equal(res$rel_error, 0)
  expect_equal(res$r.squared, 1)
  expect_equal(res$ccc, 1)
  expect_equal(res$pearson.rho, 1)
  expect_equal(res$bias.correct, 1)
})

test_that("adc_metrics() R-squared can be negative", {
  res <- adc_metrics(1:5, 5:1)
  # ss_res = 40, ss_tot = 10
  expect_equal(res$r.squared, -3)
  expect_equal(res$pearson.rho, -1)
  expect_equal(res$ccc, -1)
})

# CCC --------------------------------------------------------------------------

test_that("adc_metrics() computes Lin's CCC, Pearson rho and the bias correction", {
  res <- adc_metrics(y_ref, fit_ref)
  # var(y) = 2, var(fit) = 2.96, cov = 2.4, mean difference = 0.2
  expect_equal(res$ccc, 2 * 2.4 / (2 + 2.96 + 0.2^2))
  expect_equal(res$ccc, 0.96)
  expect_equal(res$pearson.rho, 2.4 / sqrt(2 * 2.96))
  expect_equal(res$bias.correct, res$ccc / res$pearson.rho)
})

test_that("adc_metrics() CCC matches an independent formula (divisor n)", {
  set.seed(1)
  y <- rnorm(60, 5, 2)
  fitted <- 0.8 * y + 0.7 + rnorm(60, sd = 0.5)
  n <- length(y)

  my <- mean(y)
  mf <- mean(fitted)
  vy <- sum((y - my)^2) / n
  vf <- sum((fitted - mf)^2) / n
  cv <- sum((y - my) * (fitted - mf)) / n
  expected_ccc <- 2 * cv / (vy + vf + (my - mf)^2)

  res <- adc_metrics(y, fitted)
  expect_equal(res$ccc, expected_ccc)
  expect_equal(res$pearson.rho, stats::cor(y, fitted))
  expect_equal(res$ccc, res$pearson.rho * res$bias.correct)
  expect_lte(res$ccc, 1)
})

test_that("adc_metrics() CCC penalizes a constant shift but Pearson rho does not", {
  res <- adc_metrics(y_ref, y_ref + 1)
  expect_equal(res$pearson.rho, 1)
  expect_equal(res$ccc, 0.8)
  expect_equal(res$bias.correct, 0.8)
  expect_equal(res$mse, 1)
  expect_equal(res$r.squared, 0.5)
})

test_that("adc_metrics() warns and returns NA correlations for a constant fit", {
  expect_warning(
    res <- adc_metrics(y_ref, rep(3, 5)),
    "`fitted_values` is constant"
  )
  expect_identical(res$ccc, NA_real_)
  expect_identical(res$pearson.rho, NA_real_)
  expect_identical(res$bias.correct, NA_real_)

  # The other metrics are computed as usual: residuals -2, -1, 0, 1, 2.
  expect_equal(res$mse, 2)
  expect_equal(res$r.squared, 0)
  expect_equal(res$max_error, 2)
  expect_equal(res$rel_error, sqrt(10 / 55))
})

# Parameter count: none, n_params, edf -----------------------------------------

test_that("adc_metrics() leaves information metrics NA when neither n_params nor edf is given", {
  res <- adc_metrics(y_ref, fit_ref)
  expect_identical(res$adj.r.squared, NA_real_)
  expect_identical(res$aic, NA_real_)
  expect_identical(res$bic, NA_real_)
  expect_identical(res$edf, NA_real_)
  expect_identical(res$gcv, NA_real_)
})

test_that("adc_metrics() uses n_params for adjusted R-squared, AIC, BIC and GCV", {
  res <- adc_metrics(y_ref, fit_ref, n_params = 2)
  n <- 5
  # adjusted R-squared: 1 - (1 - R2) * (n - 1) / (n - k)
  expect_equal(res$adj.r.squared, 1 - (1 - 0.9) * (n - 1) / (n - 2))
  expect_equal(res$adj.r.squared, 1 - 0.1 * 4 / 3)
  expect_equal(res$aic, n * log(0.2) + 2 * 2)
  expect_equal(res$bic, n * log(0.2) + 2 * log(n))

  # edf defaults to n_params; gcv = n * RSS / (n - edf)^2
  expect_equal(res$edf, 2)
  expect_equal(res$gcv, 5 * 1 / (5 - 2)^2)
})

test_that("adc_metrics() uses edf when only edf is given", {
  res <- adc_metrics(y_ref, fit_ref, edf = 2.5)
  n <- 5
  expect_equal(res$adj.r.squared, 1 - 0.1 * 4 / 2.5)
  expect_equal(res$aic, n * log(0.2) + 2 * 2.5)
  expect_equal(res$bic, n * log(0.2) + 2.5 * log(n))
  expect_equal(res$edf, 2.5)
  expect_equal(res$gcv, 5 * 1 / (5 - 2.5)^2)
  expect_equal(res$gcv, 0.8)
})

test_that("adc_metrics() with both given uses n_params for AIC, BIC and adjusted R-squared, and edf for GCV", {
  res <- adc_metrics(y_ref, fit_ref, n_params = 2, edf = 2.5)
  n <- 5
  expect_equal(res$adj.r.squared, 1 - 0.1 * 4 / 3)
  expect_equal(res$aic, n * log(0.2) + 2 * 2)
  expect_equal(res$bic, n * log(0.2) + 2 * log(n))
  expect_equal(res$edf, 2.5)
  expect_equal(res$gcv, 5 * 1 / (5 - 2.5)^2)
})

test_that("adc_metrics() gives the same results for n_params = k and edf = k", {
  a <- adc_metrics(y_ref, fit_ref, n_params = 2)
  b <- adc_metrics(y_ref, fit_ref, edf = 2)
  expect_equal(a, b)
})

test_that("adc_metrics() with n_params = 0 or edf = 0 gives the documented values", {
  res <- adc_metrics(y_ref, fit_ref, n_params = 0)
  # adjusted R-squared: 1 - 0.1 * (n - 1) / n
  expect_equal(res$adj.r.squared, 1 - 0.1 * 4 / 5)
  expect_equal(res$aic, 5 * log(0.2))
  expect_equal(res$bic, 5 * log(0.2))
  expect_equal(res$gcv, 5 * 1 / 25)  # equals mse when edf = 0

  expect_equal(adc_metrics(y_ref, fit_ref, edf = 0), res)
})

test_that("adc_metrics() does not change the other metrics when n_params or edf is supplied", {
  without <- adc_metrics(y_ref, fit_ref)
  for (with in list(adc_metrics(y_ref, fit_ref, n_params = 1),
                    adc_metrics(y_ref, fit_ref, edf = 1.5))) {
    for (name in c("mse", "rmse", "mae", "max_error", "rel_error",
                   "r.squared", "ccc", "pearson.rho", "bias.correct")) {
      expect_equal(with[[name]], without[[name]], info = name)
    }
  }
})

test_that("adc_metrics() accepts the largest allowed n_params and edf", {
  # n = 5: n_params can be at most 4, edf must be below 5
  expect_no_error(adc_metrics(y_ref, fit_ref, n_params = 4))
  res <- adc_metrics(y_ref, fit_ref, n_params = 4)
  expect_equal(res$adj.r.squared, 1 - 0.1 * 4 / 1)
  expect_no_error(adc_metrics(y_ref, fit_ref, edf = 4.9))
})

test_that("adc_metrics() warns and returns -Inf for AIC and BIC on a perfect fit with n_params or edf", {
  expect_warning(
    res <- adc_metrics(y_ref, y_ref, n_params = 1),
    "perfect fit"
  )
  expect_equal(res$aic, -Inf)
  expect_equal(res$bic, -Inf)

  expect_warning(
    res <- adc_metrics(y_ref, y_ref, edf = 1.5),
    "perfect fit"
  )
  expect_equal(res$aic, -Inf)
  expect_equal(res$bic, -Inf)
  expect_equal(res$adj.r.squared, 1)
  expect_equal(res$gcv, 0)
})

test_that("adc_metrics() does not warn on a perfect fit when neither n_params nor edf is given", {
  expect_no_warning(adc_metrics(y_ref, y_ref))
})

# Validation -------------------------------------------------------------------

test_that("adc_metrics() validates y", {
  expect_error(adc_metrics("a", y_ref), "`y` must be a numeric vector")
  expect_error(adc_metrics(matrix(1:6, nrow = 2), 1:6),
               "`y` must be a numeric vector")
  expect_error(adc_metrics(NULL, y_ref), "`y` must be a numeric vector")
  expect_error(adc_metrics(1, 1), "length >= 2")
  expect_error(adc_metrics(numeric(0), numeric(0)), "length >= 2")
  expect_error(adc_metrics(c(1, NA, 3), c(1, 2, 3)), "`y`.*finite")
  expect_error(adc_metrics(c(1, Inf, 3), c(1, 2, 3)), "`y`.*finite")
})

test_that("adc_metrics() validates fitted_values", {
  expect_error(adc_metrics(y_ref, "a"),
               "`fitted_values` must be a numeric vector")
  expect_error(adc_metrics(1:4, matrix(1:4, nrow = 2)),
               "`fitted_values` must be a numeric vector")
  expect_error(adc_metrics(c(1, 2, 3), c(1, NA, 3)),
               "`fitted_values`.*finite")
  expect_error(adc_metrics(c(1, 2, 3), c(1, -Inf, 3)),
               "`fitted_values`.*finite")
})

test_that("adc_metrics() errors when y and fitted_values differ in length", {
  expect_error(adc_metrics(c(1, 2, 3), c(1, 2)), "same length")
  expect_error(adc_metrics(c(1, 2), c(1, 2, 3)), "same length")
})

test_that("adc_metrics() validates n_params", {
  msg <- "`n_params` must be NULL or a non-negative integer"
  expect_error(adc_metrics(y_ref, fit_ref, n_params = -1), msg)
  expect_error(adc_metrics(y_ref, fit_ref, n_params = 1.5), msg)
  expect_error(adc_metrics(y_ref, fit_ref, n_params = NA_real_), msg)
  expect_error(adc_metrics(y_ref, fit_ref, n_params = Inf), msg)
  expect_error(adc_metrics(y_ref, fit_ref, n_params = "a"), msg)
  expect_error(adc_metrics(y_ref, fit_ref, n_params = c(1, 2)), msg)
})

test_that("adc_metrics() requires n_params < length(y)", {
  expect_error(adc_metrics(y_ref, fit_ref, n_params = 5),
               "`n_params` must be less than `length\\(y\\)` \\(5\\)")
  expect_error(adc_metrics(y_ref, fit_ref, n_params = 10), "less than")
})

test_that("adc_metrics() validates edf", {
  msg <- "`edf` must be NULL or a number with 0 <= edf < length\\(y\\)"
  expect_error(adc_metrics(y_ref, fit_ref, edf = -0.1), msg)
  expect_error(adc_metrics(y_ref, fit_ref, edf = 5), msg)
  expect_error(adc_metrics(y_ref, fit_ref, edf = 6), msg)
  expect_error(adc_metrics(y_ref, fit_ref, edf = NA_real_), msg)
  expect_error(adc_metrics(y_ref, fit_ref, edf = Inf), msg)
  expect_error(adc_metrics(y_ref, fit_ref, edf = "a"), msg)
  expect_error(adc_metrics(y_ref, fit_ref, edf = c(1, 2)), msg)
})

test_that("adc_metrics() errors when y is constant", {
  expect_error(adc_metrics(rep(2, 5), y_ref), "`y` is constant")
})

# Use with adc() ---------------------------------------------------------------

test_that("adc_metrics() works on the output of adc()", {
  skip_on_cran()
  d <- make_adc_data(n = 150)
  fit <- adc(d$x, d$y, n_terms = 2)

  res <- adc_metrics(d$y, fit$fitted.values, edf = fit$edf)
  expect_true(all(is.finite(unlist(res))))
  expect_lte(res$r.squared, 1)
  expect_lte(res$ccc, 1 + 1e-12)
  expect_equal(res$edf, fit$edf)

  # Counting 5 parameters per adc term (no intercept) also works.
  res_n <- adc_metrics(d$y, fit$fitted.values,
                       n_params = 5 * nrow(fit$coefficients))
  expect_true(is.finite(res_n$aic))
  expect_equal(res_n$rmse, res$rmse)
})
