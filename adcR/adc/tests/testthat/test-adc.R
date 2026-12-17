# Tests for adc.R: adc(), and the internal adc_kaufman_jacobian(), adc_edf()
# and adc_term_median().
# Expected values are derived from the code (not from a run).
#
# The old test-adc.R used the previous interface (xmedian_estimates,
# initial_unit, accumulation, decay, ratebounds, p, the (0, 1) x range and
# the unit-scale rate parameters). None of that exists any more, so this file
# is a rewrite. Fits are small (n = 150) and the model fits that several tests
# share are computed once, on first use.
#
# Fits can be slow, so every test that fits a model starts with
# skip_on_cran(). Only the validation tests, which fail before the solver
# runs, are fast.

# Helpers ----------------------------------------------------------------------

fit_cache <- new.env()

data_for <- function(family) {
  if (family == "adc") make_adc_data(n = 150) else make_emg_data(n = 150)
}

# A two-term fit, cached by (family, normalize). With normalize = FALSE the
# data are normalized first, so both settings fit the same curves.
get_fit <- function(family, normalize) {
  key <- paste(family, normalize)
  if (is.null(fit_cache[[key]])) {
    d <- data_for(family)
    fit_cache[[key]] <- if (normalize) {
      adc(d$x, d$y, n_terms = 2, family = family)
    } else {
      r <- adc_normalize(d$x, d$y)
      adc(r$x, r$y, n_terms = 2, family = family, normalize = FALSE)
    }
  }
  fit_cache[[key]]
}

# Evaluate an expression, returning its value and every warning message.
collect_warnings <- function(expr) {
  msgs <- character(0)
  value <- withCallingHandlers(
    expr,
    warning = function(w) {
      msgs <<- c(msgs, conditionMessage(w))
      invokeRestart("muffleWarning")
    }
  )
  list(value = value, warnings = msgs)
}

# Stacked parameter vector from a coefficients table, in row order.
pars_from_coefficients <- function(coefficients, family) {
  as.vector(t(as.matrix(coefficients[, adc_par_names(family)])))
}

# Structure --------------------------------------------------------------------

test_that("adc() returns the documented elements (adc and emg)", {
  skip_on_cran()
  for (family in c("adc", "emg")) {
    fit <- get_fit(family, normalize = TRUE)
    expect_named(
      fit,
      c("fitted.values", "intercept", "coefficients", "design_matrix", "edf",
        "start", "normalization", "family", "nonlinear_fit", "sse"),
      info = family
    )
    expect_equal(fit$family, family)
    expect_length(fit$fitted.values, 150)
    expect_length(fit$intercept, 1)
    expect_length(fit$edf, 1)
  }
})

test_that("adc() coefficients have the documented columns, sorted by xmedian", {
  skip_on_cran()
  fit <- get_fit("adc", TRUE)
  expect_s3_class(fit$coefficients, "data.frame")
  expect_named(
    fit$coefficients,
    c("linear_scale", "start", "median_lag", "sdlog", "decay_rate", "xmedian")
  )
  expect_false("accumulation_rate" %in% names(fit$coefficients))
  expect_false(is.unsorted(fit$coefficients$xmedian))
  expect_equal(fit$coefficients$xmedian,
               fit$coefficients$start + fit$coefficients$median_lag)

  fit_e <- get_fit("emg", TRUE)
  expect_named(fit_e$coefficients,
               c("linear_scale", "xmedian", "sd", "decay_rate"))
  expect_false("accumulation_rate" %in% names(fit_e$coefficients))
  expect_false(is.unsorted(fit_e$coefficients$xmedian))
})

test_that("adc() coefficient values are valid parameters", {
  skip_on_cran()
  for (family in c("adc", "emg")) {
    co <- get_fit(family, TRUE)$coefficients
    expect_true(all(co$linear_scale >= 0), info = family)
    expect_true(all(co$decay_rate >= 0), info = family)
    if (family == "adc") {
      expect_true(all(co$median_lag > 0))
      expect_true(all(co$sdlog > 0))
    } else {
      expect_true(all(co$sd > 0))
    }
    # They are accepted by the package's own validators.
    expect_null(check_pars(pars_from_coefficients(co, family), family))
  }
})

test_that("adc() has one coefficient row and one design column per start term", {
  skip_on_cran()
  for (family in c("adc", "emg")) {
    fit <- get_fit(family, TRUE)
    k <- nrow(fit$start)
    expect_equal(nrow(fit$coefficients), k, info = family)
    expect_equal(dim(fit$design_matrix), c(150L, k), info = family)
    expect_equal(nrow(fit$start), 2L, info = family)  # helper data: two peaks
  }
})

test_that("adc() fitted values equal the intercept plus the design matrix rows", {
  skip_on_cran()
  for (family in c("adc", "emg")) {
    for (normalize in c(TRUE, FALSE)) {
      fit <- get_fit(family, normalize)
      expect_equal(fit$fitted.values,
                   fit$intercept + rowSums(fit$design_matrix),
                   info = paste(family, normalize))
    }
  }
})

test_that("adc() start is on the normalized scale and sorted by median", {
  skip_on_cran()
  for (family in c("adc", "emg")) {
    fit <- get_fit(family, TRUE)
    expect_s3_class(fit$start, "data.frame")
    expect_named(fit$start, adc_par_names(family))
    expect_false(is.unsorted(adc_term_median(fit$start, family)))
    expect_equal(rownames(fit$start),
                 as.character(seq_len(nrow(fit$start))))
  }
})

test_that("adc() returns the normalization only when normalize = TRUE", {
  skip_on_cran()
  d <- data_for("adc")
  fit_t <- get_fit("adc", TRUE)
  expect_equal(fit_t$normalization, adc_normalize(d$x, d$y)$scaling)
  expect_named(fit_t$normalization,
               c("x_offset", "x_scale", "y_offset", "y_scale"))
  expect_null(get_fit("adc", FALSE)$normalization)
})

test_that("adc() returns the nls.lm result on the normalized scale", {
  skip_on_cran()
  for (family in c("adc", "emg")) {
    fit <- get_fit(family, TRUE)
    n_par <- length(adc_par_names(family))
    expect_s3_class(fit$nonlinear_fit, "nls.lm")
    expect_length(fit$nonlinear_fit$par, n_par * nrow(fit$start))

    # The solution lies within the solver bounds.
    d <- data_for(family)
    x_n <- adc_normalize(d$x, d$y)$x
    b <- adc_bounds(x_n, nrow(fit$start), family = family,
                    minpeakdistance = 3)
    par <- fit$nonlinear_fit$par
    expect_true(all(par >= b$lower - 1e-10 & par <= b$upper + 1e-10),
                info = family)
  }
})

test_that("adc() sse has start and final entries and the solver does not make it worse", {
  skip_on_cran()
  for (family in c("adc", "emg")) {
    fit <- get_fit(family, TRUE)
    expect_named(fit$sse, c("start", "final"))
    expect_true(all(is.finite(fit$sse)))
    expect_lte(unname(fit$sse["final"]), unname(fit$sse["start"]) + 1e-10)
    expect_equal(unname(fit$sse["final"]),
                 sum(fit$nonlinear_fit$fvec^2))
  }
})

test_that("adc() edf is between 0 and the free-parameter count", {
  skip_on_cran()
  for (family in c("adc", "emg")) {
    fit <- get_fit(family, TRUE)
    n_par <- length(adc_par_names(family))
    max_edf <- (n_par + 1) * nrow(fit$start)  # intercept = FALSE by default
    expect_gt(fit$edf, 0, label = paste(family, "edf"))
    expect_lte(fit$edf, max_edf + 1e-8)
  }
})

test_that("adc() edf increases with the number of terms", {
  skip_on_cran()
  d <- make_adc_data(n = 150)
  fit1 <- adc(d$x, d$y, n_terms = 1)
  fit2 <- get_fit("adc", TRUE)
  expect_lt(fit1$edf, fit2$edf)
})

# Recovery ---------------------------------------------------------------------

test_that("adc() reproduces the noise-free adc helper data", {
  skip_on_cran()
  d <- data_for("adc")
  fit <- get_fit("adc", TRUE)

  expect_lt(max(abs(d$y - fit$fitted.values)), 0.05 * max(d$y))
  r2 <- 1 - sum((d$y - fit$fitted.values)^2) / sum((d$y - mean(d$y))^2)
  expect_gt(r2, 0.99)

  # Parameters are weakly identified, so only the medians are checked, loosely.
  expect_equal(fit$coefficients$xmedian, c(15, 67), tolerance = 0.1)
})

test_that("adc() reproduces the noise-free emg helper data", {
  skip_on_cran()
  d <- data_for("emg")
  fit <- get_fit("emg", TRUE)

  expect_lt(max(abs(d$y - fit$fitted.values)), 0.05 * max(d$y))
  r2 <- 1 - sum((d$y - fit$fitted.values)^2) / sum((d$y - mean(d$y))^2)
  expect_gt(r2, 0.99)
  expect_equal(fit$coefficients$xmedian, c(30, 70), tolerance = 0.1)
})

# Units and round trips --------------------------------------------------------

test_that("adc() coefficients rebuild the fitted values in the original units (round trip)", {
  skip_on_cran()
  for (family in c("adc", "emg")) {
    d <- data_for(family)
    fit <- get_fit(family, TRUE)
    co <- fit$coefficients

    # Evaluate each term from the reported parameters on the original x and
    # scale it to unit trapezoid area, then weight it by `linear_scale`.
    rebuilt <- rep(fit$intercept, length(d$x))
    for (j in seq_len(nrow(co))) {
      col <- if (family == "adc") {
        adc_basis(d$x, median_lag = co$median_lag[j], sdlog = co$sdlog[j],
                  decay_rate = co$decay_rate[j], start = co$start[j])
      } else {
        emg_basis(d$x, xmedian = co$xmedian[j], sd = co$sd[j],
                  decay_rate = co$decay_rate[j])
      }
      rebuilt <- rebuilt + co$linear_scale[j] * col / pracma::trapz(d$x, col)
    }
    expect_equal(rebuilt, fit$fitted.values, tolerance = 1e-6, info = family)
  }
})

test_that("adc() linear_scale is the area of each fitted term over the data grid", {
  skip_on_cran()
  for (family in c("adc", "emg")) {
    d <- data_for(family)
    fit <- get_fit(family, TRUE)
    areas <- apply(fit$design_matrix, 2,
                   function(col) pracma::trapz(d$x, col))
    expect_equal(unname(areas), fit$coefficients$linear_scale,
                 tolerance = 1e-6, info = family)
  }
})

test_that("adc(normalize = FALSE) reports the weights on the supplied scale", {
  skip_on_cran()
  for (family in c("adc", "emg")) {
    d <- data_for(family)
    r <- adc_normalize(d$x, d$y)
    fit <- get_fit(family, FALSE)
    co <- fit$coefficients

    X <- design_matrix(r$x, pars_from_coefficients(co, family),
                       family = family, unit_area = TRUE)
    expect_equal(unname(fit$design_matrix),
                 unname(sweep(X, 2, co$linear_scale, "*")),
                 tolerance = 1e-8, info = family)
  }
})

test_that("adc(normalize = FALSE) on normalized data matches normalize = TRUE after converting back", {
  skip_on_cran()
  for (family in c("adc", "emg")) {
    d <- data_for(family)
    r <- adc_normalize(d$x, d$y)
    fit_f <- get_fit(family, FALSE)
    fit_t <- get_fit(family, TRUE)

    back <- adc_unnormalize(r, y = fit_f$fitted.values)$y
    expect_equal(back, fit_t$fitted.values, tolerance = 1e-8, info = family)
    expect_equal(fit_f$nonlinear_fit$par, fit_t$nonlinear_fit$par,
                 tolerance = 1e-8, info = family)
    expect_equal(fit_f$edf, fit_t$edf, tolerance = 1e-8, info = family)
  }
})

test_that("adc() converts reported parameters like adc_unnormalize()", {
  skip_on_cran()
  for (family in c("adc", "emg")) {
    d <- data_for(family)
    r <- adc_normalize(d$x, d$y)
    fit_t <- get_fit(family, TRUE)
    fit_f <- get_fit(family, FALSE)

    # fit_f's coefficients are on the normalized scale; converting them must
    # give fit_t's coefficients (both are sorted by xmedian, and the sort order
    # is preserved by the monotone conversion).
    n_par <- length(adc_par_names(family))
    conv <- adc_unnormalize(r, pars = pars_from_coefficients(fit_f$coefficients,
                                                              family),
                            family = family,
                            weights = fit_f$coefficients$linear_scale)
    terms <- matrix(conv$pars, ncol = n_par, byrow = TRUE,
                    dimnames = list(NULL, adc_par_names(family)))
    for (nm in adc_par_names(family)) {
      expect_equal(terms[, nm], fit_t$coefficients[[nm]], tolerance = 1e-8,
                   info = paste(family, nm))
    }
    expect_equal(conv$weights, fit_t$coefficients$linear_scale,
                 tolerance = 1e-8, info = family)
  }
})

test_that("adc() gives the same curves, and equivariant parameters, when x is shifted and rescaled", {
  skip_on_cran()
  d <- data_for("adc")
  base <- get_fit("adc", TRUE)
  shift <- 100
  s <- 10
  fit <- adc(d$x * s + shift, d$y, n_terms = 2)

  expect_equal(fit$fitted.values, base$fitted.values, tolerance = 1e-4)

  a <- base$coefficients
  b <- fit$coefficients
  expect_equal(b$start, a$start * s + shift, tolerance = 1e-3)
  expect_equal(b$median_lag, a$median_lag * s, tolerance = 1e-3)
  expect_equal(b$sdlog, a$sdlog, tolerance = 1e-3)
  expect_equal(b$decay_rate, a$decay_rate / s, tolerance = 1e-3)
  expect_equal(b$xmedian, a$xmedian * s + shift, tolerance = 1e-3)
  expect_equal(b$linear_scale, a$linear_scale * s, tolerance = 1e-3)
})

# Arguments --------------------------------------------------------------------

test_that("adc() accepts start (any row order) and ignores n_terms when start is given", {
  skip_on_cran()
  d <- data_for("adc")
  r <- adc_normalize(d$x, d$y)
  st <- adc_start(r$x, r$y, npeaks = 2)
  st_rev <- st[nrow(st):1, ]

  fit <- adc(d$x, d$y, start = st_rev, n_terms = 7)
  base <- get_fit("adc", TRUE)

  expect_equal(fit$coefficients, base$coefficients, tolerance = 1e-8)
  expect_false(is.unsorted(adc_term_median(fit$start, "adc")))
})

test_that("adc() jacobian = 'numeric' reaches a similar sum of squares to 'kaufman'", {
  skip_on_cran()
  d <- data_for("adc")
  r <- adc_normalize(d$x, d$y)
  kaufman <- get_fit("adc", TRUE)
  numeric_fit <- adc(d$x, d$y, n_terms = 2, jacobian = "numeric")

  scale <- sum(r$y^2)
  expect_lt(abs(unname(kaufman$sse["final"]) -
                  unname(numeric_fit$sse["final"])),
            1e-3 * scale)
  expect_lt(max(abs(kaufman$fitted.values - numeric_fit$fitted.values)),
            0.05 * max(d$y))
})

test_that("adc() warns when the solver does not converge", {
  skip_on_cran()
  d <- data_for("adc")
  r <- adc_normalize(d$x, d$y)
  # Poor starting values and a single iteration: convergence is not possible.
  bad_start <- data.frame(start = c(0, 0.4), median_lag = c(0.05, 0.05),
                          sdlog = c(1, 1), decay_rate = c(1, 1))

  res <- collect_warnings(
    adc(r$x, r$y, start = bad_start, normalize = FALSE, maxiter = 1)
  )
  expect_true(any(grepl("did not report convergence", res$warnings)))
  expect_lte(unname(res$value$sse["final"]),
             unname(res$value$sse["start"]) + 1e-10)
})

test_that("adc() passes ... to adc_bounds() and adc_start()", {
  skip_on_cran()
  d <- data_for("adc")
  fit <- adc(d$x, d$y, n_terms = 2, min_sdlog = 0.1, max_sdlog = 0.5)
  # sdlog is dimensionless, so it is on the same scale before and after
  # conversion to the original units.
  expect_true(all(fit$coefficients$sdlog >= 0.1 - 1e-8 &
                    fit$coefficients$sdlog <= 0.5 + 1e-8))
})

test_that("adc(intercept = TRUE) estimates an intercept", {
  skip_on_cran()
  d <- data_for("adc")
  fit <- adc(d$x, d$y + 5, n_terms = 2, intercept = TRUE)
  expect_lt(abs(fit$intercept - 5), 0.5)
  expect_equal(fit$fitted.values, fit$intercept + rowSums(fit$design_matrix))

  # The default has no intercept.
  expect_equal(get_fit("adc", TRUE)$intercept, 0)
})

# Validation (all raised before the solver runs) -------------------------------

test_that("adc() requires either start or n_terms", {
  d <- make_adc_data(n = 60)
  expect_error(adc(d$x, d$y), "Supply either `start` or `n_terms`")
})

test_that("adc() validates x and y", {
  expect_error(adc(c(0.1, 0.1, 0.2), c(1, 2, 3), n_terms = 1),
               "strictly increasing")
  expect_error(adc(c(0.1, 0.2, 0.3), c(1, 2), n_terms = 1), "same length")
  expect_error(adc(c(0.1, 0.2, 0.3), c(1, NA, 3), n_terms = 1), "finite")
  expect_error(adc(1:10, rep(0, 10), n_terms = 1),
               "area under `y` must be positive")
  # Also with normalize = FALSE
  expect_error(adc(c(3, 2, 1), c(1, 2, 3), n_terms = 1, normalize = FALSE),
               "strictly increasing")
  expect_error(adc(1:3, c(1, 2), n_terms = 1, normalize = FALSE),
               "same length")
})

test_that("adc() validates normalize, family and jacobian", {
  d <- make_adc_data(n = 60)
  expect_error(adc(d$x, d$y, n_terms = 1, normalize = "yes"), "`normalize`")
  expect_error(adc(d$x, d$y, n_terms = 1, normalize = NA), "`normalize`")
  expect_error(adc(d$x, d$y, n_terms = 1, family = "rbf"), "should be one of")
  expect_error(adc(d$x, d$y, n_terms = 1, jacobian = "analytic"),
               "should be one of")
})

test_that("adc() validates maxiter", {
  d <- make_adc_data(n = 60)
  expect_error(adc(d$x, d$y, n_terms = 1, maxiter = 0), "`maxiter`")
  expect_error(adc(d$x, d$y, n_terms = 1, maxiter = -5), "`maxiter`")
  expect_error(adc(d$x, d$y, n_terms = 1, maxiter = NA), "`maxiter`")
  expect_error(adc(d$x, d$y, n_terms = 1, maxiter = c(10, 20)), "`maxiter`")
  expect_error(adc(d$x, d$y, n_terms = 1, maxiter = 2.5),
               "`maxiter` must be a positive whole number")
})

test_that("adc() validates minpeakdistance, alpha, intercept and nonnegative", {
  d <- make_adc_data(n = 60)
  expect_error(adc(d$x, d$y, n_terms = 1, minpeakdistance = 0),
               "`minpeakdistance`")
  expect_error(adc(d$x, d$y, n_terms = 1, minpeakdistance = 1.5),
               "whole number")
  expect_error(adc(d$x, d$y, n_terms = 1, minpeakdistance = 60),
               "less than length")

  expect_error(adc(d$x, d$y, n_terms = 1, alpha = 0), "`alpha`")
  expect_error(adc(d$x, d$y, n_terms = 1, alpha = -0.1), "`alpha`")
  expect_error(adc(d$x, d$y, n_terms = 1, alpha = NA), "`alpha`")
  expect_error(adc(d$x, d$y, n_terms = 1, alpha = c(0.1, 0.2)), "`alpha`")

  expect_error(adc(d$x, d$y, n_terms = 1, intercept = "yes"), "`intercept`")
  expect_error(adc(d$x, d$y, n_terms = 1, intercept = NA), "`intercept`")
  expect_error(adc(d$x, d$y, n_terms = 1, nonnegative = "no"),
               "`nonnegative`")
  expect_error(adc(d$x, d$y, n_terms = 1, nonnegative = NA), "`nonnegative`")
})

test_that("adc() validates start", {
  d <- make_adc_data(n = 60)
  good <- data.frame(start = 0.1, median_lag = 0.2, sdlog = 0.3,
                     decay_rate = 2)

  missing_col <- good
  missing_col$sdlog <- NULL
  expect_error(adc(d$x, d$y, start = missing_col), "`sdlog`")

  old_style <- good
  names(old_style)[names(old_style) == "sdlog"] <- "accumulation_rate"
  expect_error(adc(d$x, d$y, start = old_style), "`sdlog`")

  bad_value <- good
  bad_value$sdlog <- -1
  expect_error(adc(d$x, d$y, start = bad_value), "`sdlog` in `start`")

  expect_error(adc(d$x, d$y, start = c(0.1, 0.2, 0.3, 2)),
               "data frame or list")

  # An adc start is not valid for the emg family.
  expect_error(adc(d$x, d$y, start = good, family = "emg"),
               "`xmedian`")
})

test_that("adc() errors when there are too many terms for the data length", {
  x <- seq(0, 1, length.out = 20)
  y <- rep(1, 20)
  five <- data.frame(start = rep(0.1, 5), median_lag = rep(0.2, 5),
                     sdlog = rep(0.3, 5), decay_rate = rep(2, 5))
  expect_error(adc(x, y, start = five), "Too many terms")
  expect_error(adc(x, y, start = five), "at least 5 values per term")

  emg_six <- data.frame(xmedian = rep(0.5, 6), sd = rep(0.1, 6),
                        decay_rate = rep(2, 6))
  expect_error(adc(x, y, start = emg_six, family = "emg"),
               "at least 4 values per term")
})

test_that("adc() rejects arguments from the old interface", {
  d <- make_adc_data(n = 60)
  expect_error(adc(d$x, d$y, n_terms = 1, accumulation_rate = 2),
               "unused argument")
  expect_error(adc(d$x, d$y, n_terms = 1, xmedian_estimates = 0.3),
               "unused argument")
  expect_error(adc(d$x, d$y, n_terms = 1, initial_unit = 0.2),
               "unused argument")
  expect_error(adc(d$x, d$y, n_terms = 1, ratebounds = c(1, 100)),
               "unused argument")
})

# Internal: adc_term_median() --------------------------------------------------

test_that("adc_term_median() is start + median_lag for adc and xmedian for emg", {
  terms <- data.frame(start = c(5, 55), median_lag = c(10, 12),
                      sdlog = c(0.3, 0.3), decay_rate = c(0.1, 0.1))
  expect_equal(adc_term_median(terms, "adc"), c(15, 67))

  terms_e <- data.frame(xmedian = c(30, 70), sd = c(4, 5),
                        decay_rate = c(0.1, 0.1))
  expect_equal(adc_term_median(terms_e, "emg"), c(30, 70))
})

test_that("adc_term_median() returns one value per row", {
  terms <- data.frame(start = 5, median_lag = 10, sdlog = 0.3,
                      decay_rate = 0.1)
  expect_length(adc_term_median(terms, "adc"), 1)
})

# Internal: adc_kaufman_jacobian() ---------------------------------------------

jac_setup <- function() {
  x <- seq(0, 1, length.out = 100)
  pars <- c(0.1, 0.15, 0.3, 4, 0.5, 0.15, 0.3, 4)
  X <- design_matrix(x, pars)
  y <- drop(X %*% c(2, 1))
  list(x = x, y = y, pars = pars, X = X,
       bounds = adc_bounds(x, 2L, family = "adc"))
}

call_jac <- function(s, pars = s$pars, y = s$y, intercept = FALSE,
                     family = "adc", bounds = s$bounds) {
  adc_kaufman_jacobian(
    pars, s$x, y, family = family, alpha = 0.01, intercept = intercept,
    nonnegative = TRUE, lower = bounds$lower, upper = bounds$upper
  )
}

test_that("adc_kaufman_jacobian() has dimension n x length(pars)", {
  s <- jac_setup()
  jac <- call_jac(s)
  expect_true(is.matrix(jac))
  expect_equal(dim(jac), c(length(s$x), length(s$pars)))
  expect_true(all(is.finite(jac)))
  expect_true(any(jac != 0))
})

test_that("adc_kaufman_jacobian() has zero columns for zero-weight terms", {
  s <- jac_setup()
  # Second term starts far beyond the grid: zero area, so zero weight.
  pars <- c(s$pars[1:4], 5, 0.15, 0.3, 4)
  y <- drop(s$X[, 1] * 2)
  jac <- call_jac(s, pars = pars, y = y)

  expect_equal(dim(jac), c(length(s$x), 8L))
  expect_true(all(jac[, 5:8] == 0))
  expect_true(any(jac[, 1:4] != 0))
})

test_that("adc_kaufman_jacobian() is all zero when every weight is zero", {
  s <- jac_setup()
  jac <- call_jac(s, y = rep(0, length(s$x)))
  expect_true(all(jac == 0))
  expect_equal(dim(jac), c(length(s$x), length(s$pars)))
})

test_that("adc_kaufman_jacobian() columns are orthogonal to the active design columns", {
  s <- jac_setup()
  jac <- call_jac(s)
  expect_lt(max(abs(crossprod(s$X, jac))), 1e-6)
})

test_that("adc_kaufman_jacobian() with an intercept is also orthogonal to a constant", {
  s <- jac_setup()
  jac <- call_jac(s, y = s$y + 1, intercept = TRUE)
  expect_lt(max(abs(colSums(jac))), 1e-6)
})

test_that("adc_kaufman_jacobian() works for the emg family", {
  x <- seq(0, 1, length.out = 100)
  pars <- c(0.3, 0.05, 4, 0.7, 0.05, 4)
  X <- design_matrix(x, pars, family = "emg")
  y <- drop(X %*% c(2, 1))
  b <- adc_bounds(x, 2L, family = "emg")

  jac <- adc_kaufman_jacobian(
    pars, x, y, family = "emg", alpha = 0.01, intercept = FALSE,
    nonnegative = TRUE, lower = b$lower, upper = b$upper
  )
  expect_equal(dim(jac), c(100L, 6L))
  expect_true(any(jac != 0))
  expect_lt(max(abs(crossprod(X, jac))), 1e-6)
})

# Internal: adc_edf() ----------------------------------------------------------

test_that("adc_edf() is positive and at most one more than the parameter count per term", {
  s <- jac_setup()
  edf <- adc_edf(s$x, s$pars, s$X, c(2, 1), s$bounds, family = "adc",
                 alpha = 0.01, intercept = FALSE)
  expect_gt(edf, 2)
  expect_lte(edf, 10 + 1e-8)

  edf_i <- adc_edf(s$x, s$pars, s$X, c(2, 1), s$bounds, family = "adc",
                   alpha = 0.01, intercept = TRUE)
  expect_lte(edf_i, 11 + 1e-8)
})

test_that("adc_edf() ignores a zero-weight term", {
  s <- jac_setup()
  one <- adc_edf(s$x, s$pars, s$X, c(2, 0), s$bounds, family = "adc",
                 alpha = 0.01, intercept = FALSE)
  expect_gt(one, 0)
  expect_lte(one, 5 + 1e-8)

  both <- adc_edf(s$x, s$pars, s$X, c(2, 1), s$bounds, family = "adc",
                  alpha = 0.01, intercept = FALSE)
  expect_lt(one, both)
})

test_that("adc_edf() does not count a parameter that sits on a bound", {
  s <- jac_setup()
  pars_b <- s$pars
  pars_b[3] <- s$bounds$lower[3]   # sdlog of term 1 on its lower bound
  X_b <- suppressWarnings(design_matrix(s$x, pars_b))
  edf <- adc_edf(s$x, pars_b, X_b, c(2, 1), s$bounds, family = "adc",
                 alpha = 0.01, intercept = FALSE)
  expect_lte(edf, 9 + 1e-8)
})

test_that("adc_edf() is 0 for an all-zero-weight fit without an intercept", {
  s <- jac_setup()
  expect_equal(
    adc_edf(s$x, s$pars, s$X, c(0, 0), s$bounds, family = "adc",
            alpha = 0.01, intercept = FALSE),
    0
  )
})

test_that("adc_edf() is 1 for an all-zero-weight fit with an intercept", {
  s <- jac_setup()
  expect_equal(
    adc_edf(s$x, s$pars, s$X, c(0, 0), s$bounds, family = "adc",
            alpha = 0.01, intercept = TRUE),
    1
  )
})

test_that("adc_edf() works for the emg family", {
  x <- seq(0, 1, length.out = 100)
  pars <- c(0.3, 0.05, 4, 0.7, 0.05, 4)
  X <- design_matrix(x, pars, family = "emg")
  b <- adc_bounds(x, 2L, family = "emg")

  edf <- adc_edf(x, pars, X, c(2, 1), b, family = "emg", alpha = 0.01,
                 intercept = FALSE)
  expect_gt(edf, 2)
  expect_lte(edf, 8 + 1e-8)
})

test_that("adc_edf() grows as alpha shrinks", {
  s <- jac_setup()
  tight <- adc_edf(s$x, s$pars, s$X, c(2, 1), s$bounds, family = "adc",
                   alpha = 1e-8, intercept = FALSE)
  loose <- adc_edf(s$x, s$pars, s$X, c(2, 1), s$bounds, family = "adc",
                   alpha = 100, intercept = FALSE)
  expect_gte(tight, loose)
})