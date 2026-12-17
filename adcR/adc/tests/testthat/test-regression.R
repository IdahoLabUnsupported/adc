# Tests for regression.R: ridge() and varpro().
# Expected values are derived from the code (not from a run).
#
# This replaces test-ridge.R and test-varpro.R. Changes from the old tests:
#   * the "constant columns" warning is now "All-zero columns" when
#     intercept = FALSE (a constant nonzero column is then a valid regressor);
#   * varpro() is tested with the new parameterization and both families
#     (the accumulation/decay/p arguments no longer exist);
#   * x validation in varpro() now comes from design_matrix(), and y
#     validation from ridge().

# Helpers ----------------------------------------------------------------------

make_ridge_data <- function() {
  set.seed(1)
  X <- matrix(runif(200), ncol = 2)
  y <- as.numeric(X %*% c(1, 2)) + rnorm(100, sd = 0.01)
  list(X = X, y = y)
}

closed_form_ridge <- function(X, y, alpha) {
  as.numeric(solve(crossprod(X) + alpha * diag(ncol(X)), crossprod(X, y)))
}

# True nonlinear parameters of make_adc_data() and make_emg_data().
true_adc_pars <- c(5, 10, 0.35, 0.1, 55, 12, 0.3, 0.12)
true_emg_pars <- c(30, 4, 0.10, 70, 5, 0.12)

# Deliberately wrong parameters, so the residual is not trivially zero.
off_adc_pars <- c(6, 9, 0.40, 0.09, 54, 13, 0.28, 0.13)

# ridge() ----------------------------------------------------------------------

test_that("ridge() returns an intercept and one coefficient per column", {
  d <- make_ridge_data()
  fit <- ridge(d$y, d$X)
  expect_named(fit, c("intercept", "coefficients"))
  expect_length(fit$intercept, 1)
  expect_length(fit$coefficients, ncol(d$X))
  expect_type(fit$coefficients, "double")
})

test_that("ridge() defaults are alpha = 0.01, intercept = TRUE, nonnegative = TRUE", {
  d <- make_ridge_data()
  expect_equal(
    ridge(d$y, d$X),
    ridge(d$y, d$X, alpha = 0.01, intercept = TRUE, nonnegative = TRUE)
  )
})

test_that("ridge() without intercept or constraint matches the closed-form solution", {
  d <- make_ridge_data()
  alpha <- 0.05
  fit <- ridge(d$y, d$X, alpha = alpha, intercept = FALSE,
               nonnegative = FALSE)
  expect_equal(fit$coefficients, closed_form_ridge(d$X, d$y, alpha),
               tolerance = 1e-6)
})

test_that("ridge() with intercept matches the closed-form centered solution", {
  d <- make_ridge_data()
  alpha <- 0.05
  Xc <- sweep(d$X, 2, colMeans(d$X))
  beta <- closed_form_ridge(Xc, d$y - mean(d$y), alpha)
  b0 <- mean(d$y) - sum(colMeans(d$X) * beta)

  fit <- ridge(d$y, d$X, alpha = alpha, intercept = TRUE, nonnegative = FALSE)
  expect_equal(fit$coefficients, beta, tolerance = 1e-6)
  expect_equal(fit$intercept, b0, tolerance = 1e-6)
})

test_that("ridge() returns an intercept of exactly 0 when intercept = FALSE", {
  d <- make_ridge_data()
  expect_identical(ridge(d$y, d$X, intercept = FALSE)$intercept, 0)
  expect_identical(
    ridge(d$y, d$X, intercept = FALSE, nonnegative = FALSE)$intercept, 0
  )
})

test_that("ridge() recovers known coefficients and intercept for a tiny penalty", {
  d <- make_ridge_data()
  y <- as.numeric(d$X %*% c(1, 2))
  fit <- ridge(y, d$X, alpha = 1e-10, intercept = FALSE)
  expect_equal(fit$coefficients, c(1, 2), tolerance = 1e-4)

  fit_int <- ridge(y + 5, d$X, alpha = 1e-10, intercept = TRUE)
  expect_equal(fit_int$intercept, 5, tolerance = 1e-4)
  expect_equal(fit_int$coefficients, c(1, 2), tolerance = 1e-4)
})

test_that("ridge() shifting y moves only the intercept", {
  d <- make_ridge_data()
  for (nn in c(TRUE, FALSE)) {
    base <- ridge(d$y, d$X, nonnegative = nn)
    shifted <- ridge(d$y + 7, d$X, nonnegative = nn)
    expect_equal(shifted$intercept, base$intercept + 7, tolerance = 1e-6)
    expect_equal(shifted$coefficients, base$coefficients, tolerance = 1e-6)
  }
})

test_that("ridge() rescaling y rescales the weights by the same factor", {
  d <- make_ridge_data()
  for (nn in c(TRUE, FALSE)) {
    base <- ridge(d$y, d$X, nonnegative = nn)
    scaled <- ridge(10 * d$y, d$X, nonnegative = nn)
    expect_equal(scaled$intercept, 10 * base$intercept, tolerance = 1e-6)
    expect_equal(scaled$coefficients, 10 * base$coefficients,
                 tolerance = 1e-6)
  }
})

test_that("ridge(nonnegative = TRUE) returns non-negative coefficients", {
  d <- make_ridge_data()
  y <- as.numeric(d$X %*% c(1, -2))

  unconstrained <- ridge(y, d$X, intercept = FALSE, nonnegative = FALSE)
  expect_true(any(unconstrained$coefficients < 0))

  constrained <- ridge(y, d$X, intercept = FALSE, nonnegative = TRUE)
  expect_true(all(constrained$coefficients >= 0))
})

test_that("ridge() nonnegative solution equals the unconstrained one when that is already non-negative", {
  d <- make_ridge_data()
  nn <- ridge(d$y, d$X, intercept = FALSE, nonnegative = TRUE)
  free <- ridge(d$y, d$X, intercept = FALSE, nonnegative = FALSE)
  expect_equal(nn$coefficients, free$coefficients, tolerance = 1e-6)
})

test_that("a larger alpha shrinks the coefficients", {
  d <- make_ridge_data()
  small <- ridge(d$y, d$X, alpha = 1e-6, intercept = FALSE,
                 nonnegative = FALSE)
  large <- ridge(d$y, d$X, alpha = 50, intercept = FALSE,
                 nonnegative = FALSE)
  expect_lt(sum(large$coefficients^2), sum(small$coefficients^2))

  small_i <- ridge(d$y, d$X, alpha = 1e-6, intercept = TRUE)
  large_i <- ridge(d$y, d$X, alpha = 50, intercept = TRUE)
  expect_lt(sum(large_i$coefficients^2), sum(small_i$coefficients^2))
})

test_that("ridge() handles collinear columns without error", {
  d <- make_ridge_data()
  X <- cbind(d$X, d$X[, 1])  # exact duplicate of column 1
  for (nn in c(TRUE, FALSE)) {
    fit <- ridge(d$y, X, nonnegative = nn)
    expect_true(all(is.finite(fit$coefficients)))
    expect_length(fit$coefficients, 3)
  }
})

test_that("ridge() works with a single column", {
  d <- make_ridge_data()
  fit <- ridge(d$y, d$X[, 1, drop = FALSE])
  expect_length(fit$coefficients, 1)
  expect_true(is.finite(fit$intercept))
})

# Dropped columns --------------------------------------------------------------

test_that("ridge() without an intercept drops all-zero columns with a warning", {
  d <- make_ridge_data()
  X3 <- cbind(d$X, 0)
  expect_warning(
    fit <- ridge(d$y, X3, intercept = FALSE, nonnegative = FALSE),
    "All-zero columns 3 in `X` were dropped"
  )
  expect_length(fit$coefficients, 3)
  expect_equal(fit$coefficients[3], 0)

  reference <- ridge(d$y, d$X, intercept = FALSE, nonnegative = FALSE)
  expect_equal(fit$coefficients[1:2], reference$coefficients)
})

test_that("ridge() without an intercept keeps a constant nonzero column", {
  d <- make_ridge_data()
  y <- as.numeric(d$X %*% c(1, 2)) + 3
  X3 <- cbind(d$X, 1)

  expect_no_warning(
    fit <- ridge(y, X3, alpha = 1e-10, intercept = FALSE,
                 nonnegative = FALSE)
  )
  expect_equal(fit$coefficients, c(1, 2, 3), tolerance = 1e-4)
})

test_that("ridge() with an intercept drops constant columns with a warning", {
  d <- make_ridge_data()
  X3 <- cbind(d$X, 1)
  expect_warning(
    fit <- ridge(d$y, X3, intercept = TRUE, nonnegative = FALSE),
    "Constant columns 3 in `X` were dropped"
  )
  expect_equal(fit$coefficients[3], 0)

  reference <- ridge(d$y, d$X, intercept = TRUE, nonnegative = FALSE)
  expect_equal(fit$coefficients[1:2], reference$coefficients)
  expect_equal(fit$intercept, reference$intercept)
})

test_that("ridge() with an intercept also drops all-zero columns", {
  d <- make_ridge_data()
  expect_warning(
    fit <- ridge(d$y, cbind(0, d$X, 0), intercept = TRUE),
    "Constant columns 1, 4"
  )
  expect_equal(fit$coefficients[c(1, 4)], c(0, 0))
})

test_that("ridge() returns zero coefficients when every column is dropped", {
  set.seed(2)
  y <- rnorm(10)

  expect_warning(
    fit <- ridge(y, matrix(0, 10, 2), intercept = FALSE),
    "All-zero columns 1, 2"
  )
  expect_equal(fit$coefficients, c(0, 0))
  expect_identical(fit$intercept, 0)

  expect_warning(
    fit <- ridge(y, matrix(1, 10, 2), intercept = TRUE),
    "Constant columns 1, 2"
  )
  expect_equal(fit$coefficients, c(0, 0))
  expect_equal(fit$intercept, mean(y))
})

# ridge() validation -----------------------------------------------------------

test_that("ridge() validates alpha, intercept, and nonnegative", {
  d <- make_ridge_data()
  expect_error(ridge(d$y, d$X, alpha = 0), "`alpha`")
  expect_error(ridge(d$y, d$X, alpha = -1), "`alpha`")
  expect_error(ridge(d$y, d$X, alpha = NA), "`alpha`")
  expect_error(ridge(d$y, d$X, alpha = c(0.1, 0.2)), "`alpha`")
  expect_error(ridge(d$y, d$X, alpha = "a"), "`alpha`")
  expect_error(ridge(d$y, d$X, intercept = "yes"), "`intercept`")
  expect_error(ridge(d$y, d$X, intercept = NA), "`intercept`")
  expect_error(ridge(d$y, d$X, nonnegative = NA), "`nonnegative`")
  expect_error(ridge(d$y, d$X, nonnegative = 1), "`nonnegative`")
})

test_that("ridge() validates X", {
  d <- make_ridge_data()
  msg <- "`X` must be a finite numeric matrix"
  expect_error(ridge(d$y, as.numeric(d$X[, 1])), msg)
  expect_error(ridge(d$y, as.data.frame(d$X)), msg)
  expect_error(ridge(d$y, matrix("a", 100, 2)), msg)
  expect_error(ridge(d$y, matrix(numeric(0), 100, 0)), msg)

  X_na <- d$X
  X_na[1, 1] <- NA
  expect_error(ridge(d$y, X_na), msg)

  X_inf <- d$X
  X_inf[2, 2] <- Inf
  expect_error(ridge(d$y, X_inf), msg)
})

test_that("ridge() validates y", {
  d <- make_ridge_data()
  msg <- "`y` must be a finite numeric vector"
  expect_error(ridge(d$y[-1], d$X), msg)
  expect_error(ridge("a", d$X), msg)
  expect_error(ridge(matrix(d$y, ncol = 1), d$X), msg)

  y_na <- d$y
  y_na[1] <- NA
  expect_error(ridge(y_na, d$X), msg)

  y_inf <- d$y
  y_inf[1] <- Inf
  expect_error(ridge(y_inf, d$X), msg)
})

test_that("ridge() checks X before y", {
  expect_error(ridge("a", 1:3), "`X` must be a finite numeric matrix")
})

# varpro() ---------------------------------------------------------------------

test_that("varpro() returns a numeric vector the same length as y", {
  d <- make_adc_data(n = 120)
  result <- varpro(true_adc_pars, d$x, d$y)
  expect_type(result, "double")
  expect_length(result, length(d$y))
  expect_null(dim(result))
  expect_true(all(is.finite(result)))
})

test_that("varpro() residual is near zero at the true adc parameters", {
  d <- make_adc_data()
  result <- varpro(true_adc_pars, d$x, d$y, alpha = 1e-10)
  expect_lt(sqrt(mean(result^2)), 1e-6)
})

test_that("varpro() residual is near zero at the true emg parameters", {
  d <- make_emg_data()
  result <- varpro(true_emg_pars, d$x, d$y, family = "emg", alpha = 1e-10)
  expect_lt(sqrt(mean(result^2)), 1e-6)
})

test_that("varpro() residual is larger at wrong parameters than at the true ones", {
  d <- make_adc_data()
  good <- sum(varpro(true_adc_pars, d$x, d$y, alpha = 1e-10)^2)
  bad <- sum(varpro(off_adc_pars, d$x, d$y, alpha = 1e-10)^2)
  expect_lt(good, bad)
})

test_that("varpro() matches a directly computed ridge residual (no intercept, unconstrained)", {
  d <- make_adc_data()
  X <- design_matrix(d$x, off_adc_pars)
  alpha <- 0.05
  beta <- closed_form_ridge(X, d$y, alpha)
  expected <- as.numeric(d$y - X %*% beta)

  result <- varpro(off_adc_pars, d$x, d$y, alpha = alpha,
                   intercept = FALSE, nonnegative = FALSE)
  expect_equal(result, expected, tolerance = 1e-6)
})

test_that("varpro() matches a directly computed ridge residual (with intercept, unconstrained)", {
  d <- make_adc_data()
  y <- d$y + 1
  X <- design_matrix(d$x, off_adc_pars)
  alpha <- 0.05
  Xc <- sweep(X, 2, colMeans(X))
  beta <- closed_form_ridge(Xc, y - mean(y), alpha)
  b0 <- mean(y) - sum(colMeans(X) * beta)
  expected <- as.numeric(y - b0 - X %*% beta)

  result <- varpro(off_adc_pars, d$x, y, alpha = alpha,
                   intercept = TRUE, nonnegative = FALSE)
  expect_equal(result, expected, tolerance = 1e-6)
})

test_that("varpro() residual equals y - intercept - X %*% coefficients from ridge()", {
  d <- make_adc_data()
  X <- design_matrix(d$x, off_adc_pars)
  fit <- ridge(d$y, X, alpha = 0.01, intercept = TRUE, nonnegative = TRUE)

  expect_equal(
    varpro(off_adc_pars, d$x, d$y),
    as.numeric(d$y - fit$intercept - X %*% fit$coefficients)
  )
})

test_that("varpro() passes family and unit_area through to design_matrix()", {
  d <- make_emg_data()
  pars <- c(31, 4.5, 0.09, 69, 5.5, 0.13)

  for (ua in c(TRUE, FALSE)) {
    X <- design_matrix(d$x, pars, family = "emg", unit_area = ua)
    fit <- ridge(d$y, X)
    expect_equal(
      varpro(pars, d$x, d$y, family = "emg", unit_area = ua),
      as.numeric(d$y - fit$intercept - X %*% fit$coefficients),
      info = paste("unit_area =", ua)
    )
  }
})

test_that("varpro() defaults are adc, unit_area = TRUE, alpha = 0.01, intercept = TRUE, nonnegative = TRUE", {
  d <- make_adc_data(n = 120)
  expect_equal(
    varpro(off_adc_pars, d$x, d$y),
    varpro(off_adc_pars, d$x, d$y, family = "adc", unit_area = TRUE,
           alpha = 0.01, intercept = TRUE, nonnegative = TRUE)
  )
})

test_that("varpro() does not error when pars produce near-duplicate (collinear) columns", {
  d <- make_adc_data(n = 120)
  pars <- c(5, 10, 0.35, 0.1, 5, 10, 0.35, 0.1 + 1e-7)

  expect_no_error(result <- varpro(pars, d$x, d$y))
  expect_true(all(is.finite(result)))
})

test_that("varpro() gives a zero-area term a weight of 0", {
  d <- make_adc_data(n = 120)
  one <- true_adc_pars[1:4]
  pars <- c(one, 500, 10, 0.3, 0.1)  # second term starts beyond the grid

  # design_matrix() warns about the zero-area term, and ridge() then drops
  # the resulting constant column.
  expect_warning(
    expect_warning(result <- varpro(pars, d$x, d$y), "zero area"),
    "Constant columns 2"
  )
  expect_true(all(is.finite(result)))
  expect_equal(result, varpro(one, d$x, d$y), tolerance = 1e-8)
})

test_that("increasing alpha does not decrease the residual sum of squares", {
  set.seed(1)
  d <- make_adc_data(n = 120)
  y <- d$y + rnorm(length(d$y), sd = 0.01)

  rss_small <- sum(varpro(true_adc_pars, d$x, y, alpha = 1e-6)^2)
  rss_large <- sum(varpro(true_adc_pars, d$x, y, alpha = 10)^2)
  expect_gte(rss_large, rss_small)
})

# varpro() validation ----------------------------------------------------------

test_that("varpro() errors on an invalid family before anything else", {
  d <- make_adc_data(n = 50)
  expect_error(varpro(true_adc_pars, d$x, d$y, family = "rbf"),
               "should be one of")
})

test_that("varpro() delegates x and pars validation to design_matrix()", {
  d <- make_adc_data(n = 50)
  p <- true_adc_pars[1:4]

  expect_error(varpro(p, c(0.1, 0.1, 0.2), c(1, 2, 3)),
               "strictly increasing numeric vector")
  expect_error(varpro(p, c(3, 2, 1), c(1, 2, 3)),
               "strictly increasing numeric vector")
  expect_error(varpro(p[1:3], d$x, d$y), "multiple of 4")
  expect_error(varpro(c(30, 5), d$x, d$y, family = "emg"), "multiple of 3")
  expect_error(varpro(c(5, 10, -0.3, 0.1), d$x, d$y),
               "`sdlog` must be positive")
  expect_error(varpro(c(30, -5, 0.1), d$x, d$y, family = "emg"),
               "`sd` must be positive")
  expect_error(varpro(p, d$x, d$y, unit_area = "yes"),
               "`unit_area` must be TRUE or FALSE")
})

test_that("varpro() delegates y validation to ridge()", {
  d <- make_adc_data(n = 50)
  p <- true_adc_pars[1:4]
  msg <- "`y` must be a finite numeric vector"

  expect_error(varpro(p, d$x, d$y[-1]), msg)
  expect_error(varpro(p, d$x, "a"), msg)

  y_na <- d$y
  y_na[3] <- NA
  expect_error(varpro(p, d$x, y_na), msg)
})

test_that("varpro() delegates alpha, intercept, and nonnegative validation to ridge()", {
  d <- make_adc_data(n = 50)
  p <- true_adc_pars[1:4]

  expect_error(varpro(p, d$x, d$y, alpha = -1), "`alpha`")
  expect_error(varpro(p, d$x, d$y, alpha = 0), "`alpha`")
  expect_error(varpro(p, d$x, d$y, alpha = NA), "`alpha`")
  expect_error(varpro(p, d$x, d$y, intercept = "yes"), "`intercept`")
  expect_error(varpro(p, d$x, d$y, nonnegative = NA), "`nonnegative`")
})

test_that("varpro() rejects the removed accumulation arguments", {
  d <- make_adc_data(n = 50)
  p <- true_adc_pars[1:4]
  expect_error(varpro(p, d$x, d$y, accumulation_rate = 2), "unused argument")
  expect_error(varpro(p, d$x, d$y, accumulation = "normal"),
               "unused argument")
})