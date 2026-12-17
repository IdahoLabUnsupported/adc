# Copyright 2026, Battelle Energy Alliance, LLC. All Rights Reserved.

#' Ridge Regression for ADC Weights
#'
#' Solves for the weights of the columns of `X`, with an optional unpenalized
#' intercept and an optional non-negativity constraint:
#' minimize `sum((y - b0 - X %*% beta)^2) + alpha * sum(beta^2)`.
#'
#' Copyright 2026, Battelle Energy Alliance, LLC. All Rights Reserved.
#'
#' @param y A finite numeric vector with `nrow(X)` values.
#' @param X A finite numeric matrix with at least one column, without a column
#'   of ones.
#' @param alpha Ridge penalty (positive). Default `0.01`.
#' @param intercept Fit an unpenalized intercept? Default `TRUE`.
#' @param nonnegative Constrain `beta >= 0`? Default `TRUE`.
#'
#' @return A list with `intercept` (`0` if `intercept = FALSE`) and
#' `coefficients`, one per column of `X`.
#'
#' @details
#' The penalty is added to the raw sum of squares. For a fixed `alpha` its
#' influence therefore weakens as the number of rows grows, and it depends on
#' the scale of the columns of `X`. It does not depend on the scale of `y`:
#' rescaling `y` rescales the weights by the same factor.
#'
#' Columns that carry no information are dropped with a warning and given a
#' coefficient of 0. With an intercept these are the constant columns
#' (including the zero columns from a degenerate term); without one, only the
#' all-zero columns.
#'
#' The solve uses the augmented system `rbind(X, sqrt(alpha) * I)`, solved by
#' `nnls::nnls()` or a QR decomposition, rather than the normal equations.
#'
#' @examples
#' set.seed(1)
#' X <- matrix(runif(200), ncol = 2)
#' y <- as.numeric(X %*% c(1, 2)) + rnorm(100, sd = 0.01)
#' ridge(y, X, alpha = 0.01, intercept = FALSE)
#'
#' @export
ridge <- function(y, X, alpha = 0.01, intercept = TRUE, nonnegative = TRUE) {
  check_scalar(alpha, "alpha")
  check_flag(intercept, "intercept")
  check_flag(nonnegative, "nonnegative")
  if (!is.matrix(X) || !is.numeric(X) || ncol(X) == 0 ||
        any(!is.finite(X))) {
    stop(
      "`X` must be a finite numeric matrix with at least one column.",
      call. = FALSE
    )
  }
  if (!is.numeric(y) || !is.null(dim(y)) || any(!is.finite(y)) ||
        length(y) != nrow(X)) {
    stop(
      "`y` must be a finite numeric vector with length `nrow(X)`.",
      call. = FALSE
    )
  }

  # A constant column is collinear with the intercept. Without an intercept
  # it is a valid regressor, and only an all-zero column is uninformative.
  if (intercept) {
    keep <- apply(X, 2, function(column) max(column) > min(column))
    dropped <- "Constant"
  } else {
    keep <- colSums(X != 0) > 0
    dropped <- "All-zero"
  }
  if (!all(keep)) {
    warning(
      dropped, " columns ", paste(which(!keep), collapse = ", "),
      " in `X` were dropped; their coefficients are set to 0."
    )
  }
  X_fit <- X[, keep, drop = FALSE]
  n_fit <- ncol(X_fit)

  if (intercept) {
    x_mean <- colMeans(X_fit)
    y_mean <- mean(y)
    X_fit <- sweep(X_fit, 2, x_mean)
    y <- y - y_mean
  }

  coefficients <- numeric(ncol(X))
  if (n_fit > 0) {
    X_ext <- rbind(X_fit, sqrt(alpha) * diag(n_fit))
    y_ext <- c(y, numeric(n_fit))
    if (nonnegative) {
      solution <- nnls::nnls(X_ext, y_ext)
      if (solution$mode != 1) {
        stop(
          "`nnls` did not converge (mode ", solution$mode, ").",
          call. = FALSE
        )
      }
      coefficients[keep] <- solution$x
    } else {
      solution <- qr.coef(qr(X_ext, tol = 1e-12), y_ext)
      solution[is.na(solution)] <- 0
      coefficients[keep] <- solution
    }
  }

  intercept_value <- 0
  if (intercept) {
    intercept_value <- y_mean - sum(x_mean * coefficients[keep])
  }

  list(intercept = intercept_value, coefficients = coefficients)
}

#' Variable Projection Residual for ADC Fitting
#'
#' For fixed nonlinear parameters, builds the design matrix, solves for the
#' linear weights with [ridge()], and returns the residuals
#' `y - b0 - X %*% beta`. Use it as the objective of a nonlinear least squares
#' solver over `pars`.
#'
#' Copyright 2026, Battelle Energy Alliance, LLC. All Rights Reserved.
#'
#' @param pars A numeric vector of the nonlinear parameters, stacked term by
#'   term as described in [design_matrix()] and ordered as in [adc_bounds()].
#' @param x A numeric vector of at least two finite, strictly increasing grid
#'   points, in physical units.
#' @param y A numeric vector of responses, the same length as `x`.
#' @param family Either `"adc"` (lognormal accumulation, the default) or
#'   `"emg"` (normal accumulation), passed to [design_matrix()].
#' @param unit_area Scale each design column to unit trapezoid area over `x`?
#'   Passed to [design_matrix()]. Default `TRUE`.
#' @param alpha Ridge penalty (positive), passed to [ridge()]. Default `0.01`.
#' @param intercept Fit an unpenalized intercept? Default `TRUE`.
#' @param nonnegative Constrain the weights to be non-negative? Default `TRUE`.
#'
#' @return A numeric vector of residuals the same length as `y`.
#'
#' @details
#' The ridge penalty is not part of the residual, so with `alpha > 0` this is
#' an approximate variable projection that becomes exact as `alpha` approaches
#' 0. With `nonnegative = TRUE` the residual is continuous but not smooth where
#' a weight reaches zero, which can slow convergence near that point.
#'
#' Use a bounded solver with the bounds from [adc_bounds()], called with the
#' same `family`. Box bounds cannot rule out a term whose curve has
#' (numerically) zero area on the grid, for example when `start + median_lag`
#' lies far beyond the data. [design_matrix()] then returns a zero column with
#' a warning, and [ridge()] gives it a weight of 0.
#'
#' With `unit_area = TRUE` each column has unit area in the units of `x`, so
#' column values scale like `1 / (width of the curve)`. The ridge penalty
#' `alpha` is therefore not invariant to the units of `x`.
#'
#' @examples
#' x <- seq(0, 100, by = 1)
#' y <- 2 * adc_basis(x, median_lag = 10, sdlog = 0.35,
#'                    decay_rate = 0.05, start = 5)
#' # Parameters are (start, median_lag, sdlog, decay_rate).
#' sum(varpro(c(5, 10, 0.35, 0.05), x, y)^2)
#' bounds <- adc_bounds(x, n_terms = 1)
#'
#' @export
varpro <- function(pars, x, y, family = c("adc", "emg"), unit_area = TRUE,
                   alpha = 0.01, intercept = TRUE, nonnegative = TRUE) {
  family <- match.arg(family)

  # `x` and `pars` are validated by design_matrix(), and `y` by ridge().
  X <- design_matrix(x, pars, family = family, unit_area = unit_area)
  fit <- ridge(
    y, X, alpha = alpha, intercept = intercept, nonnegative = nonnegative
  )

  as.numeric(y - fit$intercept - X %*% fit$coefficients)
}