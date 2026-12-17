# Copyright 2026, Battelle Energy Alliance, LLC. All Rights Reserved.

#' ADC Fit Metrics
#'
#' Goodness-of-fit metrics comparing observed `y` to `fitted_values`: error
#' measures, R-squared, and Lin's concordance correlation coefficient (Lin,
#' 1989). With `n_params` or `edf`, adjusted R-squared, AIC, and BIC are also
#' computed.
#'
#' Copyright 2026, Battelle Energy Alliance, LLC. All Rights Reserved.
#'
#' @param y Observed values: a finite numeric vector of length 2 or more that
#'   is not constant.
#' @param fitted_values Fitted values: a finite numeric vector the same length
#'   as `y`.
#' @param n_params Number of estimated parameters, or `NULL` (default). Must be
#'   a non-negative integer with `n_params < length(y)`. For an [adc()]
#'   fit, count 5 per term for `family = "adc"` (`start`, `median_lag`,
#'   `sdlog`, `decay_rate`, and the weight) or 4 per term for
#'   `family = "emg"` (`xmedian`, `sd`, `decay_rate`, and the
#'   weight), plus 1 if an intercept was fit.
#' @param edf Effective degrees of freedom of the fit, or `NULL` (default), in
#'   which case `n_params` is used. A number with `0 <= edf < length(y)`; it
#'   need not be whole. For an [adc()] fit, use its `edf` element. For a GAM
#'   or another linear smoother, use the trace of its smoother matrix.
#'
#' @return A named list:
#' \describe{
#'   \item{mse, rmse, mae, max_error}{Mean squared, root mean squared, mean
#'     absolute, and maximum absolute error.}
#'   \item{rel_error}{Relative error, `sqrt(sum(residuals^2) / sum(y^2))`.}
#'   \item{r.squared}{Coefficient of determination.}
#'   \item{adj.r.squared, aic, bic}{Adjusted R-squared,
#'     `n * log(mse) + 2 * k`, and `n * log(mse) + k * log(n)`, where `k` is
#'     `n_params` if given and otherwise `edf`; `NA_real_` if both are `NULL`.}
#'   \item{edf, gcv}{The effective degrees of freedom used, and the
#'     generalized cross-validation score `n * RSS / (n - edf)^2`, where `RSS`
#'     is the residual sum of squares; `NA_real_` if both `edf` and `n_params`
#'     are `NULL`.}
#'   \item{ccc}{Lin's concordance correlation coefficient.}
#'   \item{pearson.rho}{Pearson correlation of `y` and `fitted_values`.}
#'   \item{bias.correct}{The CCC bias correction factor, `ccc / pearson.rho`.}
#' }
#' `ccc`, `pearson.rho`, and `bias.correct` are `NA_real_` if `fitted_values`
#' is constant.
#'
#' @details
#' An error is raised when `y` is constant (R-squared is undefined) or when
#' `n_params >= length(y)`. When `fitted_values` is constant, as when every
#' weight of an [adc()] fit is zero, the correlations are undefined:
#' `pearson.rho`, `bias.correct`, and `ccc` are returned as `NA_real_` with a
#' warning, and the other metrics are computed as usual. A perfect fit
#' (`mse = 0`) with `n_params` or `edf` given returns `-Inf` for AIC and BIC,
#' with a warning.
#'
#' R-squared is measured against the mean of `y`, whether or not the model has
#' an intercept, so it can be negative. Adjusted R-squared is
#' `1 - (1 - r.squared) * (n - 1) / (n - k)`: the residual variance on
#' `n - k` degrees of freedom over the variance of `y`. `k` counts every
#' estimated parameter, including any intercept, so this matches the usual
#' formula for a model with an intercept. AIC and BIC omit the additive
#' constants of the Gaussian log-likelihood, so only differences between models
#' fitted to the same `y` are meaningful. AIC, BIC, and adjusted R-squared use
#' `n_params` when it is given. When only `edf` is given they use `edf`, so
#' smoothers and ADC fits can be compared on the same footing. The variances
#' and covariance in the CCC use the divisor `n`, as in Lin (1989).
#'
#' The generalized cross-validation score is an error measure adjusted for
#' parsimony: lower is better, and it is comparable across methods fitted to
#' the same `y` when each supplies its own `edf`.
#'
#' @references
#' Lin, L. I. (1989). A concordance correlation coefficient to evaluate
#' reproducibility. *Biometrics*, 45(1), 255-268.
#'
#' @seealso [adc()], [adc_compare()]
#'
#' @examples
#' adc_metrics(y = c(1, 2, 3, 4, 5), fitted_values = c(1, 2, 3, 4, 6))
#' adc_metrics(c(1, 2, 3, 4, 5), c(1, 2, 3, 4, 6), n_params = 2)
#' adc_metrics(c(1, 2, 3, 4, 5), c(1, 2, 3, 4, 6), edf = 2.5)
#'
#' @export
adc_metrics <- function(y, fitted_values, n_params = NULL, edf = NULL) {
  if (!is.numeric(y) || !is.null(dim(y))) {
    stop(
      "`y` must be a numeric vector (not a matrix, array, or other type).",
      call. = FALSE
    )
  }
  if (length(y) < 2) {
    stop("`y` must be a numeric vector of length >= 2.", call. = FALSE)
  }
  if (any(!is.finite(y))) {
    stop("`y` must contain only finite, non-missing values.", call. = FALSE)
  }

  if (!is.numeric(fitted_values) || !is.null(dim(fitted_values))) {
    stop(
      "`fitted_values` must be a numeric vector ",
      "(not a matrix, array, or other type).",
      call. = FALSE
    )
  }
  if (any(!is.finite(fitted_values))) {
    stop(
      "`fitted_values` must contain only finite, non-missing values.",
      call. = FALSE
    )
  }
  if (length(y) != length(fitted_values)) {
    stop("`y` and `fitted_values` must be the same length.", call. = FALSE)
  }

  n <- length(y)
  if (!is.null(n_params)) {
    if (!is.numeric(n_params) || length(n_params) != 1 ||
          !is.finite(n_params) || n_params < 0 ||
          n_params != round(n_params)) {
      stop("`n_params` must be NULL or a non-negative integer.", call. = FALSE)
    }
    if (n - n_params <= 0) {
      stop(
        "`n_params` must be less than `length(y)` (", n, ").",
        call. = FALSE
      )
    }
  }
  if (is.null(edf)) {
    edf <- n_params
  } else if (!is.numeric(edf) || length(edf) != 1 || !is.finite(edf) ||
               edf < 0 || edf >= n) {
    stop(
      "`edf` must be NULL or a number with 0 <= edf < length(y) (", n, ").",
      call. = FALSE
    )
  }

  residuals <- y - fitted_values
  ss_res <- sum(residuals^2)
  ss_tot <- sum((y - mean(y))^2)
  if (ss_tot == 0) {
    stop(
      "`y` is constant (zero variance); R-squared is undefined.",
      call. = FALSE
    )
  }

  mse <- ss_res / n
  r_squared <- 1 - ss_res / ss_tot

  # Parameter count for the information criteria: `n_params` if given,
  # otherwise the effective degrees of freedom (which equal `n_params` when
  # `edf` was left NULL, so this is `NULL` only if neither was supplied).
  k <- if (!is.null(n_params)) n_params else edf

  adj_r_squared <- NA_real_
  aic <- NA_real_
  bic <- NA_real_
  if (!is.null(k)) {
    if (mse == 0) {
      warning("`mse` is exactly 0 (a perfect fit); AIC and BIC are -Inf.")
    }
    # Residual variance over total variance; `k` counts every estimated
    # parameter, including any intercept.
    adj_r_squared <- 1 - (1 - r_squared) * (n - 1) / (n - k)
    aic <- n * log(mse) + 2 * k
    bic <- n * log(mse) + k * log(n)
  }

  # Generalized cross-validation score on the effective degrees of freedom.
  gcv <- NA_real_
  if (is.null(edf)) {
    edf <- NA_real_
  } else {
    gcv <- n * ss_res / (n - edf)^2
  }

  # Lin's concordance correlation coefficient: ccc = rho * bias_correct, with
  # bias_correct = 2 / (v + 1 / v + u^2), v = sd_y / sd_fitted, and
  # u = (mean_y - mean_fitted) / sqrt(sd_y * sd_fitted).
  mean_y <- mean(y)
  mean_fit <- mean(fitted_values)
  var_y <- mean((y - mean_y)^2)
  var_fit <- mean((fitted_values - mean_fit)^2)
  pearson_rho <- NA_real_
  bias_correct <- NA_real_
  if (var_fit == 0) {
    warning(
      "`fitted_values` is constant (zero variance); ",
      "the correlation and CCC are undefined and returned as NA."
    )
  } else {
    pearson_rho <- mean((y - mean_y) * (fitted_values - mean_fit)) /
      sqrt(var_y * var_fit)
    bias_correct <- 2 / (
      sqrt(var_y / var_fit) + sqrt(var_fit / var_y) +
        (mean_y - mean_fit)^2 / sqrt(var_y * var_fit)
    )
  }

  list(
    mse = mse,
    rmse = sqrt(mse),
    mae = mean(abs(residuals)),
    max_error = max(abs(residuals)),
    rel_error = sqrt(ss_res / sum(y^2)),
    r.squared = r_squared,
    adj.r.squared = adj_r_squared,
    aic = aic,
    bic = bic,
    edf = edf,
    gcv = gcv,
    ccc = pearson_rho * bias_correct,
    pearson.rho = pearson_rho,
    bias.correct = bias_correct
  )
}