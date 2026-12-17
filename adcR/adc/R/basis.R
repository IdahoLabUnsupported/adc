# Copyright 2026, Battelle Energy Alliance, LLC. All Rights Reserved.

#' Exponentially modified Gaussian basis (up to scale)
#'
#' Normal CDF times an exponential decay, with the decay centered at
#' `xmedian`: `pnorm(x, xmedian, sd) * exp(-decay_rate * (x - xmedian))`.
#' Proportional to an exponentially modified Gaussian whose Gaussian mean
#' is `xmedian - decay_rate * sd^2`. The product is computed on the log
#' scale, so it is finite for any finite `x`.
#'
#' Copyright 2026, Battelle Energy Alliance, LLC. All Rights Reserved.
#'
#' @param x Numeric vector of positions.
#' @param xmedian Median of the accumulation CDF (the `mean` of
#'   [stats::pnorm()]), on the x scale.
#' @param sd Positive; standard deviation of the normal accumulation CDF,
#'   in units of x.
#' @param decay_rate Non-negative exponential decay rate, in 1 / x.
#'
#' @return Numeric vector, same length as `x`.
#'
#' @seealso [adc_basis()], [design_matrix()]
#'
#' @examples
#' x <- seq(0, 100, by = 1)
#' b <- emg_basis(x, xmedian = 30, sd = 5, decay_rate = 0.05)
#' x[which.max(b)]
#'
#' @export
emg_basis <- function(x, xmedian, sd, decay_rate) {
  if (!is.numeric(x)) stop("`x` must be numeric.", call. = FALSE)
  check_basis_pars(xmedian = xmedian,
                   sd = sd,
                   decay_rate = decay_rate,
                   positive = "sd",
                   nonnegative = "decay_rate")
  logb <- stats::pnorm(x, mean = xmedian, sd = sd, log.p = TRUE) -
    decay_rate * (x - xmedian)
  exp(logb)
}

#' Lognormal accumulation-decay basis
#'
#' Lognormal CDF of `x - start` times an exponential decay that begins at
#' the same start point: `plnorm(x - start, log(median_lag), sdlog) *
#' exp(-decay_rate * (x - start))`. The basis is exactly zero for
#' `x <= start`.
#'
#' Copyright 2026, Battelle Energy Alliance, LLC. All Rights Reserved.
#'
#' @inheritParams emg_basis
#' @param median_lag Positive lag from `start` to the median of the
#'   accumulation, so the median is at `start + median_lag`
#'   (`meanlog = log(median_lag)` in [stats::plnorm()]).
#' @param sdlog Positive; log-scale standard deviation of the lognormal
#'   accumulation CDF (dimensionless; `exp(sdlog)` is the geometric sd).
#' @param start Point where accumulation and decay begin.
#'
#' @return Numeric vector, same length as `x`.
#'
#' @seealso [emg_basis()], [design_matrix()]
#'
#' @examples
#' x <- seq(0, 100, by = 1)
#' b <- adc_basis(x, median_lag = 10, sdlog = 0.35,
#'                decay_rate = 0.05, start = 5)
#' x[which.max(b)]
#'
#' @export
adc_basis <- function(x, median_lag, sdlog, decay_rate, start = 0) {
  if (!is.numeric(x)) stop("`x` must be numeric.", call. = FALSE)
  check_basis_pars(median_lag = median_lag,
                   sdlog = sdlog,
                   decay_rate = decay_rate,
                   start = start,
                   positive = c("median_lag", "sdlog"),
                   nonnegative = "decay_rate")
  d <- pmax(x - start, 0)
  stats::plnorm(d, meanlog = log(median_lag), sdlog = sdlog) *
    exp(-decay_rate * d)
}