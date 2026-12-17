# Copyright 2026, Battelle Energy Alliance, LLC. All Rights Reserved.

#' Parameter names for one basis term
#'
#' Nonlinear parameters of a single term, in the order used by
#' [adc_bounds()]. Weights are linear and not included.
#'
#' Copyright 2026, Battelle Energy Alliance, LLC. All Rights Reserved.
#'
#' @param family Either `"adc"` (lognormal accumulation) or `"emg"` (normal
#'   accumulation).
#' @return Character vector of parameter names.
#' @export
adc_par_names <- function(family = c("adc", "emg")) {
  family <- match.arg(family)
  if (family == "adc") {
    c("start", "median_lag", "sdlog", "decay_rate")
  } else {
    c("xmedian", "sd", "decay_rate")
  }
}

#' Box bounds for the nonlinear parameters of an ADC or EMG fit
#'
#' Builds lower and upper bounds, in the order expected by
#' `minpack.lm::nls.lm`, for `n_terms` terms of [adc_basis()] or
#' [emg_basis()]. Parameters are stacked term by term, e.g. for `"adc"`:
#' `start1, median_lag1, sdlog1, decay_rate1, start2, ...`.
#' All bounds are in the units of `x`, except `sdlog`, which is
#' dimensionless.
#'
#' The bounds are chosen as follows. `dx` is the median grid step and
#' `span` is `diff(range(x))`.
#'
#' * The accumulation width is bounded directly. The EMG `sd` lies in
#'   `[dx, span / 2]` and the ADC `sdlog` in `[min_sdlog, max_sdlog]`.
#' * `decay_rate` has a lower bound of `1 / (max_efold * span)`. This keeps
#'   the decay from being nearly constant over the data, which would make
#'   the term collinear with an intercept. The upper bound is
#'   `steps_to_vanish / dx`, so the decay never falls faster than the grid
#'   can resolve.
#' * For `"adc"`, `start` lies in
#'   `[min(x) - margin * span, max(x) - minpeakdistance * dx]` and
#'   `median_lag` in `[minpeakdistance * dx, (1 + margin) * span]`.
#' * For `"emg"`, `xmedian` lies in `[min(x), x[n - minpeakdistance]]`.
#'
#' Box bounds cannot express `start + median_lag <= max(x)`. Terms whose
#' median falls past the data are legal here. Such a term can have a tiny
#' or zero area on the grid, and the fitting code must handle that, for
#' instance by giving it zero weight.
#'
#' Copyright 2026, Battelle Energy Alliance, LLC. All Rights Reserved.
#'
#' @param x Numeric vector of positions (at least `minpeakdistance + 2`
#'   distinct, finite values).
#' @param n_terms Number of terms, a positive whole number.
#' @param family Either `"adc"` or `"emg"`.
#' @param minpeakdistance Minimum distance, in grid steps, between a term's
#'   onset or median and the end of the data. A positive whole number.
#' @param min_sdlog,max_sdlog Bounds on the lognormal `sdlog`
#'   (`"adc"` only), with `0 < min_sdlog < max_sdlog`.
#' @param max_efold Slowest allowed decay, as the number of data spans over
#'   which the decay falls by a factor of `e`. Positive.
#' @param steps_to_vanish Fastest allowed decay: the upper bound on
#'   `decay_rate` is `steps_to_vanish / dx`, so the decay falls by at most a
#'   factor of `exp(-steps_to_vanish)` per grid step. Positive.
#' @param margin Fraction of `span` that `start` may precede the data and
#'   that `median_lag` may exceed the span (`"adc"` only). Non-negative.
#' @return A list with numeric vectors `lower` and `upper`, the character
#'   vector `names` of parameter names, and `family`.
#' @examples
#' b <- adc_bounds(seq(0, 100, by = 1), n_terms = 2, family = "adc")
#' rbind(lower = b$lower, upper = b$upper)
#' @export
adc_bounds <- function(x, n_terms = 1L, family = c("adc", "emg"),
                       minpeakdistance = 1L, min_sdlog = 0.005, #min_sdlog = 0.05,
                       max_sdlog = 5, max_efold = 1, #max_sdlog = 1.5
                       steps_to_vanish = 5, margin = 0.5) {
  family <- match.arg(family)

  if (!is.numeric(x) || any(!is.finite(x))) {
    stop("`x` must be a numeric vector of finite values.", call. = FALSE)
  }
  scalar <- function(v, nm, positive = TRUE, whole = FALSE) {
    ok <- is.numeric(v) && length(v) == 1L && is.finite(v)
    if (ok && positive) ok <- v > 0
    if (ok && !positive) ok <- v >= 0
    if (ok && whole) ok <- v == round(v)
    if (!ok) {
      stop("`", nm, "` must be a single ",
           if (positive) "positive " else "non-negative ",
           if (whole) "whole number." else "number.", call. = FALSE)
    }
    invisible(TRUE)
  }
  scalar(n_terms, "n_terms", whole = TRUE)
  scalar(minpeakdistance, "minpeakdistance", whole = TRUE)
  scalar(min_sdlog, "min_sdlog")
  scalar(max_sdlog, "max_sdlog")
  scalar(max_efold, "max_efold")
  scalar(steps_to_vanish, "steps_to_vanish")
  scalar(margin, "margin", positive = FALSE)
  if (min_sdlog >= max_sdlog) {
    stop("`min_sdlog` must be less than `max_sdlog`.", call. = FALSE)
  }

  xs <- sort(unique(x))
  n <- length(xs)
  if (n < minpeakdistance + 2L) {
    stop("`x` needs at least `minpeakdistance + 2` distinct values.",
         call. = FALSE)
  }
  dx <- stats::median(diff(xs))
  span <- xs[n] - xs[1L]
  x_end <- xs[n - minpeakdistance]

  decay <- c(1 / (max_efold * span), steps_to_vanish / dx)

  if (family == "adc") {
    # sdlog is dimensionless and bounded directly.
    lo <- c(xs[1L] - margin * span, minpeakdistance * dx, min_sdlog, decay[1L])
    hi <- c(xs[n] - minpeakdistance * dx, (1 + margin) * span, max_sdlog,
            decay[2L])
  } else {
    # sd is in units of x, bounded by [dx, span / 2].
    lo <- c(xs[1L], dx, decay[1L])
    hi <- c(x_end, span / 2, decay[2L])
  }

  nm <- adc_par_names(family)
  out_names <- paste0(rep(nm, times = n_terms), rep(seq_len(n_terms),
                                                     each = length(nm)))
  list(lower = rep(lo, times = n_terms),
       upper = rep(hi, times = n_terms),
       names = out_names,
       family = family)
}