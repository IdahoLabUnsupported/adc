# Copyright 2026, Battelle Energy Alliance, LLC. All Rights Reserved.

#' Normalize a Signal for ADC Fitting
#'
#' Rescales `x` onto `[0, 1]` and `y` to unit trapezoid area, and records the
#' scaling so that results can be converted back with [adc_unnormalize()].
#'
#' Copyright 2026, Battelle Energy Alliance, LLC. All Rights Reserved.
#'
#' @param x A finite, strictly increasing numeric vector of length 2 or more.
#' @param y A finite numeric vector the same length as `x`.
#' @param baseline Subtract `min(y)` from `y` before scaling? Default `FALSE`.
#'
#' @return A list with:
#' \describe{
#'   \item{x}{The normalized grid, `(x - x_offset) / x_scale`, from 0 to 1.}
#'   \item{y}{The normalized signal, `(y - y_offset) / y_scale`.}
#'   \item{scaling}{A list with `x_offset`, `x_scale`, `y_offset`, and
#'     `y_scale`.}
#' }
#'
#' @details
#' Normalization here is only a change of units, used for numerical
#' conditioning. It does not fix where the data sit relative to the curves.
#' Each term has its own `start`, which may precede the data, and the decay
#' is not forced to zero anywhere. The accumulation-decay terms are
#' equivariant under a shift and rescaling of `x`: a fit to the normalized
#' data, converted back with [adc_unnormalize()], gives the same curves as a
#' fit in the original units, apart from the ridge penalty, which is applied
#' on the normalized scale. The fitted parameters therefore do not depend on
#' how the data are padded or positioned, which was not true of the earlier
#' `span` argument. That argument has been removed.
#'
#' `x_offset` is `x[1]` and `x_scale` is `x[length(x)] - x[1]`.
#' `y_scale` is the trapezoid area of the shifted signal over the normalized
#' grid, and must be positive.
#'
#' @seealso [adc_unnormalize()], [adc()]
#'
#' @examples
#' x <- 1:200
#' y <- 3 * dnorm(x, 60, 10) + 2 * dnorm(x, 140, 15)
#' normalized <- adc_normalize(x, y)
#' range(normalized$x)
#' normalized$scaling
#'
#' @export
adc_normalize <- function(x, y, baseline = FALSE) {
  check_vector(x, y, positive = FALSE)
  check_flag(baseline, "baseline")

  n <- length(x)
  x_offset <- x[1]
  x_scale <- x[n] - x[1]
  x_normalized <- (x - x_offset) / x_scale
  # Guard against rounding moving the end points.
  x_normalized[1] <- 0
  x_normalized[n] <- 1

  y_offset <- if (baseline) min(y) else 0
  y_shifted <- y - y_offset
  y_scale <- pracma::trapz(x_normalized, y_shifted)
  if (!is.finite(y_scale) || y_scale <= 0) {
    stop(
      "The area under `y` must be positive and finite to normalize it.",
      call. = FALSE
    )
  }

  list(
    x = x_normalized,
    y = y_shifted / y_scale,
    scaling = list(
      x_offset = x_offset, x_scale = x_scale,
      y_offset = y_offset, y_scale = y_scale
    )
  )
}

#' Convert Normalized Values Back to the Original Units
#'
#' Reverses [adc_normalize()] for positions on the normalized grid, values of
#' the normalized signal, fitted nonlinear parameters, or fitted weights.
#'
#' Copyright 2026, Battelle Energy Alliance, LLC. All Rights Reserved.
#'
#' @param scaling The result of [adc_normalize()], its `scaling` element, or
#'   the `normalization` element of an [adc()] fit.
#' @param x Normalized positions to convert, or `NULL` (default).
#' @param y Normalized signal values to convert, such as fitted values from a
#'   fit with `normalize = FALSE`, or `NULL` (default).
#' @param pars Nonlinear parameters on the normalized scale, stacked term by
#'   term as in [design_matrix()], or `NULL` (default).
#' @param family Either `"adc"` or `"emg"`; how to interpret `pars`.
#' @param weights Linear weights fitted with `unit_area = TRUE` on the
#'   normalized scale, or `NULL` (default).
#'
#' @return A list with `x`, `y`, `pars`, and `weights` in the original units;
#' an element is `NULL` if it was not supplied.
#'
#' @details
#' Positions convert as `x * x_scale + x_offset` and signal values as
#' `y * y_scale + y_offset`. A width or a difference between two positions
#' converts by `x_scale` alone.
#'
#' Parameters convert according to their units. Positions (`start`,
#' `xmedian`) convert like `x`, and `median_lag` is multiplied by `x_scale`.
#' `decay_rate` has units of 1 / x, so it is divided by `x_scale`. The ADC
#' `sdlog` is dimensionless and unchanged, while the EMG `sd` has units of x
#' and is multiplied by `x_scale`.
#'
#' With `unit_area = TRUE`, a weight is the area of its term over the
#' normalized grid, so the area of the term in the original units is
#' `weight * x_scale * y_scale`. The area is that of the term over the data
#' grid only. Convert an intercept as a `y` value instead.
#'
#' @seealso [adc_normalize()]
#'
#' @examples
#' x <- 1:200
#' y <- 3 * dnorm(x, 60, 10) + 2 * dnorm(x, 140, 15)
#' normalized <- adc_normalize(x, y)
#' restored <- adc_unnormalize(normalized, x = normalized$x, y = normalized$y)
#' all.equal(restored$x, x)
#' all.equal(restored$y, y)
#'
#' @export
adc_unnormalize <- function(scaling, x = NULL, y = NULL, pars = NULL,
                            family = c("adc", "emg"), weights = NULL) {
  family <- match.arg(family)
  if (is.list(scaling) && !is.null(scaling$scaling)) {
    scaling <- scaling$scaling
  }
  fields <- c("x_offset", "x_scale", "y_offset", "y_scale")
  if (!is.list(scaling) || !all(fields %in% names(scaling))) {
    stop(
      "`scaling` must come from `adc_normalize()` or the `normalization` ",
      "element of an `adc()` fit.",
      call. = FALSE
    )
  }
  for (name in c("x", "y", "pars", "weights")) {
    value <- get(name)
    if (!is.null(value) && !is.numeric(value)) {
      stop("`", name, "` must be NULL or numeric.", call. = FALSE)
    }
  }

  if (!is.null(pars)) {
    par_names <- adc_par_names(family)
    if (length(pars) == 0L || length(pars) %% length(par_names) != 0L) {
      stop(
        "`pars` must have a length that is a multiple of ",
        length(par_names), " for family \"", family, "\".",
        call. = FALSE
      )
    }
    terms <- matrix(pars, ncol = length(par_names), byrow = TRUE,
                    dimnames = list(NULL, par_names))
    s <- scaling$x_scale
    terms[, "decay_rate"] <- terms[, "decay_rate"] / s
    if (family == "adc") {
      # `sdlog` is dimensionless and is left unchanged.
      terms[, "start"] <- terms[, "start"] * s + scaling$x_offset
      terms[, "median_lag"] <- terms[, "median_lag"] * s
    } else {
      terms[, "xmedian"] <- terms[, "xmedian"] * s + scaling$x_offset
      terms[, "sd"] <- terms[, "sd"] * s
    }
    pars <- as.vector(t(terms))
  }

  list(
    x = if (!is.null(x)) x * scaling$x_scale + scaling$x_offset,
    y = if (!is.null(y)) y * scaling$y_scale + scaling$y_offset,
    pars = pars,
    weights = if (!is.null(weights)) {
      weights * scaling$x_scale * scaling$y_scale
    }
  )
}

#' Starting Values for an ADC Fit
#'
#' Finds the main peaks of a signal and fits one term to each in turn, giving
#' starting values for [adc()]. A term is added for a signal that is already
#' under way at its first observation.
#'
#' Copyright 2026, Battelle Energy Alliance, LLC. All Rights Reserved.
#'
#' @param x A finite, strictly increasing numeric vector, such as the `x` from
#'   [adc_normalize()]. Any units are allowed.
#' @param y A numeric vector of responses, the same length as `x`.
#' @param npeaks Number of peaks to look for (a positive whole number). The
#'   tallest peaks are kept.
#' @param family Either `"adc"` (lognormal accumulation, the default) or
#'   `"emg"` (normal accumulation), as in [design_matrix()].
#' @param peak_spacing Minimum number of grid points between two peaks. The
#'   default, `NULL`, uses `floor(length(x) / (2 * npeaks))`, half the spacing
#'   of evenly spread peaks.
#' @param smooth Find the peaks on a smoothing spline of the signal rather
#'   than on the raw values. Default `TRUE`.
#' @param leading_threshold How far the signal must fall from its first value
#'   to its first trough, as a fraction of the signal's range, for a leading
#'   term to be added (see Details). Default `0.05`. Use `Inf` to never add
#'   one.
#' @param minpeakdistance Number of grid steps, as in [adc_bounds()].
#'   Default `3`.
#' @param ... Further arguments passed to [adc_bounds()], such as
#'   `min_sdlog`, `max_sdlog`, `max_efold`, `steps_to_vanish`, or `margin`.
#'   Use the same values in the fit.
#'
#' @return A data frame with one row per term and columns:
#' \describe{
#'   \item{parameters}{One column per nonlinear parameter, named as in
#'     [adc_par_names()] for `family`, with starting values for [adc()].}
#'   \item{x_begin, x_peak, x_end}{Where each peak begins, crests, and ends
#'     on the grid. For a leading term, `x_begin` is `NA`, `x_peak` is the
#'     first grid point, and `x_end` is the first trough.}
#' }
#' Rows are sorted by `x_peak`. There is one row per peak found, plus one for
#' a leading term if the signal starts above its baseline, so the result can
#' have `npeaks + 1` rows. To get the stacked parameter vector for
#' [design_matrix()], use
#' `as.vector(t(start[, adc_par_names(family)]))`.
#'
#' @details
#' Peaks are found with [pracma::findpeaks()], which reports where each peak
#' begins, crests, and ends. On noisy data the nearest local minimum can be
#' only a few points from the crest, so by default the peaks are found on a
#' smoothing spline ([stats::smooth.spline()]) of the signal.
#'
#' The peaks are then taken from tallest to shortest. For each, a single term
#' is fitted by least squares to what remains of `y` between `x_begin` and
#' `x_end`: a coarse grid over the parameters, scaled by the rise and fall
#' lengths of the peak, picks a starting point, a bounded Levenberg-Marquardt
#' solve refines it, and the fitted term is subtracted before the next peak
#' is fitted. The weight of each term is the non-negative least squares
#' scale of the raw basis, so it does not need `unit_area`.
#'
#' For `family = "adc"`, the term's `start` is allowed to precede its peak's
#' beginning by up to one rise length (or the full range allowed by
#' [adc_bounds()] if the peak begins at the first grid point), and may not
#' follow the crest. For `family = "emg"`, `xmedian` is kept between `x_begin`
#' and `x_end`, and may precede the first grid point if the peak begins there.
#'
#' A signal that is already under way at its first observation has no crest
#' there for the peak search to find. If the (smoothed) signal falls from its
#' first value to its first trough by more than `leading_threshold` times its
#' range, a leading term is added for that partly observed tail, with its
#' `start` at or before the first grid point.
#'
#' The values depend on `family`, `minpeakdistance`, and the bounds
#' arguments, so use the same settings as in the fit. The result can be
#' inspected and edited (rows removed, values changed) before it is passed to
#' [adc()] as `start`.
#'
#' A warning is issued if fewer than `npeaks` peaks are found, and an error
#' if none are.
#'
#' @seealso [adc()], [adc_normalize()], [adc_bounds()]
#'
#' @examples
#' x <- 1:200
#' y <- 3 * dnorm(x, 60, 10) + 2 * dnorm(x, 140, 15)
#' normalized <- adc_normalize(x, y)
#' adc_start(normalized$x, normalized$y, npeaks = 2)
#'
#' @export
adc_start <- function(x, y, npeaks, family = c("adc", "emg"),
                      peak_spacing = NULL, smooth = TRUE,
                      leading_threshold = 0.05, minpeakdistance = 3, ...) {
  family <- match.arg(family)
  check_vector(x, y, positive = FALSE)
  n <- length(x)
  check_scalar(npeaks, "npeaks")
  if (npeaks != round(npeaks)) {
    stop("`npeaks` must be a positive whole number.", call. = FALSE)
  }
  if (is.null(peak_spacing)) {
    peak_spacing <- max(1, floor(n / (2 * npeaks)))
  } else {
    check_steps(peak_spacing, "peak_spacing", n)
  }
  check_flag(smooth, "smooth")
  if (!is.numeric(leading_threshold) || length(leading_threshold) != 1 ||
        is.na(leading_threshold) || leading_threshold < 0) {
    stop(
      "`leading_threshold` must be a single non-negative number.",
      call. = FALSE
    )
  }
  check_steps(minpeakdistance, "minpeakdistance", n)

  par_names <- adc_par_names(family)
  n_par <- length(par_names)
  if (n < n_par + 1L) {
    stop("`x` needs at least ", n_par + 1L, " points.", call. = FALSE)
  }
  bounds <- adc_bounds(
    x, 1L, family = family, minpeakdistance = minpeakdistance, ...
  )
  dx <- stats::median(diff(x))

  # smooth.spline() needs at least four distinct grid points.
  signal <- y
  if (smooth && n >= 4) {
    signal <- stats::smooth.spline(x, y)$y
  }

  # `sortstr = TRUE` returns the tallest peaks first.
  peaks <- pracma::findpeaks(
    signal, minpeakdistance = peak_spacing, npeaks = npeaks, sortstr = TRUE
  )
  if (is.null(peaks)) {
    stop("No peaks were found in `y`.", call. = FALSE)
  }
  peaks <- matrix(peaks, ncol = 4)
  if (nrow(peaks) < npeaks) {
    warning("Only ", nrow(peaks), " of ", npeaks, " peaks were found.")
  }

  # One row per term to fit: the grid window it is fitted on and where the
  # peak begins, crests, and ends.
  features <- data.frame(
    first = peaks[, 3], last = peaks[, 4], height = peaks[, 1],
    x_begin = x[peaks[, 3]], x_peak = x[peaks[, 2]], x_end = x[peaks[, 4]],
    leading = FALSE
  )

  # A signal that falls from its first value to a trough is the tail of a
  # term whose crest lies before the data: add a leading term for it.
  rising <- which(diff(signal) >= 0)
  trough <- if (length(rising) > 0) rising[1] else n
  drop <- signal[1] - signal[trough]
  if (trough >= 3 &&
        drop > leading_threshold * (max(signal) - min(signal))) {
    features <- rbind(
      data.frame(
        first = 1, last = trough, height = signal[1],
        x_begin = NA_real_, x_peak = x[1], x_end = x[trough],
        leading = TRUE
      ),
      features
    )
  }
  features <- features[order(features$height, decreasing = TRUE), ]

  term_curve <- function(pars) {
    if (family == "adc") {
      adc_basis(x, median_lag = pars[2], sdlog = pars[3],
                decay_rate = pars[4], start = pars[1])
    } else {
      emg_basis(x, xmedian = pars[1], sd = pars[2],
                decay_rate = pars[3])
    }
  }
  # Least-squares non-negative weight of a curve against a target.
  term_weight <- function(curve, target) {
    weight <- sum(curve * target) / sum(curve^2)
    if (is.finite(weight)) max(0, weight) else 0
  }

  remaining <- y
  fitted_pars <- matrix(NA_real_, nrow(features), n_par)
  for (i in seq_len(nrow(features))) {
    f <- features[i, ]
    # Fit on at least `n_par + 1` points, which the solver requires.
    last <- f$last
    first <- f$first
    if (last - first + 1 < n_par + 1) {
      last <- min(n, first + n_par)
      first <- max(1, last - n_par)
    }
    window <- first:last

    fall <- max(f$x_end - f$x_peak, dx)
    rise <- if (f$leading) fall else max(f$x_peak - f$x_begin, dx)
    x_begin <- if (f$leading) f$x_peak else f$x_begin

    lower <- bounds$lower
    upper <- bounds$upper
    if (family == "adc") {
      if (!f$leading && f$first > 1) {
        lower[1] <- max(lower[1], x_begin - rise)
      }
      upper[1] <- min(upper[1], f$x_peak)
      candidates <- expand.grid(
        start = x_begin - c(0, 0.5, 1) * rise,
        median_lag = c(0.5, 1, 2) * rise,
        sdlog = c(0.1, 0.3, 0.6),
        decay_rate = c(0.5, 1, 2, 4) / fall
      )
    } else {
      if (!f$leading && f$first > 1) {
        lower[1] <- max(lower[1], f$x_begin)
      }
      upper[1] <- min(upper[1], f$x_end)
      candidates <- expand.grid(
        xmedian = x_begin + c(-0.5, 0, 0.25, 0.5, 0.75) * rise,
        sd = c(0.1, 0.25, 0.5) * rise,
        decay_rate = c(0.5, 1, 2, 4) / fall
      )
    }
    # Fall back on the full bounds if the restrictions leave no room.
    if (lower[1] >= upper[1]) {
      lower[1] <- bounds$lower[1]
      upper[1] <- bounds$upper[1]
    }

    window_residual <- function(pars) {
      curve <- term_curve(pars)[window]
      remaining[window] - term_weight(curve, remaining[window]) * curve
    }

    candidates <- as.matrix(candidates)
    candidates <- pmin(
      pmax(candidates, rep(lower, each = nrow(candidates))),
      rep(upper, each = nrow(candidates))
    )
    candidate_sse <- apply(
      candidates, 1, function(pars) sum(window_residual(pars)^2)
    )
    best <- as.numeric(candidates[which.min(candidate_sse), ])

    # These are only starting values for the joint fit, so a peak whose
    # refinement stops at the iteration limit still keeps its best point.
    refined <- tryCatch(
      suppressWarnings(
        minpack.lm::nls.lm(
          par = best, fn = window_residual, lower = lower, upper = upper,
          control = minpack.lm::nls.lm.control(maxiter = 50)
        )$par
      ),
      error = function(e) best
    )
    fitted_pars[i, ] <- refined

    # Remove this term before fitting the next, shorter one.
    curve <- term_curve(refined)
    weight <- term_weight(curve[window], remaining[window])
    remaining <- remaining - weight * curve
  }

  start <- data.frame(
    fitted_pars,
    x_begin = features$x_begin, x_peak = features$x_peak,
    x_end = features$x_end
  )
  names(start)[seq_len(n_par)] <- par_names
  start <- start[order(start$x_peak), ]
  rownames(start) <- NULL
  start
}