# Copyright 2026, Battelle Energy Alliance, LLC. All Rights Reserved.

#' Fit an Accumulation-Decay Curve (ADC) Model
#'
#' Fits a sum of terms to `(x, y)`. Each term is an accumulation CDF times an
#' exponential decay (see [adc_basis()] and [emg_basis()]). The signal is
#' normalized with [adc_normalize()], starting values are taken from its peaks
#' with [adc_start()], and the nonlinear parameters of each term are fit with
#' a bounded Levenberg-Marquardt solver on the [varpro()] residual. The term
#' weights are then solved with [ridge()], the same estimator used inside the
#' solver.
#'
#' Copyright 2026, Battelle Energy Alliance, LLC. All Rights Reserved.
#'
#' @param x Strictly increasing grid points, in any units.
#' @param y Responses, the same length as `x`.
#' @param start Starting values on the normalized scale: a data frame or list
#'   with one column per parameter of `family` (see [adc_par_names()]), one
#'   value per term, as returned by [adc_start()]. With `normalize = TRUE`
#'   compute it from the output of [adc_normalize()]. Default `NULL`, in
#'   which case [adc_start()] is called with `npeaks = n_terms`.
#' @param n_terms Number of peaks to look for when `start` is `NULL`. One
#'   more term is added if the signal is already under way at its first
#'   observation; see [adc_start()]. Ignored when `start` is given.
#' @param family Either `"adc"` (lognormal accumulation, the default) or
#'   `"emg"` (normal accumulation).
#' @param normalize Normalize `x` and `y` with [adc_normalize()] before
#'   fitting, and return results in the units of `x` and `y`? Default
#'   `TRUE`. Use `FALSE` for data that are already normalized, or to fit in
#'   the given units directly.
#' @param minpeakdistance Number of grid steps, as in [adc_bounds()]. Default
#'   `3`.
#' @param alpha Ridge penalty (positive), passed to [ridge()]. Default `0.01`.
#' @param intercept Fit an unpenalized intercept? Default `FALSE`.
#' @param nonnegative Constrain the weights to be non-negative? Default `TRUE`.
#' @param jacobian How the solver gets the Jacobian of the residual:
#'   `"kaufman"` (default), an approximate analytic Jacobian that is much
#'   cheaper per iteration, or `"numeric"`, finite differences of the full
#'   residual. See Details.
#' @param maxiter Maximum number of `nls.lm()` iterations. Default
#'   `200`. The limit on calls to the residual function, `maxfev`, is set to
#'   `maxiter * (number of free parameters + 1)`; the `nls.lm()` default would
#'   cap the solve near 100 iterations.
#' @param ... Further arguments passed to [adc_bounds()] (and through
#'   [adc_start()]), such as `min_sdlog`, `max_sdlog`, `max_efold`,
#'   `steps_to_vanish`, or `margin`.
#'
#' @return A list with:
#' \describe{
#'   \item{fitted.values}{Intercept plus the weighted terms, in the units of
#'     `y`.}
#'   \item{intercept}{The intercept, in the units of `y`.}
#'   \item{coefficients}{A data frame sorted by `xmedian`, with one row per
#'     term and columns `linear_scale`, the parameters of `family`, and, for
#'     `"adc"`, `xmedian` (`start + median_lag`). With `normalize = TRUE`
#'     everything is in the units of `x` and `y`, and `linear_scale` is the
#'     area of the term over the data grid. With `normalize = FALSE` it is
#'     the weight of the unit-area column on the scale supplied.}
#'   \item{design_matrix}{The term columns, already multiplied by their
#'     weights and in the units of `y`, in the same order as the rows of
#'     `coefficients`.}
#'   \item{edf}{Linearized effective degrees of freedom of the fit (see
#'     Details). Pass it to [adc_metrics()] as `edf`.}
#'   \item{start}{The starting values used, on the normalized scale, sorted
#'     by median position.}
#'   \item{normalization}{The `scaling` from [adc_normalize()], or `NULL` if
#'     `normalize = FALSE`.}
#'   \item{family}{The `family` used.}
#'   \item{nonlinear_fit}{The [minpack.lm::nls.lm()] result, on the
#'     normalized scale. Its `par` holds the parameters per
#'     term in the solver's order, which can differ from the sorted order of
#'     `coefficients`.}
#'   \item{sse}{Residual sum of squares, on the normalized scale, at the
#'     starting values (`start`) and at the solution (`final`).}
#' }
#'
#' @details
#' With `normalize = TRUE` the fit is carried out on the normalized signal
#' and converted back with [adc_unnormalize()]. Because the terms are
#' equivariant under a shift and rescaling of `x`, the converted parameters do
#' not depend on how the data are positioned, except through the ridge
#' penalty. Rates are in units of `1 / x`. The columns of the design matrix
#' have unit trapezoid area, so each term's `linear_scale` is its area over
#' the data grid; a decay tail beyond the data is not counted.
#'
#' The solver's bounds come from [adc_bounds()]; see it for the limits on the
#' rise width, decay rate, and position of each term. Starting values outside
#' the bounds are moved onto them. Zero-area warnings from the design matrix
#' are suppressed while the solver searches, and a term with a zero weight
#' simply contributes nothing.
#'
#' With `jacobian = "kaufman"` the Jacobian of the variable projection
#' residual is the Kaufman approximation: for each term with a non-zero
#' weight, the derivative of its (weighted, unit-area) curve with respect to
#' each parameter, projected onto the orthogonal complement of the active
#' columns (and intercept). The derivative of the weights themselves, and the
#' ridge penalty, are ignored. It needs two evaluations of one column per
#' parameter instead of a full residual evaluation, including the weight
#' solve, so an iteration is far cheaper. It is approximate, so the solver
#' can need more iterations, and a term whose weight is exactly zero has a
#' zero Jacobian column and cannot recover. Compare the final sum of squares
#' (`sse`) with `jacobian = "numeric"`.
#'
#' A warning is issued if `nls.lm()` does not report convergence (an
#' `info` code other than 1 to 4), for example when it reaches the
#' iteration limit.
#'
#' `alpha` is added to the raw sum of squares, so for a fixed `alpha` the
#' penalty's influence weakens as the number of grid points grows; see
#' [ridge()].
#'
#' `edf` is the trace of the matrix that maps `y` to the fitted values, with
#' the model linearized at the solution, so it is comparable to the effective
#' degrees of freedom reported for a GAM or another linear smoother. Each term
#' with a non-zero weight contributes up to one more than its number of
#' nonlinear parameters (4 for `"adc"`, 3 for `"emg"`), less where the ridge
#' penalty shrinks the weight, where terms overlap, or where a parameter sits
#' on a solver bound; an intercept adds 1. It does not account for the
#' solver's search or for the choice of the number of terms and starting
#' values, so it is a lower estimate of the complexity of the whole
#' procedure.
#'
#' @examples
#' x <- 1:200
#' y <- 3 * dnorm(x, 60, 10) + 2 * dnorm(x, 140, 15)
#' fit <- adc(x, y, n_terms = 2)
#' fit$coefficients
#' adc_metrics(y, fit$fitted.values, edf = fit$edf)
#'
#' # The same fit in separate steps, to inspect or edit the starting values.
#' normalized <- adc_normalize(x, y)
#' start <- adc_start(normalized$x, normalized$y, npeaks = 2)
#' fit <- adc(normalized$x, normalized$y, start = start, normalize = FALSE)
#'
#' @export
adc <- function(x, y, start = NULL, n_terms = NULL,
                family = c("adc", "emg"), normalize = TRUE,
                minpeakdistance = 3, alpha = 0.01, intercept = FALSE,
                nonnegative = TRUE,
                jacobian = c("kaufman", "numeric"), maxiter = 200, ...) {
  family <- match.arg(family)
  jacobian <- match.arg(jacobian)
  check_flag(normalize, "normalize")
  check_scalar(maxiter, "maxiter")
  if (maxiter != round(maxiter)) {
    stop("`maxiter` must be a positive whole number.", call. = FALSE)
  }
  scaling <- NULL
  if (normalize) {
    normalized <- adc_normalize(x, y)
    x <- normalized$x
    y <- normalized$y
    scaling <- normalized$scaling
  }

  check_vector(x, y)
  check_steps(minpeakdistance, "minpeakdistance", length(x))
  check_scalar(alpha, "alpha")
  check_flag(intercept, "intercept")
  check_flag(nonnegative, "nonnegative")

  par_names <- adc_par_names(family)
  n_par <- length(par_names)

  if (is.null(start)) {
    if (is.null(n_terms)) {
      stop("Supply either `start` or `n_terms`.", call. = FALSE)
    }
    start <- adc_start(
      x, y, npeaks = n_terms, family = family,
      minpeakdistance = minpeakdistance, ...
    )
  } else {
    check_start(start, family)
  }
  start <- as.data.frame(lapply(start[par_names], as.numeric))
  start <- start[order(adc_term_median(start, family)), , drop = FALSE]
  rownames(start) <- NULL

  n <- nrow(start)
  if ((n_par + 1) * n > length(x)) {
    stop(
      "Too many terms: `x` must have at least ", n_par + 1,
      " values per term.",
      call. = FALSE
    )
  }

  # Parameters are stacked term by term, in the order of `par_names`.
  bounds <- adc_bounds(
    x, n, family = family, minpeakdistance = minpeakdistance, ...
  )
  initial <- as.vector(t(as.matrix(start)))
  initial <- pmin(pmax(initial, bounds$lower), bounds$upper)

  # The residual as a function of the full stacked parameter vector. Closures
  # keep the extra arguments out of nls.lm()'s argument matching.
  objective <- function(pars) {
    suppressWarnings(
      varpro(
        pars, x, y, family = family, unit_area = TRUE, alpha = alpha,
        intercept = intercept, nonnegative = nonnegative
      )
    )
  }
  control <- function(n_free) {
    # nls.lm() stops after `maxfev` calls to the residual function, which
    # defaults to 100 * (n_free + 1). A finite-difference iteration costs
    # about n_free + 1 calls, so that default caps the solve near 100
    # iterations whatever `maxiter` is. Scale `maxfev` with `maxiter`.
    minpack.lm::nls.lm.control(
      maxiter = maxiter, maxfev = maxiter * (n_free + 1)
    )
  }
  sse_start <- sum(objective(initial)^2)

  # Approximate analytic Jacobian of the full residual, or NULL to let the
  # solver use finite differences.
  jac_full <- NULL
  if (jacobian == "kaufman") {
    jac_full <- function(pars) {
      adc_kaufman_jacobian(
        pars, x, y, family = family, alpha = alpha, intercept = intercept,
        nonnegative = nonnegative, lower = bounds$lower, upper = bounds$upper
      )
    }
  }

  # Solve for every nonlinear parameter.
  nonlinear_fit <- minpack.lm::nls.lm(
    par = initial,
    fn = objective,
    jac = jac_full,
    lower = bounds$lower,
    upper = bounds$upper,
    control = control(length(initial))
  )

  # info 1-3: converged; 4: residuals orthogonal to the Jacobian. Anything
  # else (0: bad input; 5-8: limits or tolerances; 9: maxiter) is a failure.
  if (!isTRUE(nonlinear_fit$info %in% 1:4)) {
    warning(
      "`nls.lm` did not report convergence (info = ", nonlinear_fit$info,
      "): ", nonlinear_fit$message
    )
  }

  pars <- nonlinear_fit$par
  X <- design_matrix(x, pars, family = family, unit_area = TRUE)
  linear_fit <- ridge(
    y, X, alpha = alpha, intercept = intercept, nonnegative = nonnegative
  )
  edf <- adc_edf(
    x, pars, X, linear_fit$coefficients, bounds, family = family,
    alpha = alpha, intercept = intercept
  )
  weights <- linear_fit$coefficients
  X <- sweep(X, 2, weights, "*")

  # Convert parameters, areas, and y-quantities to the original units.
  pars_out <- pars
  weights_out <- weights
  intercept_value <- linear_fit$intercept
  if (!is.null(scaling)) {
    converted <- adc_unnormalize(
      scaling, pars = pars, family = family, weights = weights
    )
    pars_out <- converted$pars
    weights_out <- converted$weights
    X <- X * scaling$y_scale
    intercept_value <- scaling$y_offset + scaling$y_scale * intercept_value
  }

  terms <- matrix(
    pars_out, ncol = n_par, byrow = TRUE, dimnames = list(NULL, par_names)
  )
  coefficients <- data.frame(linear_scale = weights_out, terms)
  if (family == "adc") {
    coefficients$xmedian <- adc_term_median(coefficients, family)
  }

  # Sort the terms by median, keeping the design matrix columns aligned.
  term_order <- order(coefficients$xmedian)
  coefficients <- coefficients[term_order, ]
  rownames(coefficients) <- NULL
  X <- X[, term_order, drop = FALSE]

  list(
    fitted.values = intercept_value + rowSums(X),
    intercept = intercept_value,
    coefficients = coefficients,
    design_matrix = X,
    edf = edf,
    start = start,
    normalization = scaling,
    family = family,
    nonlinear_fit = nonlinear_fit,
    sse = c(start = sse_start, final = sum(nonlinear_fit$fvec^2))
  )
}

#' Approximate Jacobian of the Variable Projection Residual
#'
#' The Kaufman approximation to the Jacobian of [varpro()]: for each term
#' with a non-zero weight and each of its parameters, minus the derivative of
#' the weighted, unit-area curve, projected onto the orthogonal complement of
#' the active columns (and the intercept). The change of the weights with the
#' parameters and the ridge penalty are ignored, so terms with a zero weight
#' have zero columns.
#'
#' Copyright 2026, Battelle Energy Alliance, LLC. All Rights Reserved.
#'
#' @inheritParams varpro
#' @param lower,upper Parameter bounds, stacked like `pars`. Derivatives are
#'   taken inside them, one-sided at a bound.
#' @param step Relative finite-difference step. Default `1e-5`.
#'
#' @return A matrix with `length(x)` rows and `length(pars)` columns.
#'
#' @noRd
adc_kaufman_jacobian <- function(pars, x, y, family, alpha, intercept,
                                 nonnegative, lower, upper, step = 1e-5) {
  n_par <- length(adc_par_names(family))
  term_pars <- matrix(pars, ncol = n_par, byrow = TRUE)
  X <- suppressWarnings(
    design_matrix(x, pars, family = family, unit_area = TRUE)
  )
  weights <- suppressWarnings(
    ridge(y, X, alpha = alpha, intercept = intercept,
          nonnegative = nonnegative)
  )$coefficients

  jac <- matrix(0, nrow = length(x), ncol = length(pars))
  active <- which(weights != 0)
  if (length(active) == 0) {
    return(jac)
  }

  basis <- X[, active, drop = FALSE]
  if (intercept) {
    basis <- cbind(basis, 1)
  }
  decomposition <- qr(basis, tol = 1e-10)
  q <- qr.Q(decomposition)[, seq_len(decomposition$rank), drop = FALSE]

  lower <- matrix(lower, ncol = n_par, byrow = TRUE)
  upper <- matrix(upper, ncol = n_par, byrow = TRUE)
  for (j in active) {
    for (m in seq_len(n_par)) {
      high <- min(term_pars[j, m] + step * max(abs(term_pars[j, m]), 1),
                  upper[j, m])
      low <- max(term_pars[j, m] - step * max(abs(term_pars[j, m]), 1),
                 lower[j, m])
      if (high <= low) {
        next
      }
      curve <- function(value) {
        shifted <- term_pars[j, ]
        shifted[m] <- value
        suppressWarnings(
          design_matrix(x, shifted, family = family, unit_area = TRUE)[, 1]
        )
      }
      slope <- weights[j] * (curve(high) - curve(low)) / (high - low)
      jac[, (j - 1) * n_par + m] <- -(slope - q %*% crossprod(q, slope))
    }
  }
  jac
}

#' Median Position of Each Term
#'
#' The position of the median of the accumulation: `start + median_lag` for
#' `"adc"` and `xmedian` for `"emg"`.
#'
#' Copyright 2026, Battelle Energy Alliance, LLC. All Rights Reserved.
#'
#' @param terms A data frame with the parameter columns of `family`.
#' @param family Either `"adc"` or `"emg"`.
#'
#' @return A numeric vector with one value per row of `terms`.
#'
#' @noRd
adc_term_median <- function(terms, family) {
  if (family == "adc") terms$start + terms$median_lag else terms$xmedian
}

#' Linearized Effective Degrees of Freedom of an ADC Fit
#'
#' Estimates how many degrees of freedom the fit uses, on the same footing as
#' the effective degrees of freedom of a linear smoother: the trace of the
#' matrix that maps `y` to the fitted values, with the model linearized at
#' the solution.
#'
#' Copyright 2026, Battelle Energy Alliance, LLC. All Rights Reserved.
#'
#' @inheritParams adc
#' @param pars The fitted parameters, stacked term by term.
#' @param X The unweighted (unit-area) design matrix at `pars`.
#' @param weights The fitted term weights, one per column of `X`.
#' @param bounds The solver bounds, as returned by [adc_bounds()].
#' @param step Relative finite-difference step for the nonlinear parameters.
#'   Default `1e-4`.
#'
#' @return A single number between 0 and the number of free parameters.
#'
#' @details
#' The Jacobian `J` of the fitted values has one column per free parameter:
#' the weight of each term with a non-zero weight, each of that term's
#' nonlinear parameters that is not on a solver bound (by central
#' differences, including the unit-area scaling), and the intercept. A term
#' with a zero weight, or a parameter on a bound, is fixed and contributes
#' nothing. With `P` the diagonal penalty (`alpha` for the weights, 0
#' otherwise), the result is the trace of `J (J'J + P)^-1 J'`. It is computed
#' from a singular value decomposition of `rbind(J, sqrt(P))`, so collinear
#' columns are counted once.
#'
#' @noRd
adc_edf <- function(x, pars, X, weights, bounds, family, alpha, intercept,
                    step = 1e-4) {
  n <- length(x)
  n_par <- length(adc_par_names(family))
  term_pars <- matrix(pars, ncol = n_par, byrow = TRUE)
  lower <- matrix(bounds$lower, ncol = n_par, byrow = TRUE)
  upper <- matrix(bounds$upper, ncol = n_par, byrow = TRUE)
  tolerance <- sqrt(.Machine$double.eps)

  # One term's unit-area curve with its parameter `m` shifted by `delta`.
  shifted_curve <- function(j, m, delta) {
    shifted <- term_pars[j, ]
    shifted[m] <- shifted[m] + delta
    suppressWarnings(
      design_matrix(x, shifted, family = family, unit_area = TRUE)[, 1]
    )
  }

  columns <- list()
  penalty <- numeric(0)
  for (j in which(weights != 0)) {
    columns[[length(columns) + 1]] <- X[, j]
    penalty <- c(penalty, alpha)
    for (m in seq_len(n_par)) {
      room <- min(term_pars[j, m] - lower[j, m], upper[j, m] - term_pars[j, m])
      if (room <= tolerance) {
        next
      }
      h <- min(step * max(abs(term_pars[j, m]), 1), room)
      slope <- (shifted_curve(j, m, h) - shifted_curve(j, m, -h)) / (2 * h)
      columns[[length(columns) + 1]] <- weights[j] * slope
      penalty <- c(penalty, 0)
    }
  }
  if (intercept) {
    columns[[length(columns) + 1]] <- rep(1, n)
    penalty <- c(penalty, 0)
  }
  if (length(columns) == 0) {
    return(0)
  }

  # Trace of the top-left block of the projection onto the column space of
  # the augmented matrix. Scaling the columns leaves that space unchanged and
  # makes the rank decision insensitive to the units of each parameter.
  augmented <- rbind(
    do.call(cbind, columns),
    diag(sqrt(penalty), nrow = length(penalty))
  )
  norms <- sqrt(colSums(augmented^2))
  augmented <- augmented[, norms > 0, drop = FALSE]
  if (ncol(augmented) == 0) {
    return(0)
  }
  augmented <- sweep(augmented, 2, norms[norms > 0], "/")

  decomposition <- svd(augmented, nv = 0)
  retained <- decomposition$d >
    max(dim(augmented)) * .Machine$double.eps * decomposition$d[1]
  sum(decomposition$u[seq_len(n), retained, drop = FALSE]^2)
}