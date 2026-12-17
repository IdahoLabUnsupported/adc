# Copyright 2026, Battelle Energy Alliance, LLC. All Rights Reserved.

# Comparison of ADC with other curve-fitting procedures ------------------------
#
# Everything in this file other than base/stats and the package's own functions
# is a *suggested* dependency (mgcv, ggplot2, RhpcBLASctl). Each is checked with
# requireNamespace() at the point of use, so the package does not require them
# to install or load.

utils::globalVariables(".data")

.cmp_labels <- c(
  spline = "Spline", gam = "GAM", scasm = "scasm", fft = "FFT"
)

.cmp_colors <- c(
  ADC = "#D55E00", Spline = "#0072B2", GAM = "#009E73",
  scasm = "#CC79A7", FFT = "#56B4E9"
)

# Line types and point shapes, so methods in a shared panel stay distinguishable
# without relying on color.
.cmp_linetypes <- c(
  ADC = "solid", Spline = "dashed", GAM = "dotted",
  scasm = "dotdash", FFT = "twodash"
)

.cmp_shapes <- c(
  ADC = 16, Spline = 17, GAM = 15, scasm = 18, FFT = 3
)

#' Compare ADC with Other Curve-Fitting Methods
#'
#' Fits ADC and a set of alternative smoothers to the same `(x, y)` data and
#' reports the same metrics for each, using a common measure of model
#' complexity (effective degrees of freedom, `edf`). Two comparisons are made:
#' each method at its own selected complexity, and each method forced to the
#' `edf` of the ADC fit. Optionally, the matched comparison is repeated over a
#' range of ADC term counts to trace RMSE against `edf`.
#'
#' Copyright 2026, Battelle Energy Alliance, LLC. All Rights Reserved.
#'
#' @param x,y Strictly increasing grid and responses, as for [adc()].
#' @param n_terms Number of ADC terms, passed to [adc()]. Ignored if `adc_fit`
#'   is given.
#' @param adc_fit An existing [adc()] fit to use instead of fitting one. Its
#'   timing is then reported as `NA`.
#' @param adc_args A list of further arguments for [adc()], such as
#'   `list(intercept = TRUE)`.
#' @param methods Which comparison methods to fit: any of `"spline"`, `"gam"`,
#'   `"scasm"`, and `"fft"`. `"gam"` and `"scasm"` need the `mgcv` package
#'   (`scasm()` needs a recent version).
#' @param constraint The shape constraint for `scasm()`, as the `xt` argument of
#'   `s(bs = "sc")`. Default `"+"` (non-negative).
#' @param k_factor The GAM and `scasm()` basis dimension is
#'   `ceiling(k_factor * spline_df)`, capped at `length(x) %/% 2`.
#' @param fourier_sizes Odd Fourier basis sizes searched by GCV. The default is
#'   `seq(11, min(301, n %/% 2), by = 10)`.
#' @param frontier_terms Optional integer vector of ADC term counts. If given,
#'   ADC is refit for each and the competitors in `frontier_methods` are fit at
#'   the resulting `edf`.
#' @param frontier_methods Methods included in the frontier. `"scasm"` is slow
#'   and is left out by default.
#' @param reps Number of repeated fits for timing the fast methods (spline and
#'   GAM). ADC is fit once, and `scasm()` and the Fourier selection
#'   `slow_reps` times.
#' @param slow_reps See `reps`.
#' @param acf_lag_max Maximum lag for the residual autocorrelation.
#' @param single_thread Pin BLAS and OpenMP to one thread while timing, if the
#'   `RhpcBLASctl` package is installed.
#'
#' @return An object of class `adc_compare`, a list with:
#' \describe{
#'   \item{selected, matched}{Data frames with one row per method and columns
#'     `method`, `edf`, `rmse`, `rel_error`, `ccc`, `aic`, `roughness`,
#'     `tv_ratio`, `turning_points`, and `seconds`.}
#'   \item{frontier}{`NULL`, or a data frame with the same columns plus
#'     `setting` (the ADC term count), over `frontier_terms`.}
#'   \item{fitted}{A list with `selected` and `matched`, each a named list of
#'     fitted values.}
#'   \item{acf}{Residual autocorrelations (lags 1 and up) with the 95% band
#'     `ci`, for both fits.}
#'   \item{data}{The `x` and `y` used.}
#'   \item{settings}{Basis dimensions and sizes that were used.}
#'   \item{adc}{The ADC fit.}
#' }
#'
#' @details
#' Metrics are computed by [adc_metrics()], called with each method's `edf`
#' (see that function for the full set, which also includes `max_error`,
#' `bic`, `gcv`, and `mae`). The comparison tables report:
#' * `rmse`: root mean squared error.
#' * `rel_error`: relative error, `sqrt(sum(r^2) / sum(y^2))`.
#' * `ccc`: Lin's concordance correlation coefficient between `y` and the
#'   fitted values.
#' * `aic`: Gaussian AIC from the effective degrees of freedom,
#'   `n * log(mse) + 2 * edf`. Constants are dropped, so values are only
#'   comparable between methods fit to the same `y`.
#' * `roughness`: dimensionless integrated squared curvature of the fitted
#'   curve, `sum(f'' ^ 2 * dx)` from second divided differences, with `x`
#'   rescaled to 0 to 1 and the fit divided by `diff(range(y))`.
#' * `tv_ratio`: total variation of the fitted values divided by their range
#'   (1 for a monotone curve; larger values mean more travel up and down).
#' * `turning_points`: number of local maxima and minima of the fitted values
#'   (flat steps below 1e-6 of the fitted range are ignored).
#' * `seconds`: median wall-clock fit time, including any internal selection
#'   step.
#'
#' The effective degrees of freedom are the trace of the hat matrix:
#' `fit$edf` for ADC (linearized at the solution), `smooth.spline()$df` for the
#' spline, `sum(fit$edf)` for the mgcv models (approximate for `scasm()` when
#' constraints are active), and the rank for the Fourier fit.
#'
#' For the matched comparison the spline uses `smooth.spline(df = )`. The GAM
#' and `scasm()` smoothing parameter is searched until the model `edf` is
#' closest to the target, and the Fourier basis uses the nearest odd size.
#' Reported times for the GAM and `scasm()` exclude the smoothing-parameter
#' search.
#'
#' The Fourier basis is the constant plus sine and cosine pairs with period
#' `diff(range(x))`, so no extra package is needed.
#'
#' @seealso [adc_compare_plot()], [adc()]
#'
#' @examples
#' \dontrun{
#' x <- 1:200
#' y <- 3 * dnorm(x, 60, 10) + 2 * dnorm(x, 140, 15)
#' cmp <- adc_compare(x, y, n_terms = 2)
#' cmp
#' adc_compare_plot(cmp, "fit")
#' }
#'
#' @export
adc_compare <- function(x, y, n_terms = NULL, adc_fit = NULL,
                        adc_args = list(),
                        methods = c("spline", "gam", "scasm", "fft"),
                        constraint = "+", k_factor = 2,
                        fourier_sizes = NULL,
                        frontier_terms = NULL,
                        frontier_methods = c("spline", "gam", "fft"),
                        reps = 10, slow_reps = 3, acf_lag_max = 50,
                        single_thread = TRUE) {
  all_methods <- names(.cmp_labels)
  methods <- match.arg(methods, all_methods, several.ok = TRUE)
  methods <- all_methods[all_methods %in% methods]
  frontier_methods <- match.arg(frontier_methods, all_methods,
                                several.ok = TRUE)
  frontier_methods <- all_methods[all_methods %in% frontier_methods]

  check_vector(x, y)
  if (is.null(adc_fit) && is.null(n_terms)) {
    stop("Supply either `n_terms` or `adc_fit`.", call. = FALSE)
  }
  if (!is.list(adc_args)) {
    stop("`adc_args` must be a list.", call. = FALSE)
  }
  check_scalar(k_factor, "k_factor")

  used <- c(methods, if (!is.null(frontier_terms)) frontier_methods)
  if (any(c("gam", "scasm") %in% used)) {
    .cmp_require("mgcv", "for the \"gam\" and \"scasm\" methods")
  }
  if ("scasm" %in% used && !"scasm" %in% getNamespaceExports("mgcv")) {
    stop("`mgcv::scasm()` is not available; update mgcv or drop \"scasm\".",
         call. = FALSE)
  }

  if (single_thread && requireNamespace("RhpcBLASctl", quietly = TRUE)) {
    blas_before <- RhpcBLASctl::blas_get_num_procs()
    omp_before <- RhpcBLASctl::omp_get_max_threads()
    RhpcBLASctl::blas_set_num_threads(1)
    RhpcBLASctl::omp_set_num_threads(1)
    on.exit({
      RhpcBLASctl::blas_set_num_threads(blas_before)
      RhpcBLASctl::omp_set_num_threads(omp_before)
    }, add = TRUE)
  }

  n <- length(y)
  if (is.null(fourier_sizes)) {
    top <- min(301, n %/% 2)
    fourier_sizes <- if (top >= 11) seq(11, top, by = 10) else
      seq(3, max(3, top), by = 2)
  }
  if (any(fourier_sizes %% 2 == 0) || any(fourier_sizes >= n)) {
    stop("`fourier_sizes` must be odd and smaller than length(x).",
         call. = FALSE)
  }

  ctx <- list(
    x = x, y = y, n = n, xn = (x - min(x)) / diff(range(x)),
    data = data.frame(x = x, y = y),
    constraint = constraint, fourier_sizes = fourier_sizes
  )

  # ADC ------------------------------------------------------------------
  if (is.null(adc_fit)) {
    adc_run <- .cmp_timed(
      do.call(adc, c(list(x, y, n_terms = n_terms), adc_args)), reps = 1
    )
  } else {
    adc_run <- list(value = adc_fit, seconds = NA_real_)
  }
  adc_model <- adc_run$value
  adc_edf <- adc_model$edf

  # The spline is always fit: its df sets the GAM and scasm basis dimension.
  spline_run <- .cmp_timed(stats::smooth.spline(x, y), reps = reps)
  ctx$k_basis <- as.integer(
    min(ceiling(k_factor * spline_run$value$df), n %/% 2)
  )

  # Selected complexity ----------------------------------------------------
  selected <- list(ADC = list(
    fitted = adc_model$fitted.values, edf = adc_edf, seconds = adc_run$seconds
  ))
  for (m in methods) {
    selected[[.cmp_labels[[m]]]] <- switch(
      m,
      spline = list(
        fitted = as.numeric(stats::fitted(spline_run$value)),
        edf = spline_run$value$df, seconds = spline_run$seconds
      ),
      gam = .cmp_from_mgcv(.cmp_timed(.cmp_gam_model(ctx), reps = reps)),
      scasm = .cmp_from_mgcv(
        .cmp_timed(.cmp_scasm_model(ctx), reps = slow_reps)
      ),
      fft = {
        run <- .cmp_timed({
          size <- .cmp_fourier_select(ctx)
          fit <- .cmp_fourier_fit(ctx, size)
          fit$n_basis <- size
          fit
        }, reps = slow_reps)
        list(fitted = run$value$fitted, edf = run$value$rank,
             seconds = run$seconds, n_basis = run$value$n_basis)
      }
    )
  }

  # Matched complexity -----------------------------------------------------
  matched <- list(ADC = selected$ADC)
  for (m in methods) {
    matched[[.cmp_labels[[m]]]] <- .cmp_at_edf(
      m, adc_edf, ctx, reps = .cmp_reps(m, reps, slow_reps)
    )
  }

  tables <- lapply(list(selected = selected, matched = matched), function(l) {
    do.call(rbind, lapply(names(l), function(nm) {
      .cmp_score(nm, y, l[[nm]]$fitted, l[[nm]]$edf, l[[nm]]$seconds, ctx$xn)
    }))
  })

  # Frontier ---------------------------------------------------------------
  frontier <- NULL
  if (!is.null(frontier_terms)) {
    rows <- list()
    for (k in frontier_terms) {
      fit_k <- tryCatch(
        do.call(adc, c(list(x, y, n_terms = k), adc_args)),
        error = function(e) NULL
      )
      if (is.null(fit_k)) next
      rows[[length(rows) + 1]] <- cbind(
        .cmp_score("ADC", y, fit_k$fitted.values, fit_k$edf, NA_real_,
                   ctx$xn),
        setting = k
      )
      for (m in frontier_methods) {
        fit_m <- tryCatch(
          .cmp_at_edf(m, fit_k$edf, ctx, reps = 1),
          error = function(e) NULL
        )
        if (is.null(fit_m)) next
        rows[[length(rows) + 1]] <- cbind(
          .cmp_score(.cmp_labels[[m]], y, fit_m$fitted, fit_m$edf, NA_real_,
                     ctx$xn),
          setting = k
        )
      }
    }
    if (length(rows) > 0) {
      frontier <- do.call(rbind, rows)
      rownames(frontier) <- NULL
    }
  }

  fitted_out <- list(
    selected = lapply(selected, `[[`, "fitted"),
    matched = lapply(matched, `[[`, "fitted")
  )
  acf_out <- rbind(
    .cmp_acf(y, fitted_out$selected, "selected", acf_lag_max),
    .cmp_acf(y, fitted_out$matched, "matched", acf_lag_max)
  )

  structure(
    list(
      selected = tables$selected, matched = tables$matched,
      frontier = frontier, fitted = fitted_out, acf = acf_out,
      data = list(x = x, y = y),
      settings = list(
        k_basis = ctx$k_basis,
        fourier_basis = selected$FFT$n_basis,
        fourier_max = max(fourier_sizes),
        edf_target = adc_edf
      ),
      adc = adc_model
    ),
    class = "adc_compare"
  )
}

#' @export
print.adc_compare <- function(x, digits = 3, ...) {
  cat("Selected complexity\n")
  print(.cmp_round(x$selected, digits), row.names = FALSE)
  cat("\nMatched to the ADC edf (", round(x$settings$edf_target, 2), ")\n",
      sep = "")
  print(.cmp_round(x$matched, digits), row.names = FALSE)
  if (!is.null(x$frontier)) {
    cat("\nFrontier: ", nrow(x$frontier), " fits (see adc_compare_plot).\n",
        sep = "")
  }
  invisible(x)
}

#' Plot an ADC Comparison
#'
#' Plots the output of [adc_compare()]: the fitted curves, the autocorrelation
#' of the residuals, or RMSE against effective degrees of freedom.
#'
#' Copyright 2026, Battelle Energy Alliance, LLC. All Rights Reserved.
#'
#' @param object An `adc_compare` object.
#' @param type `"fit"` (observed and fitted curves, one panel per method),
#'   `"acf"` (residual autocorrelation by lag with the 95% band), or
#'   `"frontier"` (RMSE against `edf`; needs `frontier_terms` in
#'   [adc_compare()]).
#' @param which Use the `"selected"` or the `"matched"` fits (ignored for
#'   `"frontier"`).
#' @param dates Optional vector, the same length as `x`, used for the horizontal
#'   axis of `type = "fit"` (for example, dates).
#'
#' @return A `ggplot` object, so further layers and scales can be added. The
#'   `ggplot2` package is required.
#'
#' @seealso [adc_compare()]
#' @export
adc_compare_plot <- function(object, type = c("fit", "acf", "frontier"),
                             which = c("selected", "matched"),
                             dates = NULL) {
  .cmp_require("ggplot2", "to plot comparisons")
  if (!inherits(object, "adc_compare")) {
    stop("`object` must come from `adc_compare()`.", call. = FALSE)
  }
  type <- match.arg(type)
  which <- match.arg(which)
  gg <- asNamespace("ggplot2")

  base_theme <- gg$theme_minimal(base_size = 11) +
    gg$theme(
      panel.grid.minor = gg$element_blank(),
      strip.text = gg$element_text(face = "bold", hjust = 0),
      legend.position = "top"
    )

  if (type == "frontier") {
    if (is.null(object$frontier)) {
      stop("Set `frontier_terms` in `adc_compare()` to plot the frontier.",
           call. = FALSE)
    }
    df <- object$frontier
    df$method <- factor(df$method, levels = names(.cmp_colors))
    return(
      gg$ggplot(df, gg$aes(x = .data$edf, y = .data$rmse,
                           color = .data$method, linetype = .data$method,
                           shape = .data$method)) +
        gg$geom_line(linewidth = 0.6) +
        gg$geom_point(size = 2.2) +
        gg$scale_color_manual(values = .cmp_colors, name = NULL,
                              drop = TRUE) +
        gg$scale_linetype_manual(values = .cmp_linetypes, name = NULL,
                                 drop = TRUE) +
        gg$scale_shape_manual(values = .cmp_shapes, name = NULL,
                              drop = TRUE) +
        gg$labs(x = "Effective degrees of freedom", y = "RMSE") +
        base_theme +
        gg$theme(legend.key.width = ggplot2::unit(1.6, "cm"))
    )
  }

  fits <- object$fitted[[which]]
  methods <- names(fits)

  if (type == "acf") {
    df <- object$acf[object$acf$fit == which, ]
    df$method <- factor(df$method, levels = methods)
    ci <- df$ci[1]
    return(
      gg$ggplot(df, gg$aes(x = .data$lag, color = .data$method)) +
        gg$geom_hline(yintercept = 0, color = "grey50", linewidth = 0.3) +
        gg$geom_hline(yintercept = c(-ci, ci), linetype = "dashed",
                      color = "grey60", linewidth = 0.3) +
        gg$geom_linerange(gg$aes(ymin = 0, ymax = .data$acf),
                          linewidth = 0.6) +
        gg$facet_wrap("method", ncol = 1) +
        gg$scale_color_manual(values = .cmp_colors, guide = "none") +
        gg$labs(x = "Lag", y = "Residual autocorrelation") +
        base_theme
    )
  }

  n <- length(object$data$y)
  axis_values <- if (is.null(dates)) object$data$x else dates
  if (length(axis_values) != n) {
    stop("`dates` must have the same length as `x`.", call. = FALSE)
  }
  df <- data.frame(
    x = rep(axis_values, length(methods)),
    observed = rep(object$data$y, length(methods)),
    fitted = unlist(fits, use.names = FALSE),
    method = factor(rep(methods, each = n), levels = methods)
  )
  gg$ggplot(df, gg$aes(x = .data$x)) +
    gg$geom_line(gg$aes(y = .data$observed), color = "grey70",
                 linewidth = 0.35) +
    gg$geom_line(gg$aes(y = .data$fitted, color = .data$method),
                 linewidth = 0.5) +
    gg$facet_wrap("method", ncol = 1) +
    gg$scale_color_manual(values = .cmp_colors, guide = "none") +
    gg$labs(x = NULL, y = "Response") +
    base_theme
}

# Internal helpers --------------------------------------------------------

.cmp_require <- function(pkg, why) {
  if (!requireNamespace(pkg, quietly = TRUE)) {
    stop("Package '", pkg, "' is required ", why, ". Install it with ",
         "install.packages(\"", pkg, "\").", call. = FALSE)
  }
  invisible(TRUE)
}

# Evaluate `expr` `reps` times; return the last value and the median elapsed
# time (wall-clock, since CPU time can exceed it under multithreading).
.cmp_timed <- function(expr, reps = 1) {
  expr <- substitute(expr)
  env <- parent.frame()
  seconds <- numeric(reps)
  value <- NULL
  for (i in seq_len(reps)) {
    seconds[i] <- system.time(value <- eval(expr, env))[["elapsed"]]
  }
  list(value = value, seconds = stats::median(seconds))
}

.cmp_reps <- function(method, reps, slow_reps) {
  switch(method, spline = , gam = reps, scasm = , fft = slow_reps)
}

# Smoothness of a fitted curve, from its values on the grid. `xn` is x rescaled
# to 0 to 1 and the fit is scaled by the range of the observed y, so
# `roughness` is dimensionless and comparable across data sets.
.cmp_smoothness <- function(xn, fitted, y_range) {
  n <- length(fitted)
  h <- diff(xn)
  scaled <- fitted / y_range
  slope <- diff(scaled) / h
  width <- (h[-1] + h[-(n - 1)]) / 2
  curvature <- diff(slope) / width
  f_range <- diff(range(fitted))

  steps <- diff(fitted)
  steps[abs(steps) <= 1e-6 * f_range] <- 0
  direction <- sign(steps)
  direction <- direction[direction != 0]

  list(
    roughness = sum(curvature^2 * width),
    tv_ratio = if (f_range > 0) sum(abs(diff(fitted))) / f_range else NA_real_,
    turning_points = sum(diff(direction) != 0)
  )
}

# One row of comparison metrics, from adc_metrics() with the method's edf, plus
# smoothness measures of the fitted curve.
.cmp_score <- function(method, y, fitted, edf, seconds, xn) {
  m <- adc_metrics(y, fitted, edf = edf)
  s <- .cmp_smoothness(xn, fitted, diff(range(y)))
  data.frame(
    method = method,
    edf = m$edf,
    rmse = m$rmse,
    rel_error = m$rel_error,
    ccc = m$ccc,
    aic = m$aic,
    roughness = s$roughness,
    tv_ratio = s$tv_ratio,
    turning_points = s$turning_points,
    seconds = seconds,
    stringsAsFactors = FALSE
  )
}

.cmp_round <- function(df, digits) {
  df[-1] <- round(df[-1], digits)
  df
}

.cmp_acf <- function(y, fitted_list, label, lag_max) {
  do.call(rbind, lapply(names(fitted_list), function(m) {
    a <- stats::acf(y - fitted_list[[m]], lag.max = lag_max, plot = FALSE)
    data.frame(
      method = m, fit = label,
      lag = as.numeric(a$lag)[-1], acf = as.numeric(a$acf)[-1],
      ci = stats::qnorm(0.975) / sqrt(length(y)),
      stringsAsFactors = FALSE
    )
  }))
}

# mgcv models --------------------------------------------------------------

.cmp_formula <- function(ctx, constrained) {
  rhs <- if (constrained) {
    sprintf(
      "s(x, k = %d, bs = \"sc\", xt = %s) - 1", ctx$k_basis,
      paste(deparse(ctx$constraint), collapse = "")
    )
  } else {
    sprintf("s(x, k = %d, bs = \"bs\")", ctx$k_basis)
  }
  stats::as.formula(paste("y ~", rhs), env = asNamespace("mgcv"))
}

.cmp_gam_model <- function(ctx, sp = NULL) {
  mgcv::gam(.cmp_formula(ctx, FALSE), data = ctx$data, method = "REML",
            sp = sp)
}

.cmp_scasm_model <- function(ctx, sp = NULL) {
  scasm <- getExportedValue("mgcv", "scasm")
  scasm(.cmp_formula(ctx, TRUE), data = ctx$data, sp = sp)
}

.cmp_from_mgcv <- function(run) {
  list(
    fitted = as.numeric(stats::fitted(run$value)),
    edf = sum(run$value$edf),
    seconds = run$seconds
  )
}

# Smoothing parameter at which the model's edf is closest to `target`.
.cmp_match_sp <- function(model_fun, ctx, target, interval = c(-8, 8)) {
  gap <- function(log_sp) {
    abs(sum(model_fun(ctx, sp = 10^log_sp)$edf) - target)
  }
  10^stats::optimize(gap, interval, tol = 0.05)$minimum
}

# Fourier regression ---------------------------------------------------------

# Constant plus sine/cosine pairs with period diff(range(x)); `n_basis` is odd.
.cmp_fourier_fit <- function(ctx, n_basis) {
  harmonics <- seq_len((n_basis - 1) / 2)
  angle <- outer(2 * pi * ctx$xn, harmonics)
  design <- cbind(1, sin(angle), cos(angle))
  fit <- stats::lm.fit(design, ctx$y)
  list(fitted = as.numeric(fit$fitted.values), rank = fit$rank)
}

.cmp_fourier_select <- function(ctx) {
  sizes <- ctx$fourier_sizes
  gcv <- vapply(sizes, function(k) {
    fit <- .cmp_fourier_fit(ctx, k)
    ctx$n * sum((ctx$y - fit$fitted)^2) / (ctx$n - fit$rank)^2
  }, numeric(1))
  sizes[which.min(gcv)]
}

# Fit one method at a target edf ------------------------------------------------

.cmp_at_edf <- function(method, target, ctx, reps = 1) {
  switch(
    method,
    spline = {
      run <- .cmp_timed(
        stats::smooth.spline(ctx$x, ctx$y, df = target), reps = reps
      )
      list(fitted = as.numeric(stats::fitted(run$value)),
           edf = run$value$df, seconds = run$seconds)
    },
    gam = {
      sp <- .cmp_match_sp(.cmp_gam_model, ctx, target)
      .cmp_from_mgcv(.cmp_timed(.cmp_gam_model(ctx, sp), reps = reps))
    },
    scasm = {
      sp <- .cmp_match_sp(.cmp_scasm_model, ctx, target)
      .cmp_from_mgcv(.cmp_timed(.cmp_scasm_model(ctx, sp), reps = reps))
    },
    fft = {
      size <- max(1, 2 * floor(target / 2) + 1)
      run <- .cmp_timed(.cmp_fourier_fit(ctx, size), reps = reps)
      list(fitted = run$value$fitted, edf = run$value$rank,
           seconds = run$seconds)
    }
  )
}