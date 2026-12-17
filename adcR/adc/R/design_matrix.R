# Copyright 2026, Battelle Energy Alliance, LLC. All Rights Reserved.

#' Build an ADC Design Matrix
#'
#' Builds a matrix whose columns are [adc_basis()] curves (or [emg_basis()]
#' curves), one per term in `pars`.
#'
#' Copyright 2026, Battelle Energy Alliance, LLC. All Rights Reserved.
#'
#' @param x A numeric vector of at least two finite, strictly increasing
#'   grid points, in physical units.
#' @param pars A numeric vector of the nonlinear parameters, stacked term by
#'   term in the order given by [adc_par_names()] and used by
#'   [adc_bounds()]. For `family = "adc"` each term is
#'   `(start, median_lag, sdlog, decay_rate)`. For
#'   `family = "emg"` each term is
#'   `(xmedian, sd, decay_rate)`. The values are validated
#'   by the basis functions.
#' @param family Either `"adc"` (lognormal accumulation, the default) or
#'   `"emg"` (normal accumulation).
#' @param unit_area If `TRUE` (the default), each column is divided by its
#'   trapezoid area over `x`, so every column has unit area and the linear
#'   weights are comparable across terms. If `FALSE`, the raw basis values
#'   are returned. The area is that of the curve over the grid only, so
#'   with `TRUE` the weights depend on the extent of `x`, although the
#'   nonlinear parameters do not.
#'
#' @return A matrix with `length(x)` rows and one column per term, with
#'   column names `term1`, `term2`, and so on. A term whose curve has
#'   (numerically) zero area on the grid becomes a column of zeros, with a
#'   warning.
#'
#' @examples
#' x <- seq(0, 100, by = 1)
#' # Two ADC terms: (start, median_lag, sdlog, decay_rate).
#' X <- design_matrix(x, c(5, 10, 0.35, 0.05, 50, 15, 0.25, 0.1))
#' dim(X)
#'
#' @export
design_matrix <- function(x, pars, family = c("adc", "emg"),
                          unit_area = TRUE) {
  family <- match.arg(family)

  if (!is.numeric(x) || length(x) < 2L || any(!is.finite(x)) ||
      any(diff(x) <= 0)) {
    stop("`x` must be a finite, strictly increasing numeric vector of ",
         "length at least 2.", call. = FALSE)
  }
  if (!is.logical(unit_area) || length(unit_area) != 1L ||
      is.na(unit_area)) {
    stop("`unit_area` must be TRUE or FALSE.", call. = FALSE)
  }
  n_par <- length(adc_par_names(family))
  if (!is.numeric(pars) || length(pars) == 0L || any(!is.finite(pars)) ||
      length(pars) %% n_par != 0L) {
    stop("`pars` must be a non-empty vector of finite numbers whose ",
         "length is a multiple of ", n_par, " for family \"", family,
         "\".", call. = FALSE)
  }

  term_pars <- matrix(pars, ncol = n_par, byrow = TRUE)
  n_terms <- nrow(term_pars)
  span <- x[length(x)] - x[1L]
  dx <- diff(x)

  columns <- vapply(
    seq_len(n_terms),
    function(i) {
      p <- term_pars[i, ]
      col <- if (family == "adc") {
        adc_basis(x, start = p[1L], median_lag = p[2L],
                  sdlog = p[3L], decay_rate = p[4L])
      } else {
        emg_basis(x, xmedian = p[1L], sd = p[2L],
                  decay_rate = p[3L])
      }
      if (!unit_area) return(col)

      area <- sum(dx * (col[-1L] + col[-length(col)]) / 2)
      if (!is.finite(area) ||
          area <= .Machine$double.eps * span * max(col)) {
        warning("Term ", i, " has zero area on the grid; its column is ",
                "set to zero.", call. = FALSE)
        return(numeric(length(x)))
      }
      col / area
    },
    numeric(length(x))
  )

  columns <- matrix(columns, nrow = length(x), ncol = n_terms)
  colnames(columns) <- paste0("term", seq_len(n_terms))
  columns
}