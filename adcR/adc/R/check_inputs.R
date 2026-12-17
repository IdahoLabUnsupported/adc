# Copyright 2026, Battelle Energy Alliance, LLC. All Rights Reserved.

# Input validation -------------------------------------------------------------

#' Validate ADC Inputs
#'
#' Checks that `x` is a finite, strictly increasing numeric vector of length 2
#' or more, strictly positive only if `positive = TRUE`, with no value above
#' `max`. If `y` is given, it must be a finite numeric vector the same length
#' as `x`.
#'
#' Copyright 2026, Battelle Energy Alliance, LLC. All Rights Reserved.
#'
#' @param x A numeric vector of grid points.
#' @param y An optional numeric vector of responses paired with `x`.
#' @param max The largest allowed grid point. Default `Inf` (no upper limit).
#' @param positive Require every grid point to be strictly positive? Default
#'   `FALSE`, because grid points are in physical units and may be zero or
#'   negative.
#'
#' @return Invisibly returns `NULL`; raises an error on invalid input.
#'
#' @keywords internal
check_vector <- function(x, y = NULL, max = Inf, positive = FALSE) {
  if (!is.numeric(x) || !is.null(dim(x))) {
    stop(
      "`x` must be a numeric vector (not a matrix, array, or other type).",
      call. = FALSE
    )
  }
  if (length(x) < 2) {
    stop("`x` must be a numeric vector of length >= 2.", call. = FALSE)
  }
  if (any(!is.finite(x))) {
    stop("`x` must contain only finite, non-missing values.", call. = FALSE)
  }
  if (positive && any(x <= 0)) {
    stop("`x` must contain strictly positive values.", call. = FALSE)
  }
  if (any(x > max)) {
    stop("`x` must not contain values above ", max, ".", call. = FALSE)
  }
  if (is.unsorted(x, strictly = TRUE)) {
    stop(
      "`x` must be strictly increasing with no duplicate values.",
      call. = FALSE
    )
  }

  if (!is.null(y)) {
    if (!is.numeric(y) || !is.null(dim(y))) {
      stop(
        "`y` must be a numeric vector (not a matrix, array, or other type).",
        call. = FALSE
      )
    }
    if (any(!is.finite(y))) {
      stop("`y` must contain only finite, non-missing values.", call. = FALSE)
    }
    if (length(x) != length(y)) {
      stop("`x` and `y` must be the same length.", call. = FALSE)
    }
  }

  invisible(NULL)
}


#' Validate a Strictly Positive Scalar
#'
#' Checks that `value` is a single, finite, strictly positive number.
#'
#' Copyright 2026, Battelle Energy Alliance, LLC. All Rights Reserved.
#'
#' @param value The value to check.
#' @param name The argument name used in the error message.
#'
#' @return Invisibly returns `NULL`; raises an error on invalid input.
#'
#' @keywords internal
check_scalar <- function(value, name) {
  if (!is.character(name) || length(name) != 1 || is.na(name)) {
    stop("`name` must be a non-missing character scalar.", call. = FALSE)
  }

  if (!is.numeric(value) || length(value) != 1 || !is.finite(value) ||
        value <= 0) {
    stop(
      "`", name, "` must be a strictly positive, finite numeric scalar.",
      call. = FALSE
    )
  }

  invisible(NULL)
}


#' Validate a Grid-Step Count
#'
#' Checks that `value` is a single positive whole number smaller than `n`, so it
#' can be used as a lag into a grid of length `n`.
#'
#' Copyright 2026, Battelle Energy Alliance, LLC. All Rights Reserved.
#'
#' @inheritParams check_scalar
#' @param n The length of the grid the count indexes into.
#'
#' @return Invisibly returns `NULL`; raises an error on invalid input.
#'
#' @keywords internal
check_steps <- function(value, name, n) {
  check_scalar(value, name)
  if (value != round(value) || value >= n) {
    stop(
      "`", name, "` must be a whole number less than length(x).",
      call. = FALSE
    )
  }

  invisible(NULL)
}


#' Validate a Logical Flag
#'
#' Checks that `value` is a single `TRUE` or `FALSE`.
#'
#' Copyright 2026, Battelle Energy Alliance, LLC. All Rights Reserved.
#'
#' @inheritParams check_scalar
#'
#' @return Invisibly returns `NULL`; raises an error on invalid input.
#'
#' @keywords internal
check_flag <- function(value, name) {
  if (!is.logical(value) || length(value) != 1 || is.na(value)) {
    stop("`", name, "` must be TRUE or FALSE.", call. = FALSE)
  }

  invisible(NULL)
}


#' Validate Scalar Basis Parameters
#'
#' Checks that each named argument is a single finite number, and that those
#' named in `positive` are strictly positive and those named in `nonnegative`
#' are non-negative. Used by [adc_basis()] and [emg_basis()].
#'
#' Copyright 2026, Battelle Energy Alliance, LLC. All Rights Reserved.
#'
#' @param ... Named scalar parameters to check.
#' @param positive Names of parameters that must be strictly positive.
#' @param nonnegative Names of parameters that must be non-negative.
#'
#' @return Invisibly returns `TRUE`; raises an error on invalid input.
#'
#' @keywords internal
check_basis_pars <- function(..., positive = character(0),
                             nonnegative = character(0)) {
  pars <- list(...)
  for (nm in names(pars)) {
    v <- pars[[nm]]
    if (!is.numeric(v) || length(v) != 1L || !is.finite(v)) {
      stop("`", nm, "` must be a single finite number.", call. = FALSE)
    }
    if (nm %in% positive && v <= 0) {
      stop("`", nm, "` must be positive.", call. = FALSE)
    }
    if (nm %in% nonnegative && v < 0) {
      stop("`", nm, "` must be non-negative.", call. = FALSE)
    }
  }
  invisible(TRUE)
}


#' Validate ADC Term Parameters
#'
#' Checks that `pars` is a numeric vector of per-term parameters for `family`,
#' stacked term by term in the order of [adc_par_names()], with finite values
#' that satisfy the sign rules of the basis: `median_lag`, `sdlog` (family
#' `"adc"`) and `sd` (family `"emg"`) strictly positive, `decay_rate`
#' non-negative.
#'
#' Copyright 2026, Battelle Energy Alliance, LLC. All Rights Reserved.
#'
#' @param pars A numeric vector of stacked per-term parameters.
#' @param family Either `"adc"` or `"emg"`.
#' @param name The argument name used in the error messages. Default
#'   `"pars"`.
#'
#' @return Invisibly returns `NULL`; raises an error on invalid input.
#'
#' @keywords internal
check_pars <- function(pars, family = c("adc", "emg"), name = "pars") {
  family <- match.arg(family)
  par_names <- adc_par_names(family)
  if (!is.numeric(pars) || !is.null(dim(pars))) {
    stop(
      "`", name, "` must be a numeric vector (not a matrix, array, or ",
      "other type).",
      call. = FALSE
    )
  }
  if (length(pars) == 0 || length(pars) %% length(par_names) != 0) {
    stop(
      "`", name, "` must have a positive multiple of ", length(par_names),
      " values: (", paste(par_names, collapse = ", "), ") per term.",
      call. = FALSE
    )
  }
  if (any(!is.finite(pars))) {
    stop("`", name, "` must contain only finite values.", call. = FALSE)
  }

  terms <- matrix(pars, ncol = length(par_names), byrow = TRUE,
                  dimnames = list(NULL, par_names))
  positive <- intersect(c("median_lag", "sdlog", "sd"), par_names)
  for (nm in positive) {
    if (any(terms[, nm] <= 0)) {
      stop("`", nm, "` in `", name, "` must be strictly positive.",
           call. = FALSE)
    }
  }
  if (any(terms[, "decay_rate"] < 0)) {
    stop("`decay_rate` in `", name, "` must be non-negative.", call. = FALSE)
  }

  invisible(NULL)
}


#' Validate ADC Starting Values
#'
#' Checks that `start` holds a numeric column for each parameter of `family`
#' (see [adc_par_names()]), all of one common, non-zero length, with values
#' that pass [check_pars()].
#'
#' Copyright 2026, Battelle Energy Alliance, LLC. All Rights Reserved.
#'
#' @param start A data frame or list, as returned by [adc_start()].
#' @param family Either `"adc"` or `"emg"`.
#'
#' @return Invisibly returns `NULL`; raises an error on invalid input.
#'
#' @keywords internal
check_start <- function(start, family = c("adc", "emg")) {
  family <- match.arg(family)
  columns <- adc_par_names(family)
  if (!is.list(start) || !all(columns %in% names(start))) {
    stop(
      "`start` must be a data frame or list with ",
      paste0("`", columns, "`", collapse = ", "),
      " for family \"", family, "\", as returned by `adc_start()`.",
      call. = FALSE
    )
  }
  values <- start[columns]
  sizes <- lengths(values)
  if (!all(vapply(values, is.numeric, logical(1))) || sizes[1] < 1 ||
        any(sizes != sizes[1])) {
    stop(
      "The parameter columns of `start` must be numeric vectors of one ",
      "common, non-zero length.",
      call. = FALSE
    )
  }

  stacked <- as.vector(t(do.call(cbind, unname(values))))
  check_pars(stacked, family, name = "start")
}