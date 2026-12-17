# Generate reference values from the R implementation for tests/test_reference.py.
#
# Usage:  Rscript tests/reference/make_reference.R <dir-with-R-sources> [out.json]
# Needs:  jsonlite, nnls, minpack.lm, pracma (and the package's R files).
# NOTE: written without access to R; if `source()` order needs adjusting for your layout, edit below.

args <- commandArgs(trailingOnly = TRUE)
src  <- if (length(args) >= 1) args[1] else "R"
out  <- if (length(args) >= 2) args[2] else file.path(dirname(sub("--file=", "", grep("--file=", commandArgs(), value = TRUE))), "reference.json")

for (f in c("check_inputs.R", "basis.R", "design_matrix.R", "regression.R",
            "adc_bounds.R", "prepare.R", "adc_metrics.R", "adc.R")) {
  source(file.path(src, f))
}

# Deterministic data (no RNG, so Python can rebuild it exactly).
x <- seq(0, 10, length.out = 200)
curve <- function(x, s, m, sd, r, w) {
  c <- adc_basis(x, median_lag = m, sdlog = sd, decay_rate = r, start = s)
  w * c / pracma::trapz(x, c)
}
y <- curve(x, 1.0, 1.5, 0.4, 0.8, 3.0) + curve(x, 5.0, 1.0, 0.3, 1.5, 2.0) + 0.002 * sin(37 * x)

mat  <- function(M) list(dim = dim(M), data = as.vector(M))   # column-major
df   <- function(d) as.list(as.data.frame(d))
ref  <- list(x = x, y = y)

# design matrix and varpro at fixed parameters (raw grid)
pars <- c(1, 1.5, 0.4, 0.8, 5, 1.0, 0.3, 1.5)
ref$pars <- pars
ref$design <- mat(design_matrix(x, pars, family = "adc", unit_area = TRUE))

# normalization
nz <- adc_normalize(x, y)
ref$normalize <- list(x = nz$x, y = nz$y, scaling = nz$scaling)
ref$bounds2 <- unclass(adc_bounds(nz$x, 2, family = "adc", minpeakdistance = 3))[c("lower", "upper")]
pars_n <- c(0.1, 0.15, 0.4, 8, 0.5, 0.1, 0.3, 15)
ref$pars_n <- pars_n
ref$varpro <- list(
  nonneg_noint = varpro(pars_n, nz$x, nz$y, alpha = 0.01, intercept = FALSE, nonnegative = TRUE),
  free_int     = varpro(pars_n, nz$x, nz$y, alpha = 0.01, intercept = TRUE,  nonnegative = FALSE)
)
X <- design_matrix(nz$x, pars_n)
r1 <- ridge(nz$y, X, alpha = 0.01, intercept = FALSE, nonnegative = TRUE)
r2 <- ridge(nz$y, X, alpha = 0.01, intercept = TRUE,  nonnegative = FALSE)
ref$ridge <- list(nonneg_noint = r1, free_int = r2)

# metrics
fitv <- nz$y * 0.9 + 0.01
ref$metrics <- list(
  input = fitv,
  plain  = adc_metrics(nz$y, fitv),
  params = adc_metrics(nz$y, fitv, n_params = 3, edf = 2.5)
)

# full fits
start <- data.frame(start = c(0.05, 0.45), median_lag = c(0.12, 0.09),
                    sdlog = c(0.4, 0.3), decay_rate = c(8, 14))
fit_given <- adc(x, y, start = start)
fit_auto  <- adc(x, y, n_terms = 2)
pack <- function(f) list(coefficients = df(f$coefficients), edf = f$edf, sse = f$sse,
                         intercept = f$intercept, fitted = f$fitted.values, start = df(f$start))
ref$fit_given <- pack(fit_given)
ref$fit_auto  <- pack(fit_auto)

jsonlite::write_json(ref, out, auto_unbox = TRUE, digits = NA, na = "string")
message("wrote ", out)
