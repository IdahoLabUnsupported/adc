# Shared test data for the adc package. testthat sources helper-*.R files
# before running any test file.

# Two well-separated lognormal-accumulation peaks, noise-free.
# True medians (start + median_lag): 15 and 67.
make_adc_data <- function(n = 200) {
  x <- seq(0, 100, length.out = n)
  y <- 3 * adc_basis(x, median_lag = 10, sdlog = 0.35,
                     decay_rate = 0.1, start = 5) +
    2 * adc_basis(x, median_lag = 12, sdlog = 0.3,
                  decay_rate = 0.12, start = 55)
  list(x = x, y = y)
}

# Two well-separated EMG-type peaks, noise-free.
# True medians (xmedian): 30 and 70.
make_emg_data <- function(n = 200) {
  x <- seq(0, 100, length.out = n)
  y <- 3 * emg_basis(x, xmedian = 30, sd = 4, decay_rate = 0.10) +
    2 * emg_basis(x, xmedian = 70, sd = 5, decay_rate = 0.12)
  list(x = x, y = y)
}
