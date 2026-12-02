# The wrapper against the authors' unchanged propagate_polynomial_512bit: one-step forecasts from 15 states at three
# window/degree settings must be identical to the last bit. Exits with status 1 otherwise.
#   Rscript bitcheck.R <dir with bt_tr.bin, bt_te.bin>
dir <- commandArgs(trailingOnly = TRUE)[1]
src <- Sys.getenv("POLYPROP_SRC")
old <- setwd(src); source("common_polynomials.R"); source("common_mplapack.R"); setwd(old)
Sys.setenv(PKG_CXXFLAGS = paste(Sys.getenv("PKG_CXXFLAGS"), paste0("-I", src), "-O2"))
Rcpp::sourceCpp(Sys.getenv("POLYPROP_WRAP"), cacheDir = file.path(Sys.getenv("HOME"), ".pp_rcpp_cache"))
stopifnot(pp_precision() == 512)
tr <- readBin(file.path(dir, "bt_tr.bin"), "double", 3000); te <- readBin(file.path(dir, "bt_te.bin"), "double", 5000)
emb <- function(x, m) { idx <- m:length(x); matrix(sapply(0:(m - 1), function(j) x[idx - j]), ncol = m) }
ok <- TRUE
for (cfg in list(c(1, 12), c(2, 6), c(3, 4))) {
  m <- cfg[1]; q <- cfg[2]; deg <- getMonomialExponents(m, q); E <- emb(tr, m)
  h <- pp_fit(E, deg)
  starts <- emb(te, m)[seq(10, 4000, length.out = 15), , drop = FALSE]
  mine <- pp_predict(h, starts)
  theirs <- t(sapply(seq_len(nrow(starts)), function(i) their_propagate(E, starts[i, ], 1L, deg)[1, ]))
  if (m == 1) theirs <- matrix(theirs, ncol = 1)
  same <- identical(mine, theirs); ok <- ok && same
  cat(sprintf("m=%d q=%d p=%d: identical bits %s (max |diff| %g)\n", m, q, nrow(deg), same, max(abs(mine - theirs))))
}
if (!ok) quit(status = 1)
