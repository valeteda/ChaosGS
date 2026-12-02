# PolyProp (Schotz & Boers 2026; github.com/chroetz/PolyProp) on one fresh unit, through polyprop_wrap.cpp, which
# runs the authors' 512-bit fit and prediction step unchanged. Called by run_polyprop.py; reads <dir>/tr.bin,
# va.bin, te.bin (float64), starts_eval.bin and starts_long.bin (int32, 0-based), writes <dir>/out_*.
#
#   Rscript pp_unit.R <dir> <pmax> <mmax> <cap_long>
#
# The state is the window of the last m values, newest first (the series are scalar; PolyProp is written for full
# states). Monomials of total degree <= q in the m values (the authors' getMonomialExponents), the next state fitted
# by their unregularised normal equations in 512 bits, no normalisation (their 512-bit code has none). PolyProp fixes
# no rule for choosing m and q; as for every baseline here they are chosen by the one-step MSE on the validation
# data: for each m = 1..mmax the degree rises from 1 while the number of monomials is at most pmax and at most half
# the training pairs, until the validation MSE has failed five times in a row to improve on that m's best.
args <- commandArgs(trailingOnly = TRUE)
dir <- args[1]; PMAX <- as.integer(args[2]); MMAX <- as.integer(args[3]); CAP <- as.integer(args[4])
src <- Sys.getenv("POLYPROP_SRC"); wrap <- Sys.getenv("POLYPROP_WRAP")
old <- setwd(src)
source("common_polynomials.R")      # the authors' getMonomialExponents (polynomials.cpp)
source("common_mplapack.R")         # their MPLAPACK compiler flags (~/MPLAPACK)
setwd(old)
Sys.setenv(PKG_CXXFLAGS = paste(Sys.getenv("PKG_CXXFLAGS"), paste0("-I", src), "-O2"))
Rcpp::sourceCpp(wrap, cacheDir = file.path(Sys.getenv("HOME"), ".pp_rcpp_cache"))
stopifnot(pp_precision() == 512)

rd <- function(f, what = "double", size = 8) readBin(file.path(dir, f), what, n = file.size(file.path(dir, f)) / size, size = size)
wr <- function(x, f) writeBin(as.double(x), file.path(dir, f))
tr <- rd("tr.bin"); va <- rd("va.bin"); te <- rd("te.bin")
starts_eval <- rd("starts_eval.bin", "integer", 4); starts_long <- rd("starts_long.bin", "integer", 4)
PATIENCE <- 5L   # degrees without improvement before the search stops (a kink is approximated slowly)
emb <- function(x, m) {            # rows: windows ending at x[m], ..., x[length(x)], newest value first
  idx <- m:length(x)
  matrix(sapply(0:(m - 1), function(j) x[idx - j]), ncol = m)
}

sel <- data.frame()
best <- list(mse = Inf)
t0 <- proc.time()[3]
for (m in 1:MMAX) {
  E <- emb(tr, m)
  # validation windows inside the validation segment only, as every other method's (run_heldout.embed): the segment
  # follows the full training series, not the first n training values, so no window may reach back into tr
  V <- emb(va, m)[seq_len(length(va) - m), , drop = FALSE]; vy <- va[(m + 1):length(va)]
  bm <- Inf; fails <- 0; q <- 0
  repeat {
    q <- q + 1
    p <- choose(m + q, q)
    if (p > PMAX || p > (nrow(E) - 1) / 2) break
    deg <- getMonomialExponents(m, q)
    t1 <- proc.time()[3]
    h <- tryCatch(pp_fit(E, deg), error = function(e) NA)
    if (is.na(h)) { sel <- rbind(sel, data.frame(m = m, q = q, p = p, val_mse = NA, seconds = proc.time()[3] - t1)); break }
    v <- mean((pp_predict(h, V)[, 1] - vy)^2)
    sel <- rbind(sel, data.frame(m = m, q = q, p = p, val_mse = v, seconds = proc.time()[3] - t1))
    cat(sprintf("m=%d q=%d p=%d val %.3e (%.1fs)\n", m, q, p, v, proc.time()[3] - t1))
    if (is.finite(v) && v < best$mse) best <- list(mse = v, m = m, q = q, p = p, h = h)
    if (is.finite(v) && v < bm) { bm <- v; fails <- 0 } else { fails <- fails + 1; if (fails >= PATIENCE) break }
  }
}
fit_seconds <- proc.time()[3] - t0
write.csv(sel, file.path(dir, "out_selection.csv"), row.names = FALSE)
m <- best$m; h <- best$h
cat(sprintf("selected m=%d q=%d p=%d val %.3e; selection %.0fs\n", m, best$q, best$p, best$mse, fit_seconds))

# one-step test predictions at 0-based t = max(32, m-1) .. N-2 (run_models.job's test points)
N <- length(te); E <- emb(te, m)
tt <- max(32, m - 1):(N - 2)
t1 <- proc.time()[3]
pred <- pp_predict(h, E[tt - (m - 1) + 1, , drop = FALSE])[, 1]
pred_seconds <- proc.time()[3] - t1
wr(pred, "out_onestep.bin")
# 20-step closed loop from run_learning_curve.evaluate's windows
H0 <- matrix(sapply(0:(m - 1), function(j) te[starts_eval + 1 - j]), ncol = m)
t1 <- proc.time()[3]
R20 <- pp_rollout(h, H0, 20L, 0L)
roll_seconds <- proc.time()[3] - t1
wr(t(R20), "out_eval.bin")
# rollout until the cumulative R^2 <= 0 (long_rollouts_v4.rollout_sums' windows and rule)
t1 <- proc.time()[3]
L <- pp_rollout_sums(h, te, starts_long, CAP, 50L)
long_seconds <- proc.time()[3] - t1
wr(L$sse, "out_long_sse.bin"); wr(L$sab, "out_long_sab.bin"); wr(L$sy, "out_long_sy.bin"); wr(L$sy2, "out_long_sy2.bin")
writeLines(jsonlite::toJSON(list(m = m, q = best$q, p = best$p, val_mse = best$mse, first_test_index = tt[1],
                                 fit_seconds = fit_seconds, predict_seconds = pred_seconds, predict_queries = length(tt),
                                 rollout_seconds = roll_seconds, long_seconds = long_seconds, long_windows = L$n,
                                 precision_bits = pp_precision()), auto_unbox = TRUE, digits = NA),
           file.path(dir, "out_info.json"))
