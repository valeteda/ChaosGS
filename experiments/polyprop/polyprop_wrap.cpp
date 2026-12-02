// A wrapper around the PolyProp authors' 512-bit propagator (github.com/chroetz/PolyProp, workspace/src/
// propagate_polynomial_512bit.cpp), included unchanged below. Their function fits the polynomial and then
// propagates one trajectory, so scoring tens of thousands of test windows would refit it each time. pp_fit runs
// exactly their fit (the same statements: monomial features, Rgemm, Rgemm, Rgesv) once and keeps the coefficients;
// pp_predict and the rollouts apply exactly their prediction step (evaluate_monomials_512bit on one state, Rgemv)
// to many states. their_propagate exposes their unchanged function, so the wrapper can be checked against it.
// The rollouts feed back each forecast rounded to float32, as every model in the comparison is scored.
// [[Rcpp::depends(Rcpp)]]
#include <Rcpp.h>
#include <mpblas_mpfr.h>
#include <mplapack_mpfr.h>
#include <vector>
#include <cmath>
#include "propagate_polynomial_512bit.cpp"   // the authors' file, unchanged

struct PPModel { mplapackint d, p; std::vector<mplapackint> deg; mpreal *b; };
static std::vector<PPModel> MODELS;

// [[Rcpp::export]]
Rcpp::NumericMatrix their_propagate(Rcpp::NumericMatrix ts, Rcpp::NumericVector start, int nPred,
                                    Rcpp::IntegerMatrix degrees) {
    return propagate_polynomial_512bit(ts, start, nPred, degrees, "none");
}

// [[Rcpp::export]]
int pp_fit(Rcpp::NumericMatrix ts, Rcpp::IntegerMatrix degrees) {
    // from propagate_polynomial_512bit, statement for statement, up to the solve
    mplapackint n = ts.nrow();
    mplapackint m = n - 1;
    mplapackint d = ts.ncol();
    mplapackint p = degrees.nrow();
    mplapackint info = -1;
    if (d != degrees.ncol()) Rcpp::stop("dimension mismatch");
    mpreal *inputs = new mpreal[m * d];
    mpreal *outputs = new mpreal[m * d];
    mpreal *features = new mpreal[m * p];
    mplapackint *degrees_values = new mplapackint[p * d];
    for (mplapackint k = 0; k < p; ++k)
        for (mplapackint j = 0; j < d; ++j)
            degrees_values[k + j * p] = degrees(k, j);
    for (mplapackint i = 0; i < m; i++) {
        for (mplapackint j = 0; j < d; j++) {
          inputs[i + j * m] = ts(i, j);
          outputs[i + j * m] = ts(i+1, j);
        }
    }
    evaluate_monomials_512bit(m, d, p, inputs, degrees_values, features);
    mpreal *a = new mpreal[p * p];
    mpreal *b = new mpreal[p * d];
    Rgemm("T", "N", p, p, m, 1, features, m, features, m, 0, a, p);
    Rgemm("T", "N", p, d, m, 1, features, m, outputs, m, 0, b, p);
    mplapackint *ipiv = new mplapackint[p];
    Rgesv(p, d, a, p, ipiv, b, p, info);
    delete[] inputs; delete[] outputs; delete[] features; delete[] a; delete[] ipiv;
    if (info != 0) { delete[] b; delete[] degrees_values; Rcpp::stop("Error: Rgesv failed to compute the solution"); }
    PPModel mod; mod.d = d; mod.p = p; mod.deg.assign(degrees_values, degrees_values + p * d); mod.b = b;
    delete[] degrees_values;
    MODELS.push_back(mod);
    return (int)MODELS.size() - 1;
}

// their prediction step on one state (evaluate_monomials_512bit on a single input, then Rgemv); returns output 0
static double step_one(PPModel &mod, mpreal *current, mpreal *featuresOne, mpreal *next) {
    evaluate_monomials_512bit(1, mod.d, mod.p, current, mod.deg.data(), featuresOne);
    Rgemv("T", mod.p, mod.d, 1, mod.b, mod.p, featuresOne, 1, 0, next, 1);
    double r = next[0];
    return r;
}

// [[Rcpp::export]]
Rcpp::NumericMatrix pp_predict(int h, Rcpp::NumericMatrix X) {
    PPModel &mod = MODELS.at(h);
    mplapackint d = mod.d, N = X.nrow();
    if (X.ncol() != d) Rcpp::stop("dimension mismatch");
    Rcpp::NumericMatrix out(N, d);
    mpreal *cur = new mpreal[d], *nxt = new mpreal[d], *f1 = new mpreal[mod.p];
    for (mplapackint r = 0; r < N; r++) {
        for (mplapackint j = 0; j < d; j++) cur[j] = X(r, j);
        step_one(mod, cur, f1, nxt);
        for (mplapackint j = 0; j < d; j++) out(r, j) = nxt[j];
    }
    delete[] cur; delete[] nxt; delete[] f1;
    return out;
}

// closed loop from N states (rows: newest value first); the newest output is rounded to float32 and fed back,
// the window shifted. mode 0: run_learning_curve.evaluate (non-finite -> 1e6, clipped to +-1e6); mode 1:
// long_rollouts_v4.rollout_sums (non-finite -> 0).
static float feedback(double v, int mode) {
    if (mode == 0) { if (!std::isfinite(v)) v = 1e6; v = std::min(1e6, std::max(-1e6, v)); }
    else if (!std::isfinite(v)) v = 0.0;
    return (float)v;
}

// [[Rcpp::export]]
Rcpp::NumericMatrix pp_rollout(int h, Rcpp::NumericMatrix H0, int steps, int mode) {
    PPModel &mod = MODELS.at(h);
    mplapackint d = mod.d, N = H0.nrow();
    Rcpp::NumericMatrix out(N, steps);
    std::vector<double> w(d);
    mpreal *cur = new mpreal[d], *nxt = new mpreal[d], *f1 = new mpreal[mod.p];
    for (mplapackint r = 0; r < N; r++) {
        for (mplapackint j = 0; j < d; j++) w[j] = H0(r, j);
        for (int s = 0; s < steps; s++) {
            for (mplapackint j = 0; j < d; j++) cur[j] = w[j];
            float y = feedback(step_one(mod, cur, f1, nxt), mode);
            out(r, s) = (double)y;
            for (mplapackint j = d - 1; j > 0; j--) w[j] = w[j - 1];
            w[0] = (double)y;
        }
    }
    delete[] cur; delete[] nxt; delete[] f1;
    return out;
}

// long_rollouts_v4.rollout_sums: per-step sums over the windows until the cumulative R^2 <= 0 (after block steps)
// or cap; te the test series, starts the windows' last known indices (0-based)
// [[Rcpp::export]]
Rcpp::List pp_rollout_sums(int h, Rcpp::NumericVector te, Rcpp::IntegerVector starts, int cap, int block) {
    PPModel &mod = MODELS.at(h);
    mplapackint d = mod.d, N = starts.size();
    std::vector<std::vector<double>> W(N, std::vector<double>(d));
    for (mplapackint r = 0; r < N; r++)
        for (mplapackint j = 0; j < d; j++) W[r][j] = (double)(float)te[starts[r] - j];
    std::vector<double> sse, sab, sy, sy2;
    double c_sse = 0, c_sy = 0, c_sy2 = 0;
    mpreal *cur = new mpreal[d], *nxt = new mpreal[d], *f1 = new mpreal[mod.p];
    for (int hh = 0; hh < cap; hh++) {
        double a = 0, b = 0, c = 0, e2 = 0;
        for (mplapackint r = 0; r < N; r++) {
            for (mplapackint j = 0; j < d; j++) cur[j] = W[r][j];
            float p = feedback(step_one(mod, cur, f1, nxt), 1);
            double y = te[starts[r] + 1 + hh], e = y - (double)p;
            a += e * e; b += std::fabs(e); c += y; e2 += y * y;
            for (mplapackint j = d - 1; j > 0; j--) W[r][j] = W[r][j - 1];
            W[r][0] = (double)p;
        }
        sse.push_back(a); sab.push_back(b); sy.push_back(c); sy2.push_back(e2);
        c_sse += a; c_sy += c; c_sy2 += e2;
        double Nn = (double)N * (hh + 1);
        double cum = 1 - c_sse / (c_sy2 - c_sy * c_sy / Nn);
        if (cum <= 0 && hh + 1 >= block) break;
    }
    delete[] cur; delete[] nxt; delete[] f1;
    return Rcpp::List::create(Rcpp::Named("sse") = sse, Rcpp::Named("sab") = sab, Rcpp::Named("sy") = sy,
                              Rcpp::Named("sy2") = sy2, Rcpp::Named("n") = (int)N);
}

// [[Rcpp::export]]
int pp_precision() { mpreal x = 1; return (int)x.get_prec(); }
