/* C version of gscn.SplatField._fit_local: every splat solves its own weighted least-squares problem on the training
 * rows it covers, through the pseudo-inverse of G = W^T F from a symmetric eigendecomposition.
 *
 * Bit-for-bit target: the Python version. It calls the same OpenBLAS / LAPACK routines that numpy calls (numpy's own
 * libopenblas64_, ILP64), in the same order and with the same arguments, and sums the trace with numpy's pairwise
 * summation. Splats are independent, so they are solved in parallel (OpenMP) without changing any number.
 */
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

typedef int64_t blasint;
enum { RowMajor = 101, ColMajor = 102 };
enum { NoTrans = 111, Trans = 112 };

extern void cblas_dgemm64_(int order, int ta, int tb, blasint M, blasint N, blasint K, double alpha, const double *A,
                           blasint lda, const double *B, blasint ldb, double beta, double *C, blasint ldc);
extern void cblas_dgemv64_(int order, int trans, blasint M, blasint N, double alpha, const double *A, blasint lda,
                           const double *X, blasint incX, double beta, double *Y, blasint incY);
extern double cblas_ddot64_(blasint n, const double *x, blasint incx, const double *y, blasint incy);
extern void dsyevd_64_(const char *jobz, const char *uplo, const blasint *n, double *A, const blasint *lda, double *w,
                       double *work, const blasint *lwork, blasint *iwork, const blasint *liwork, blasint *info,
                       size_t ljobz, size_t luplo);

/* numpy's pairwise summation (numpy/core/src/umath/loops_utils.h.src), stride in elements */
static double pairwise_sum(const double *a, int64_t n, int64_t s)
{
    if (n < 8) {
        double res = 0.;
        for (int64_t i = 0; i < n; i++) res += a[i * s];
        return res;
    } else if (n <= 128) {
        double r[8], res;
        int64_t i;
        for (int j = 0; j < 8; j++) r[j] = a[j * s];
        for (i = 8; i < n - (n % 8); i += 8)
            for (int j = 0; j < 8; j++) r[j] += a[(i + j) * s];
        res = ((r[0] + r[1]) + (r[2] + r[3])) + ((r[4] + r[5]) + (r[6] + r[7]));
        for (; i < n; i++) res += a[i * s];
        return res;
    } else {
        int64_t n2 = n / 2;
        n2 -= n2 % 8;
        return pairwise_sum(a, n2, s) + pairwise_sum(a + n2 * s, n - n2, s);
    }
}

/* d must be 1 (one output; the Python wrapper keeps several outputs in Python).
 * idx: N*k splat indices (int64); F: N*k*p features; a: N*k weights; Y: N*d targets;
 * act: K*p (1 = the splat may use that feature column); coef (out): K*p*d, zero-initialised by the caller.
 * Returns 0, or the LAPACK info of the first failing splat. */
int fit_local(int64_t K, int64_t N, int64_t k, int64_t p, int64_t d, const int64_t *idx, const double *F,
              const double *a, const double *Y, const uint8_t *act, double ridge, double rcond, int threads,
              double *coef)
{
    const int64_t R = N * k;
    int64_t *cnt = calloc(K + 1, sizeof(int64_t)), *order = malloc(R * sizeof(int64_t));
    for (int64_t r = 0; r < R; r++) cnt[idx[r] + 1]++;
    for (int64_t j = 0; j < K; j++) cnt[j + 1] += cnt[j];
    {   /* stable counting sort of the rows by splat (= np.argsort(kind="stable")) */
        int64_t *pos = malloc(K * sizeof(int64_t));
        memcpy(pos, cnt, K * sizeof(int64_t));
        for (int64_t r = 0; r < R; r++) order[pos[idx[r]]++] = r;
        free(pos);
    }
    int err = 0;
#pragma omp parallel num_threads(threads)
    {
        int64_t cap = 0;
        double *Fj = NULL, *Wj = NULL, *Ys = NULL;
        double *G = malloc(p * p * sizeof(double)), *A = malloc(p * p * sizeof(double)), *w = malloc(p * sizeof(double));
        double *Vk = malloc(p * p * sizeof(double)), *b = malloc(p * d * sizeof(double)), *t = malloc(p * d * sizeof(double));
        double *c = malloc(p * d * sizeof(double));
        int64_t *cols = malloc(p * sizeof(int64_t));
#pragma omp for schedule(dynamic, 4)
        for (int64_t j = 0; j < K; j++) {
            const int64_t nj = cnt[j + 1] - cnt[j];
            if (nj == 0) continue;
            int64_t q = 0;
            for (int64_t col = 0; col < p; col++) if (act[j * p + col]) cols[q++] = col;
            if (nj > cap) {
                cap = nj;
                Fj = realloc(Fj, cap * p * sizeof(double)); Wj = realloc(Wj, cap * p * sizeof(double));
                Ys = realloc(Ys, cap * d * sizeof(double));
            }
            /* Fj = Ff[sel][:, act] and Wj = Fj * af[sel, None] are Fortran-ordered in numpy (boolean column index);
               here they are stored transposed, Fj[c * nj + i] = Fj_numpy[i, c] (q x nj, row-major) */
            for (int64_t i = 0; i < nj; i++) {
                const int64_t r = order[cnt[j] + i];
                for (int64_t c2 = 0; c2 < q; c2++) {
                    Fj[c2 * nj + i] = F[r * p + cols[c2]];
                    Wj[c2 * nj + i] = Fj[c2 * nj + i] * a[r];
                }
                for (int64_t e = 0; e < d; e++) Ys[i * d + e] = Y[(r / k) * d + e];
            }
            /* G = Wj.T @ Fj: numpy's gemm with Wj.T C-contiguous and Fj Fortran-ordered */
            cblas_dgemm64_(RowMajor, NoTrans, Trans, q, q, nj, 1.0, Wj, nj, Fj, nj, 0.0, G, q);
            if (ridge != 0.0) {
                const double tr = pairwise_sum(G, q, q + 1);   /* np.trace: pairwise sum of the diagonal */
                const double add = ridge * tr / (double)q;
                for (int64_t i = 0; i < q; i++) G[i * q + i] += add;
            }
            /* np.linalg.eigh(G), UPLO='L': dsyevd on the column-major copy, lower triangle */
            for (int64_t i = 0; i < q; i++)
                for (int64_t jj = 0; jj < q; jj++) A[i + jj * q] = G[i * q + jj];
            blasint n_ = q, lda = q, lwork = -1, liwork = -1, info = 0, iwq = 0;
            double wq = 0;
            dsyevd_64_("V", "L", &n_, A, &lda, w, &wq, &lwork, &iwq, &liwork, &info, 1, 1);
            lwork = (blasint)wq; liwork = iwq;
            double *work = malloc((lwork > 0 ? lwork : 1) * sizeof(double));
            blasint *iwork = malloc((liwork > 0 ? liwork : 1) * sizeof(blasint));
            dsyevd_64_("V", "L", &n_, A, &lda, w, work, &lwork, iwork, &liwork, &info, 1, 1);
            free(work); free(iwork);
            if (info != 0) {
#pragma omp critical
                if (!err) err = (int)info;
                continue;
            }
            /* keep = w > rcond * max(w[-1], 1e-300) */
            const double top = w[q - 1] >= 1e-300 ? w[q - 1] : 1e-300;   /* Python's max(w[-1], 1e-300) */
            const double thr = rcond * top;
            int64_t nk = 0;
            for (int64_t e = 0; e < q; e++) if (w[e] > thr) nk++;
            /* V[:, keep] is Fortran-ordered in numpy: stored here as its transpose Vk (nk x q, row-major) */
            {
                int64_t cc = 0;
                for (int64_t e = 0; e < q; e++) if (w[e] > thr) {
                    for (int64_t i = 0; i < q; i++) Vk[cc * q + i] = A[i + e * q];
                    cc++;
                }
            }
            /* b = Wj.T @ Y[sel // k];  t = V[:, keep].T @ b;  c = (V[:, keep] / w[keep]) @ t */
            /* b = Wj.T @ y (gemv, Wj.T C-contiguous); t = V[:, keep].T @ b (gemv, C-contiguous);
               c = (V[:, keep] / w[keep]) @ t (gemv, Fortran-ordered matrix) */
            cblas_dgemv64_(RowMajor, NoTrans, q, nj, 1.0, Wj, nj, Ys, 1, 0.0, b, 1);
            if (nk == 1) {
                /* one kept eigenvector: numpy's matmul treats (1 x q) @ (q x 1) as a dot product and
                   (q x 1) @ (1 x 1) as an elementwise product */
                t[0] = cblas_ddot64_(q, Vk, 1, b, 1);
                for (int64_t e = 0; e < q; e++) if (w[e] > thr) {
                    for (int64_t i = 0; i < q; i++) c[i] = (Vk[i] / w[e]) * t[0];
                    break;
                }
            } else if (nk > 1) {
                cblas_dgemv64_(RowMajor, NoTrans, nk, q, 1.0, Vk, q, b, 1, 0.0, t, 1);
                int64_t cc = 0;
                for (int64_t e = 0; e < q; e++) if (w[e] > thr) {
                    for (int64_t i = 0; i < q; i++) Vk[cc * q + i] /= w[e];
                    cc++;
                }
                cblas_dgemv64_(RowMajor, Trans, nk, q, 1.0, Vk, q, t, 1, 0.0, c, 1);
            } else {
                for (int64_t i = 0; i < q; i++) c[i] = 0.0;
            }
            for (int64_t c2 = 0; c2 < q; c2++)
                for (int64_t e = 0; e < d; e++) coef[(j * p + cols[c2]) * d + e] = c[c2 * d + e];
        }
        free(Fj); free(Wj); free(Ys); free(G); free(A); free(w); free(Vk); free(b); free(t); free(c); free(cols);
    }
    free(cnt); free(order);
    return err;
}
