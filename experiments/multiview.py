"""Multi-view averaging on the gated composite's long-window path (the model should not depend on the view).

The true map is view-invariant (any valid embedding is a smooth relabelling of the attractor), but a finite learner
makes view-specific errors. Averaging views cancels part of them. Pilot (pilot_multiview.py, Rossler): the mean of the
top-3 SVD views and a lagged view beat the gated composite's single best view by 5% and 8%.

Rule (replaces the gated composite's single choice among the composite model and the SVD candidates). Candidates: the composite model, the gated composite's SVD
candidates, and lagged delay views (m, tau) in LAG_VIEWS with span <= 49. Every closed-loop-stable candidate whose
validation MSE is within 1/TT of the best (TT = 0.8, the project's margin) enters; the prediction is their mean. A
view much worse on validation never enters: on series3 the SVD views validate at ~0.12 against the composite model's
~4e-16, so series3 is unchanged by construction. Applied by patching splat_gated.fit_v3 in memory; no file changed.
"""
import os as _os, sys as _sys
_sys.path += [_os.path.normpath(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "..", _d)) for _d in ('src', 'experiments')]
import numpy as np

TT = 0.8
LAG_VIEWS = [(m, tau) for m in (5, 6, 7) for tau in (6, 8, 10, 12) if (m - 1) * tau <= 48]


class LagView:
    """A splat field on lagged windows (x_t, x_{t-tau}, ...), usable with consecutive-window histories (m = span + 1)."""
    def __init__(self, field, mm, tau):
        self.field, self.mm, self.tau, self.m = field, mm, tau, (mm - 1) * tau + 1

    def predict(self, H):
        H = np.atleast_2d(np.asarray(H, float))
        return np.asarray(self.field.predict(H[:, [j * self.tau for j in range(self.mm)]])).reshape(-1)


class ViewMean:
    def __init__(self, views):
        self.views, self.m = views, max(v.m for v in views)

    def predict(self, H):
        H = np.atleast_2d(np.asarray(H, float))
        return np.mean([np.asarray(v.predict(H[:, :v.m])).reshape(-1) for v in self.views], 0)


def fit_lag_views(tr, va):
    import gscn
    from bench_common import GSCN_CONFIG
    out = []
    for mm, tau in LAG_VIEWS:
        span = (mm - 1) * tau
        L = lambda s, t: np.stack([s[t - j * tau] for j in range(mm)], 1)
        ttr, tva = np.arange(span, len(tr) - 1), np.arange(span, len(va) - 1)
        gscn.SEED = 0
        f = gscn.fit_splat_field(L(tr, ttr), tr[ttr + 1], L(va, tva), va[tva + 1], GSCN_CONFIG["rounds"],
                                 GSCN_CONFIG["Kmax"], lambda s: None, clip_radius=None, solver="auto", trend="auto")
        out.append((f"lag m={mm} tau={tau}", LagView(f, mm, tau)))
    return out


def install():
    import splat_gated
    import tie_tolerant as T
    if getattr(splat_gated, "_multiview_installed", False):
        return True
    splat_gated.__dict__["_fit_lag_views"], splat_gated.__dict__["_ViewMean"] = fit_lag_views, ViewMean
    splat_gated.__dict__["_MV_TT"] = TT
    T._patch(splat_gated, "fit_v3", [
        ('        cands = [("composite", comp)] + [(f"svd L={L} k={k}", V2.fit_svd(tr, va, L, k)) for L, k in V2.SVD_GRID]',
         '        cands = [("composite", comp)] + [(f"svd L={L} k={k}", V2.fit_svd(tr, va, L, k)) for L, k in V2.SVD_GRID]'
         ' + _fit_lag_views(tr, va)'),
        ("        i = min(ok, key=lambda j: v[j])\n",
         "        i = min(ok, key=lambda j: v[j])\n"
         "        band = [j for j in ok if v[j] <= v[i] / _MV_TT]\n"
         "        meta['views_averaged'] = [cands[j][0] for j in band]\n"),
        ("        model = cands[i][1]\n",
         "        model = cands[i][1] if len(band) == 1 else _ViewMean([cands[j][1] for j in band])\n")])
    splat_gated._multiview_installed = True
    return True
