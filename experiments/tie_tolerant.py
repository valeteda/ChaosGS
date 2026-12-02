"""Tie-tolerant selection for the gated composite.

Every validation choice that took the raw minimum now prefers the simpler or default option unless a candidate is
better by more than the project's own margin convention, TT = 0.8 (PARSIMONY in kinked_splats and MARGIN in
probe_composite already use 0.8). Among near-ties (within 1/TT of the best) the simplest is taken. The aim is that
choices decided by differences below the validation noise stop flipping between machines and seeds. Applied by
recompiling patched copies of the functions into their own modules; no file on disk is changed. Each replaced
snippet must match exactly once, or install() fails.

Choice points changed (rule: switch from the default only if better by more than 20%; among near-ties the simplest):
  gscn.search_dim          proxy window search: the smallest stable window within 1/TT of the best
  gscn.train               window refinement and full-fit window checks: move only if better than TT x current
  kinked_splats.kinkify    hinge configuration among trials: the fewest hinges within 1/TT of the best
  kinked_splats._select_cv the same in the cross-validation fallback
  probe_composite.fit_composite  global window: m* unless another is better than TT x m*'s; median over gated only if
                           better than TT x gated; the low-support variant only if its CV is below TT x
  splat_gated.fit_v3     composite model vs SVD candidates: the composite model unless an SVD candidate is below TT x its
                           validation; among SVD candidates the smallest (k, L) within 1/TT of the best; neural patch
                           only if it cuts the region's validation MSE below TT x
Unchanged: gscn.fit_splat_field's configuration, round and guard selection.
"""
import os as _os, sys as _sys
_sys.path += [_os.path.normpath(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "..", _d)) for _d in ('src', 'experiments')]
import inspect, sys

TT = 0.8
MEDIAN_DEFAULT = False  # variant: in fit_composite the median of windows is the default; gated must beat it by 20%


def _tt_pick(cands, score, complexity):
    """The simplest candidate whose score is within 1/TT of the best; ties broken by score."""
    cands = list(cands)
    best = min(score(c) for c in cands)
    pool = [c for c in cands if score(c) <= best / TT]
    return min(pool, key=lambda c: (complexity(c), score(c)))


def _patch(module, func_name, replacements):
    src = inspect.getsource(getattr(module, func_name))
    for old, new in replacements:
        n = src.count(old)
        assert n == 1, f"{module.__name__}.{func_name}: snippet found {n} times: {old[:70]!r}"
        src = src.replace(old, new)
    module.__dict__["_tt_pick"], module.__dict__["TT"] = _tt_pick, TT
    exec(compile(src, f"<tie_tolerant:{module.__name__}.{func_name}>", "exec"), module.__dict__)


def install():
    import gscn, kinked_splats, probe_composite, probe_candidate, splat_composite, splat_gated
    _patch(gscn, "search_dim", [
        ("    return min(stable, key=scores.get), scores",
         "    return _tt_pick(stable, scores.get, lambda m: m), scores")])
    _patch(gscn, "train", [
        ("            if not (v2 < v and 1 in _stability_filter([r, r2_])):\n                break\n            model, m, v, r = cand, m + 1, v2, r2_",
         "            if not (v2 < TT * v and 1 in _stability_filter([r, r2_])):\n                break\n            model, m, v, r = cand, m + 1, v2, r2_"),
        ("                if not (v2 < v and 1 in _stability_filter([r, r2_])):\n                    break\n                model, m, v, r, moved",
         "                if not (v2 < TT * v and 1 in _stability_filter([r, r2_])):\n                    break\n                model, m, v, r, moved")])
    _patch(kinked_splats, "kinkify", [
        ("    key = min(trials, key=lambda t: trials[t][0])\n    if trials[key][0] > PARSIMONY * plain_v:",
         "    key = _tt_pick(trials, lambda t: trials[t][0],\n                   lambda t: (int(trials[t][2].sum()), t[1], 0 if t[0] == model.local_ridge else 1))\n    if trials[key][0] > PARSIMONY * plain_v:")])
    _patch(kinked_splats, "_select_cv", [
        ("    key = min(scores, key=lambda t: scores[t][0])",
         "    key = _tt_pick(scores, lambda t: scores[t][0], lambda t: (t[0], t[1] or 0))")])  # larger R switches more hinges on
    _patch(probe_composite, "fit_composite", [
        ("            if cv_score(kb, X, y) < cv_score(models[1], X, y):",
         "            if cv_score(kb, X, y) < TT * cv_score(models[1], X, y):"),
        ("    m_glob = min(windows, key=lambda m: err[m].mean())",
         "    m_glob = min(windows, key=lambda m: err[m].mean())\n    if not err[m_glob].mean() < TT * err[m0].mean():\n        m_glob = m0"),
        ('    mix.mode = "median" if e_median < e_gated else "gated"',
         ('    mix.mode = "gated" if e_gated < TT * e_median else "median"' if MEDIAN_DEFAULT
          else '    mix.mode = "median" if e_median < TT * e_gated else "gated"'))])
    _patch(splat_gated, "fit_v3", [
        ("        i = min(ok, key=lambda j: v[j])",
         "        svd_ok = [j for j in ok if j > 0]\n"
         "        i = 0 if 0 in ok else min(ok, key=lambda j: v[j])\n"
         "        if svd_ok:\n"
         "            js = _tt_pick(svd_ok, lambda j: v[j], lambda j: (cands[j][1].V.shape[1], cands[j][1].m))\n"
         "            if 0 not in ok or v[js] < TT * v[0]:\n"
         "                i = js"),
        ("            if best is not None:",
         "            if best is not None and binfo[\"patch_val\"] < TT * binfo[\"patch_val_plain\"]:")])
    # the gated composite and the composite import fit_composite by name: point them at the patched version
    splat_composite.fit_composite = probe_composite.fit_composite
    probe_candidate.kinkify = kinked_splats.kinkify  # imported by name there; _hinges looks it up in probe_candidate
    return True
