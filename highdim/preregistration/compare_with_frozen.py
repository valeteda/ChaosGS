"""Compare this repository's code with the code frozen at the four freeze commits of the second paper (frozen_code/).

    python highdim/preregistration/compare_with_frozen.py            # the final rule, frozen again (ffda1718)
    python highdim/preregistration/compare_with_frozen.py 99561f4    # or any of 99561f4 b98a898b 3b225990 ffda1718

Step 1 (exact): every file in frozen_code/<commit>/ must have the git blob hash that provenance/<commit>.txt records
for that freeze commit, or be listed in provenance/edits.txt (files edited after the freeze, with both hashes).
Step 2 (code): each frozen file is compared with its counterpart in this repository after
removing comments, docstrings and the lines that put folders on Python's path, and after mapping the modules renamed
for publication (RENAMES below). "same code" means the two parse to the same program. Needs git.
"""
import ast, os, re, subprocess, sys
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
RENAMES = {"confirm_v2_ext": "hd_references", "confirm_v2": "hd_base", "confirm_v3": "hd_rule", "confirm_v0": "hd_select",
           "ext3": "baselines_esn", "ext4": "baselines_hd_flows", "ext6": "baselines_neural", "v4": "hdcgs",
           "channels_v3": "channels", "chaossplat_v2": "splat_composite", "chaossplat_v3": "splat_gated",
           "v4_model": "cgs_model", "v4_candidates": "model_parts", "multiview_v3": "multiview"}
PATH_LINE = re.compile(r"\s*(import os as _os, sys as _sys|_sys\.path \+=)")


def code(path, rename=False):
    lines = [l for l in open(path).read().split("\n") if not PATH_LINE.match(l) and not l.rstrip().endswith("# repo layout")]
    tree = ast.parse("\n".join(lines))
    for n in ast.walk(tree):
        if isinstance(n, (ast.Module, ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)) and n.body \
                and isinstance(n.body[0], ast.Expr) and isinstance(getattr(n.body[0], "value", None), ast.Constant) \
                and isinstance(n.body[0].value.value, str):
            n.body = n.body[1:] or [ast.Pass()]
    s = ast.unparse(tree)
    if rename:
        for a, b in RENAMES.items():
            s = re.sub(r"\b%s\b" % a, b, s)
    return s


commit = sys.argv[1] if len(sys.argv) > 1 else "ffda1718"
base = os.path.join(HERE, "frozen_code", commit)
hashes = {}
for line in open(os.path.join(HERE, "provenance", commit + ".txt")):
    if line.strip() and not line.startswith("#"):
        h, p = line.split(maxsplit=1); hashes[p.strip()] = h
edits = {}
for line in open(os.path.join(HERE, "provenance", "edits.txt")):
    if line.strip() and not line.startswith("#"):
        hn, ho, p = line.split(maxsplit=2); edits[p.strip()] = (hn, ho)
index = {}
for d, _, fs in os.walk(ROOT):
    if ".git" in d or "preregistration" in d:
        continue
    for f in fs:
        if f.endswith(".py"):
            index.setdefault(f, []).append(os.path.join(d, f))
exact = same = total = edited = 0
for d, _, fs in sorted(os.walk(base)):
    for f in sorted(fs):
        total += 1
        fp = os.path.join(d, f); rel = os.path.relpath(fp, base)
        h = subprocess.run(["git", "hash-object", fp], capture_output=True, text=True, check=True).stdout.strip()
        ok = hashes.get(rel) == h; exact += ok
        ed = not ok and edits.get(rel) == (h, hashes.get(rel)); edited += ed
        name = RENAMES.get(f[:-3], f[:-3]) + ".py"
        cands = index.get(name, [])
        match = [c for c in cands if code(c) == code(fp, rename=True)]
        same += bool(match)
        where = os.path.relpath(match[0], ROOT) if match else (
            "code differs: " + ", ".join(os.path.relpath(c, ROOT) for c in cands) if cands else "not in this repository")
        print(f"{'freeze hash ok' if ok else 'edited (edits)' if ed else 'HASH MISMATCH '}  {rel:42s} {'same code: ' if match else ''}{where}")
print(f"\nfreeze {commit}: {exact} of {total} frozen files match the freeze hashes" + (f", {edited} edited after the freeze as recorded in provenance/edits.txt" if edited else "")
      + f"; {same} have the same code in this repository")
