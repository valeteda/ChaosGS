"""Compare this repository's code with the code frozen at development commit d1225e6 (frozen_code/).

    python preregistration/compare_with_frozen.py

Step 1 (exact): every file in frozen_code/ must have the git blob hash that provenance/d1225e6.txt records for the
freeze commit. Step 2 (code): each frozen file is compared with its counterpart in this repository after removing
comments, docstrings and the lines that put folders on Python's path, and after mapping the modules renamed for
publication (RENAMES below). "same code" means the two parse to the same program. Needs git.
"""
import ast, os, re, subprocess, sys
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
RENAMES = {"channels_v3": "channels", "chaossplat_v2": "splat_composite", "chaossplat_v3": "splat_gated",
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


hashes = {}
for line in open(os.path.join(HERE, "provenance", "d1225e6.txt")):
    if line.strip() and not line.startswith("#"):
        h, p = line.split(maxsplit=1); hashes[p.strip()] = h
index = {}
for d, _, fs in os.walk(ROOT):
    if ".git" in d or d.startswith(HERE):
        continue
    for f in fs:
        if f.endswith(".py"):
            index.setdefault(f, []).append(os.path.join(d, f))
exact = same = 0
for d, _, fs in sorted(os.walk(os.path.join(HERE, "frozen_code"))):
    for f in sorted(fs):
        fp = os.path.join(d, f); rel = os.path.relpath(fp, os.path.join(HERE, "frozen_code"))
        h = subprocess.run(["git", "hash-object", fp], capture_output=True, text=True, check=True).stdout.strip()
        ok = hashes.get(rel) == h; exact += ok
        name = RENAMES.get(f[:-3], f[:-3]) + ".py"
        cands = index.get(name, [])
        match = [c for c in cands if code(c) == code(fp, rename=True)]
        same += bool(match)
        where = os.path.relpath(match[0], ROOT) if match else (
            "code differs: " + ", ".join(os.path.relpath(c, ROOT) for c in cands) if cands else "not in this repository")
        print(f"{'freeze hash ok' if ok else 'HASH MISMATCH '}  {rel:45s} {'same code: ' if match else ''}{where}")
total = sum(len(fs) for _, _, fs in os.walk(os.path.join(HERE, "frozen_code")))
print(f"\n{exact} of {total} frozen files match the freeze hashes; {same} have the same code in this repository")
