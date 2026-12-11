"""Compare the code files of this snapshot with a freeze commit of the development repository, file by file, through
their git blob hashes (the hash git gives a file's content; `git hash-object <file>` computes it).

    python provenance/verify_freeze.py provenance/<commit>.txt

Files were moved into this repository's folders (`provenance/moves.txt` maps the old paths to the new ones), and the
lines added for the new layout end with `# repo layout`. The check removes those lines and hashes the rest, so
"identical" means the file is byte-for-byte the frozen one apart from the added path lines. Prints, for every code file
that existed at the freeze, whether it is identical, differs, or is absent (not needed by this repository). Needs git.
"""
import os, subprocess, sys
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TAG = "# repo layout"
MOVES = [l.split() for l in open(os.path.join(ROOT, "provenance", "moves.txt")) if l.strip() and not l.startswith("#")]


def new_path(path):
    for old, new in MOVES:
        if path == old or path.startswith(old + "/"):
            return new + path[len(old):]
    return path


def blob(f):
    lines = open(f, "rb").read().split(b"\n")
    kept = b"\n".join(l for l in lines if not l.rstrip().endswith(TAG.encode()))
    return subprocess.run(["git", "hash-object", "--stdin"], input=kept, capture_output=True, check=True).stdout.decode().strip()


same, diff, absent, tagged = [], [], [], 0
for line in open(sys.argv[1]):
    if line.startswith("#") or not line.strip():
        continue
    h, path = line.split(maxsplit=1); path = path.strip()
    f = os.path.join(ROOT, new_path(path))
    if not os.path.exists(f):
        absent.append(path); continue
    tagged += TAG.encode() in open(f, "rb").read()
    (same if blob(f) == h else diff).append(path)
print(f"identical: {len(same)} ({tagged} with added layout lines)   differ: {len(diff)}   absent from this snapshot: {len(absent)}")
for p in diff:
    print("  differs:", p)
