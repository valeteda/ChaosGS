"""The frozen v4 (v4.py, unchanged; PROTOCOL_V4.md) on the units the HD-CGS paper already reports, so that the paper
can give v4's numbers beside v3's everywhere. Post hoc: these units existed before the freeze, but v4 was developed on
development seeds only (V4_PLAN.md), none of them; v4's claims rest on its confirmation (v4_confirm.jsonl). Units where
v4 is v3 by construction (noisy units, measured series, lattices, Kuramoto--Sivashinsky, the shell model) are not run.

    python highdim/v4_paper.py map <kind> <d> <ic> | network <system> <site> <seed> | flow l96 <seed>
    -> highdim/results/v4_paper.jsonl (each row marked paper = true)
"""
import os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
os.environ.setdefault("V4_OUT", os.path.join(HERE, "results", "v4_paper.jsonl"))

# the paper's units (run_remaining.py groups confirm, v2ext, v3conf, ext3, ext5)
PAPER = {}
for _k in ("lozi", "henon"):
    for _d in (5, 10, 20, 50, 100, 200):
        PAPER[(_k, _d)] = (20, 21, 22)                      # v2's confirmation and its extension
    for _d in (10, 20, 100):
        PAPER[(_k, _d)] = PAPER[(_k, _d)] + (30,)           # v3's confirmation
PAPER[("mg", 100)] = (20, 21, 22, 30)
PAPER[("mg", 30)] = (20, 21, 22)
PAPER[("l96x", 40)] = (1, 2)                                # EXTENSION_V3.md
for _D in (3, 4, 5):
    PAPER[("kinkd", _D)] = (1, 2, 3)                        # EXTENSION_V5.md
for _s in ("gcm_logistic", "gcm_tent", "rand_tent"):
    PAPER[(_s, None)] = (0, 1, 2)                           # seed 0: the exploration; seeds 1-2: EXTENSION_V3.md
PAPER[("l96", None)] = (3, 4, 5, 6)                         # the flow seeds of v2's and v3's confirmations

import v4


def paper_allowed(family, ic, d=None):
    if not any(k[0] == family and ic in v for k, v in PAPER.items()):
        raise SystemExit(f"{family} {ic} is not one of the paper's units")
    import subprocess
    h = subprocess.run(["git", "-C", os.path.dirname(HERE), "log", "-1", "--format=%H", "--", "highdim/PROTOCOL_V4.md"],
                       capture_output=True, text=True).stdout.strip()
    if not h:
        raise SystemExit("PROTOCOL_V4.md is not committed: v4 is not frozen")


_write = v4.write
v4.allowed = paper_allowed
v4.write = lambda res: _write(dict(res, paper=True))

if __name__ == "__main__":
    a = sys.argv[1:]
    if a[0] == "map":
        assert (a[1], int(a[2])) in PAPER and int(a[3]) in PAPER[(a[1], int(a[2]))], "not one of the paper's map units"
        v4.run_map(a[1], int(a[2]), int(a[3]))
    elif a[0] == "network":
        v4.run_network(a[1], int(a[2]), int(a[3]))
    elif a[0] == "flow" and a[1] == "l96":
        v4.run_flow_l96(int(a[2]))
    else:
        sys.exit(__doc__)
