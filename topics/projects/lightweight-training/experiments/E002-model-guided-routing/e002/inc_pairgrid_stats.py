"""Z4. Paired quality screening of two-state grids and tests of content-based grouping."""
import argparse
from pathlib import Path
import shlex
import sys

from . import inc_compact_stats as compact, inc_regrid_stats as grid
from .config import digest
from .inc_account import table
from .inc_fuse import require
from .runlog import write_json

MODES = ("a", "f", "r", "p", "q", "w")
CONTRASTS = (("f", "r"), ("f", "p"), ("p", "q"), ("f", "w"))
ORDER = ("q", "r", "p", "f")
GAINS = {"batch_hit10": .03, "within_auc": .01}
TASKS = ("V_type", "V_location", "N_type", "N_location")


def load(root):
    return compact.load(root, study="pairgrid", modes=MODES)


def screening(decisions, paired):
    """Separate the short-arm priority from the stronger claim of a content advantage."""
    passed = {}
    for m in MODES[1:]:
        rows = [z for z in decisions if z["mode"] == m]
        expected = {(s, k) for s in grid.SUPPORTS for k in compact.LIMITS}
        require(len(rows) == len(expected) and {(z["support"], z["metric"]) for z in rows} == expected
                and all(z["reference"] == grid.name(z["support"], "a") for z in rows), "decision coverage")
        passed[m] = all(z["passed"] for z in rows)
    preferred = next((m for m in ORDER if passed[m]), None)
    index = {(z["support"], z["mode"], z["reference"], z["metric"]): z for z in paired}
    require(len(index) == len(paired), "duplicate paired estimate")
    checks, claims = [], {}
    for m, blind, refs in (("f", "r", ("r", "p")), ("p", "q", ("q",))):
        # One metric must pass on all reference arms and both supports.
        gains = set(GAINS)
        tasks_ok = True
        for r in refs:
            for s in grid.SUPPORTS:
                for k in (*GAINS, *TASKS):
                    z = index[s, m, grid.name(s, r), k]
                    limit = GAINS.get(k, -.02)
                    ok = z["contrast"] >= limit-1e-12
                    if k in GAINS:
                        ok = ok and z["lo"] > 0
                        if not ok:
                            gains.discard(k)
                    elif not ok:
                        tasks_ok = False
                    checks.append(dict(z, limit=limit, positive_lower_required=int(k in GAINS), passed=int(ok)))
        eligible = passed[m] and not passed[blind]
        claims[m] = dict(blind=blind, eligible=eligible, tasks_passed=tasks_ok, gain_metrics=sorted(gains),
                         supported=eligible and tasks_ok and bool(gains))
    return checks, dict(point_criteria_both_supports=passed, preferred=preferred, content=claims,
                        w_only=preferred is None and passed["w"], none_passed=not any(passed.values()))


def summarize(data, old, draws=grid.DRAWS):
    out = compact.summarize(data, old, draws, modes=MODES, contrasts=CONTRASTS)
    out["advantage"], screen = screening(out["decision"], out["paired"])
    return out, screen


def run(root, out):
    require(__debug__ and not out.exists() and out.parent == root/"summary", "new private destination")
    hashes, manifest, data, old = load(root)
    records, screen = summarize(data, old)
    out.mkdir()
    for stem, rows in records.items():
        table(out/(stem+".csv"), rows)
    write_json(out/"audit.json", dict(command=shlex.join(sys.orig_argv), manifest=manifest, n=compact.SIZES[manifest],
        inputs=hashes, sha={f.name:digest(f) for f in sorted(out.glob("*.csv"))},
        modules={str(p):digest(p) for p in (__file__, compact.__file__, grid.__file__, grid.stats.__file__,
                 grid.camera.__file__, grid.audit.__file__, grid.geom.__file__, grid.fuse.__file__)},
        draws=grid.DRAWS, seed=grid.SEED, contrasts=CONTRASTS, priority=ORDER, **screen,
        primary="Eight M8 point criteria per support vs a. Preferred is the first passing short arm. "
                "w is full length. No latency inference. Rates are fractions.",
        calibration="Paired product bootstrap, 95% percentile intervals. Batch m uses the other 17 products' "
                    "normals per batch, strict >. Refit each draw, including a-only donors for fixed. "
                    "Tiny uses full donor cuts. within_auc pools batches per product. Unprefixed hit10/fp10 "
                    "and hit5/fp5 pool batches for calibration. hits/fp are first-token Yes.",
        changes="Main and flips compare to a. Details and strata also include the four signed contrasts at "
                "batch m 10%. Added fp is an additional alarm. Missing location questions are excluded.",
        advantage="Content eligibility requires passing both supports and the matching blind arm failing. "
                  "One gain metric must clear the point margin and have positive lower bound on both supports "
                  "against every required reference. Each V/N type/location contrast must be >= -0.02. "
                  "f vs w is diagnostic only."))
    print(out, {k:len(v) for k,v in records.items()}, screen)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    run(args.root.resolve(strict=True), args.out.resolve())
