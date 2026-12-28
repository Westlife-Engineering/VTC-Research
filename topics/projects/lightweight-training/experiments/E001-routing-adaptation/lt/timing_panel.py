"""Immutable 448 B1 timing requests derived only from the two E001 design manifests."""
from collections import Counter, defaultdict
from hashlib import sha256
from itertools import permutations
import json
import os
from pathlib import Path
import random

from .score_io import FIELDS, check, load_manifest

LOCKS = {
    "dev1": "688bb78b027d5c9e7b74ff832893d28f587949f1520cf456bf5bf69e3cac8fdc",
    "dev2": "b4ca7277a0595e98c3504deba7f00918db7f052e039119e5734786614c652eb6",
}
PANEL_SHA = "e72f3a8d9a4441ba371ccbc314af6ab444284554d0d3557ced2a8c3b5eb53a94"
SEED = 20261228
CYCLE = ("normal", "visible", "visible", "invisible")


def _sources(root):
    records = []
    for panel, h in LOCKS.items():
        path = root/(panel+".jsonl")
        check(sha256(path.read_bytes()).hexdigest() == h, f"unlocked {panel}")
        files = []
        rows, _, meta = load_manifest(path, FIELDS, files, shot=2)
        check(files[0]["sha256"] == h and meta["groups"] == meta["views"] == 192 and
              meta["role"] == "design" and meta["questions"] == 768, "wrong dev panel")
        records.extend(dict(r, panel=panel) for r in rows)
    for k in ("group_id", "object_id", "view_id", "image_sha256", "rgb_sha256"):
        check(len({r[k] for r in records}) == 384, f"duplicate {k}")
    bank = {}
    for r in records:
        refs = r["support_group_ids"], r["support_view_ids"], r["supports"], r["support_sha256s"]
        check(r["support_role"] == "bank" and bank.setdefault((r["category"],r["camera"]),refs) == refs,
              "camera-specific support mismatch")
    check({r["group_id"] for r in records}.isdisjoint(g for r in records for g in r["support_group_ids"]),
          "reference overlaps query")
    return records


def _slots(records):
    """One question of each kind per product and panel. Set status quotas before camera balancing."""
    quotas = defaultdict(list)
    rng = random.Random(SEED)
    for panel in LOCKS:
        items = [r for r in records if r["panel"] == panel]
        categories = sorted({r["category"] for r in items})
        check(len(categories) == 24, "product count")
        rng.shuffle(categories)
        invisible = Counter(r["category"] for r in items if r["visibility"] == "invisible")
        missing = [c for c in categories if not invisible[c]]
        check(len(missing) <= 1, "infeasible status quotas")
        if missing:
            # Swap one invisible and one normal at the same question position.
            a = missing[0]
            b = next(c for c in categories if invisible[c] >= 2)
            categories.remove(a)
            categories.remove(b)
            categories.insert(0, a)
            categories.insert(3, b)
        for i, cat in enumerate(categories):
            for j, field in enumerate(FIELDS):
                state = CYCLE[(j-i)%4]
                if missing and j == 3 and i in (0,3):
                    state = "normal" if i == 0 else "invisible"
                quotas[panel, cat, state].append(field)
    return quotas


def _select(records):
    """Deterministic coordinate descent over the few admissible choices within each stratum."""
    choices = defaultdict(list)
    for r in records:
        choices[r["panel"],r["category"],r["visibility"]].append(r)
    quotas = _slots(records)
    options = {}
    for group, fields in quotas.items():
        options[group] = list(permutations(choices[group], len(fields)))
        check(options[group], "insufficient candidates")
    rng = random.Random(SEED+1)
    order = list(quotas)
    # Minimize imbalance in camera totals, then by panel, question and state.
    weights = (1000, 100, 20, 10, 1)
    def keys(row, f):
        c = row["camera"]
        return ((0,c),(1,c,row["panel"]),(2,c,f),(3,c,row["visibility"]),(4,c,row["category"]))
    def penalty(counts):
        return sum(weights[k[0]] * n*n for k,n in counts.items())
    best, selected = None, None
    for _ in range(8):
        counts, assigned = Counter(), {}
        for _ in range(6):
            rng.shuffle(order)
            changed = 0
            for group in order:
                old = assigned.get(group, ())
                for f,r in zip(quotas[group], old):
                    counts.subtract(keys(r,f))
                def cost(candidate):
                    local = Counter(k for f,r in zip(quotas[group], candidate) for k in keys(r,f))
                    return sum(weights[k[0]] * n*(2*counts[k]+n) for k,n in local.items())
                candidates = options[group]
                rng.shuffle(candidates)
                use = min(candidates, key=cost)
                if old and cost(old) == cost(use):
                    use = old
                changed += old != use
                for f,r in zip(quotas[group],use):
                    counts.update(keys(r,f))
                assigned[group] = use
            if not changed:
                break
        if best is None or penalty(counts) < best:
            best, selected = penalty(counts), assigned
    columns = {f:[] for f in FIELDS}
    for group, fields in quotas.items():
        for f,r in zip(fields,selected[group],strict=True):
            columns[f].append(dict(r, field=f))
    for column in columns.values():
        rng.shuffle(column)
    return [r for quartet in zip(*columns.values(),strict=True) for r in quartet]


def _warm(records, measured):
    used = {r["group_id"] for r in measured}
    items = [r for r in records if r["group_id"] not in used]
    random.Random(SEED+2).shuffle(items)
    warm, cameras, products = [], Counter(), set()
    for i in range(16):
        field = FIELDS[i%4]
        panel = ("dev1","dev2")[(i//4)%2]
        state = CYCLE[(i%4-i//4)%4]
        candidates = [r for r in items if r["panel"] == panel and r["visibility"] == state
                      and r["category"] not in products]
        r = min(candidates, key=lambda x: cameras[x["camera"]])
        cameras[r["camera"]] += 1
        products.add(r["category"])
        warm.append(dict(r, field=field))
    return warm


def manifest_sha(warm, measured):
    """Bind the exact ordered parent records, assigned question, and phase to one digest."""
    payload = dict(version="timing-v1", parents=LOCKS, seed=SEED, slots=[0], ref_k=[16],
                   warm=warm, measured=measured)
    return sha256(json.dumps(payload, sort_keys=True, separators=(",",":"),
                             allow_nan=False).encode()).hexdigest()


def timing_panel(root=None):
    """Return 16 warm and 192 timed rows, each adding panel and field to the parent row."""
    root = Path(root) if root is not None else Path(os.environ["LT_ROOT"])/"manifests"
    records = _sources(root)
    measured = _select(records)
    warm = _warm(records, measured)
    check((len(warm),len(measured)) == (16,192) and
          len({r["group_id"] for r in warm+measured}) == 208, "overlapping timing groups")
    digest = manifest_sha(warm, measured)
    check(digest == PANEL_SHA, "timing selection or order drift")
    return warm, measured, digest


def arm_order(arms, i, repeat):
    """Rotate a Williams order across queries and repeats. i and repeat are zero-based."""
    n = len(arms)
    check(n > 0 and type(i) is int and i >= 0 and type(repeat) is int and 0 <= repeat < 3,
          "invalid timing order")
    block, field = divmod(i,4)
    order = [0] + [((j+1)//2 if j%2 else -(j//2)) for j in range(1,n)]
    if n%2 and (block//n)%2:
        order.reverse()
    offset = block + field + repeat
    return tuple(arms[(offset+j)%n] for j in order)


def paired_latency(measured, arms, timings, *, draws=2000, seed=SEED):
    """Summarize milliseconds keyed by (question_id, zero-based repeat, arm name).

    Use pooled single-request percentiles. The resampling unit is one physical object
    with its entire 3 x arms timing block. The first arm is the speedup denominator's
    reference time. Check uniqueness before inserting raw records into the mapping.
    """
    import numpy as np

    n = len(measured)
    check(n == 192 and len({r["group_id"] for r in measured}) == n, "need 192 unique workpieces")
    qids = [r["questions"][r["field"]]["question_id"] for r in measured]
    check(len(set(qids)) == n, "duplicate question")
    check(len(arms) and all(isinstance(a,str) and a.strip() for a in arms)
          and len(set(arms)) == len(arms), "invalid arm names")
    check(type(draws) is int and draws > 0 and type(seed) is int and seed >= 0, "draw count or seed")
    keys = [(q, r, a) for q in qids for r in range(3) for a in arms]
    check(set(timings) == set(keys), "missing or unexpected timing")
    check(all(not isinstance(timings[k], bool) and isinstance(timings[k], (float,int,np.floating,np.integer))
              for k in keys), "expected numeric durations")
    values = np.array([timings[k] for k in keys], dtype=np.float64).reshape(n,3,len(arms))
    check(np.isfinite(values).all() and values.min() > 0, "need finite positive milliseconds")

    def percentiles(blocks):
        # [draw, workpiece, repeat, arm] -> [draw, percentile, arm, statistic]
        ms = np.percentile(blocks, [50,95], axis=(1,2), method="linear").transpose(1,0,2)
        return np.stack([ms, ms-ms[:,:,:1], ms[:,:,:1]/ms], axis=-1)

    actual = percentiles(values[None])[0]
    rng = np.random.default_rng(seed)
    reps = []
    for start in range(0, draws, 64):
        counts = min(64, draws-start)
        indices = rng.integers(n, size=(counts,n))
        reps.append(percentiles(values[indices]))
    lo, hi = np.percentile(np.concatenate(reps), [2.5,97.5], axis=0, method="linear")
    rows = []
    for i, a in enumerate(arms):
        for j, name in enumerate(("p50","p95")):
            row = dict(arm=a, percentile=name)
            for k, metric in enumerate(("ms","delta_ms","speedup")):
                for suffix, arr in (("",actual),("_lo",lo),("_hi",hi)):
                    row[metric+suffix] = float(arr[j,i,k])
            rows.append(row)
    return dict(groups=n, repeats=3, requests_per_arm=3*n, base=arms[0], draws=draws, seed=seed, rows=rows)
