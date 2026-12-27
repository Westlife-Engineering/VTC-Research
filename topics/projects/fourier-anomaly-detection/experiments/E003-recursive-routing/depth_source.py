"""D139i. Exact query signatures, parent orders and endpoints for the depth intervention."""
from __future__ import annotations

from collections import Counter
import json
import math
from pathlib import Path
import re
import sys

import depth_plan as plan


ACTIONS = {"H": "X_OO_8_FO", "L": "X_RO_2_FO"}
COMMON = ("id", "role", "sha256", "visual_hash", "position_hash_full", "ids_hash",
          "mask_hash", "grid", "n", "text_rows")
FIELDS = ("score", "yes", "no", "arm", "branch", "action", "order", "selected", "position_hash")
HASH = re.compile("[0-9a-f]{64}")


def config(name="D139i"):
    return dict(name=name, kind="analysis", program="depth_source.py", decision=plan.DOC,
                parents=plan.PARENTS, pred=plan.PARENTS, samples=["A", "calibration"],
                code=["depth_plan.py", "test_depth_source.py", "DEPTH_SOURCE.md", "paired.py"],
                outputs=["choices.jsonl", "summary.json"], reserve_bytes=200_000_000)


def _require(ok, key):
    if not ok:
        raise ValueError(key)


def _valid_hash(x):
    return type(x) is str and HASH.fullmatch(x) is not None


def _finite(*xs):
    return all(type(v) in (int, float) and math.isfinite(v) for v in xs)


def _common(row):
    sid = row["id"]
    _require(type(sid) is str and sid and row["role"] in ("A", "calibration"), sid)
    _require(all(_valid_hash(row[k]) for k in COMMON[2:7]), (sid, "hash"))
    _require(row["grid"] == [24, 24] and row["n"] == 576 and row["text_rows"] == 37, (sid, "grid"))


def _layout(layout, q, row):
    key = row["id"], layout
    _require(set(q) == set(FIELDS) and q["arm"] == plan.LAYOUTS[layout], key)
    b, a = q["branch"], q["action"]
    if layout == "R":
        _require(b in ACTIONS and a == ACTIONS[b], key)
    else:
        _require(b == "single" and a == ("ag" if layout == "A" else "Full"), key)
    order, selected = q["order"], q["selected"]
    k = 0 if layout == "F" else 192
    _require(type(order) is list and type(selected) is list and len(order) == len(selected) == k
             and all(type(i) is int and 0 <= i < 576 for v in (order, selected) for i in v)
             and len(set(order)) == k and sorted(order) == selected, (key, "indices"))
    _require(_valid_hash(q["position_hash"]) and
             (q["position_hash"] == row["position_hash_full"]) == (layout == "F"), (key, "positions"))
    s, y, n = q["score"], q["yes"], q["no"]
    _require(_finite(s, y, n) and max(y, n) <= 0 and s == y-n, (key, "readout"))


def validate(row):
    """Validate the projected record without loading any model, manifest or other evidence."""
    _require(set(row) == {*COMMON, "layouts"}, "index schema")
    _common(row)
    layouts = row["layouts"]
    _require(type(layouts) is dict and layouts.keys() == plan.LAYOUTS.keys(), row["id"])
    for k, q in layouts.items():
        _layout(k, q, row)
    r, a = layouts["R"], layouts["A"]
    same = r["selected"] == a["selected"]
    _require(same == (r["position_hash"] == a["position_hash"]), (row["id"], "positions"))
    if same:
        _require(all(r[k] == a[k] for k in ("score", "yes", "no")), (row["id"], "same layout"))


def load(path, ids):
    """Read only the requested shard into memory. The caller authenticates the file hash."""
    path = Path(path)
    _require(path.is_absolute(), "expected absolute choices path")
    wanted = set(ids)
    seen, out = set(), {}
    with path.open("rb") as src:
        for line in src:
            row = json.loads(line)
            sid = row["id"]
            _require(sid not in seen, (sid, "duplicate"))
            seen.add(sid)
            if sid in wanted:
                validate(row)
                out[sid] = row
    _require(out.keys() == wanted, "missing depth choices")
    return out


def build(samples, streams, stop=lambda: None):
    """Join by identity. R01's two action arms also witness the R69 selected path."""
    _require(streams.keys() == set(plan.PARENTS) and samples, "sources")
    rows, fits = {}, {}
    witnesses = set()
    for layout in ("R", "F", "A"):
        tag = plan.SOURCE[layout]
        arm = plan.LAYOUTS[layout]
        for i, rec in enumerate(streams[tag]):
            if i % 4096 == 0:
                stop()
            if rec["arm"] != arm and not (layout == "F" and rec["arm"] in ACTIONS.values()):
                continue
            sid = rec["id"]
            s = samples[sid]
            key = tag, sid, rec["arm"]
            _require(all(rec[k] == s[k] for k in ("id", "role", "sha256")), key)
            if layout == "R":
                _require(sid not in rows, key)
                rows[sid] = {k: rec[k] for k in COMMON}
                rows[sid]["layouts"] = {}
            row = rows[sid]
            _require(all(rec[k] == row[k] for k in COMMON), (key, "request"))
            layouts = row["layouts"]
            _require((rec["k"], rec["steps"]) == ((576, 0) if rec["arm"] == "Full" else (192, 192)), key)
            if rec["arm"] != arm:
                _require(key not in witnesses and rec["action"] == rec["arm"] and rec["branch"] == "single", key)
                witnesses.add(key)
                r = layouts["R"]
                if r["action"] == rec["arm"]:
                    _require(all(rec[k] == r[k] for k in FIELDS if k not in ("arm", "branch")),
                             (key, "R01 action mismatch"))
                continue
            _require(layout not in layouts, key)
            prod = s["dataset"], s["product"]
            if layout == "R":
                pool, cut = rec["signals"]["pool"], rec["signals"]["cut"]
                _require(_finite(pool, cut) and 0 <= pool <= 128 and rec["gate_arm"] == "r66_typical_uen_mad"
                         and rec["branch"] == ("H" if pool >= cut else "L")
                         and rec["tracks"] == {rec["action"]: 192}, key)
                identity = rec["bank_signature"], rec["fit_sha"], cut
                _require(_valid_hash(identity[0]) and _valid_hash(identity[1]), key)
            elif layout == "A":
                n = 12 if prod == ("MVTec", "toothbrush") else 16
                risk = rec["r"]
                _require(rec["search_n"] == rec["risk_n"] == n and _finite(risk) and
                         0 <= risk == rec["original_r"] <= 1 and
                         math.isclose(2*n*risk, round(2*n*risk), abs_tol=1e-10, rel_tol=0), key)
                identity = rec["bank_signature"]
                _require(_valid_hash(identity), key)
            if layout != "F":
                _require(fits.setdefault((layout, prod), identity) == identity, (key, "inconsistent bank"))
            layouts[layout] = {k:rec[k] for k in FIELDS}
        _require(rows.keys() == samples.keys() and all(layout in row["layouts"] for row in rows.values()), tag)
    _require(len(witnesses) == 2*len(samples), "missing R01 actions")
    for row in rows.values():
        validate(row)
    return rows


def main(path):
    import paired
    import study as st
    path = Path(path)
    state = st.get(path)
    cfg = state["config"]
    _require(cfg == config(state["name"]), "configuration")
    _require(state["samples"] == {k:st.sha(st.manifest(k)) for k in cfg["samples"]}, "manifests")
    samples = paired.manifests(*(st.manifest(k) for k in cfg["samples"]))
    _require(Counter((s["dataset"], s["role"]) for s in samples.values()) ==
             {("MVTec", "A"):865, ("VisA", "A"):1516,
              ("MVTec", "calibration"):2908, ("VisA", "calibration"):6932}, "incomplete input")
    streams = {}
    shared = {}
    for tag, run in zip(cfg["parents"], state["parents"], strict=True):
        root, frozen, status, paths = st.info(tag)
        c = frozen["config"]
        _require(root.name == run and status["receipt"] == state["receipts"][tag]
                 and frozen["samples"] == state["samples"] and c["stage"] == "inference"
                 and (c["size"], c["k"], c["audit"]) == (672, 192, False), tag)
        for k in ("model", "backend", "dtype", "tf32", "readout"):
            _require(shared.setdefault(k, c[k]) == c[k], (tag, k))
        if tag == "R03":
            _require(c["cache_run"] == state["parents"][cfg["parents"].index("R01")], "R03 cache")
        _require(paths and all(Path(f).name == "predictions.jsonl" for f in paths), tag)
        streams[tag] = paired.records(paths)
    values = build(samples, streams, st.check_stop)
    out = path.parent/"out"
    out.mkdir()
    choices = out/"choices.jsonl"
    counts, layout_counts = Counter(), Counter()
    with choices.open("x", encoding="utf-8") as stream:
        for sid, s in samples.items():
            row = values[sid]
            stream.write(json.dumps(row, allow_nan=False, separators=(",", ":")) + "\n")
            counts["|".join((s["dataset"], s["role"], row["layouts"]["R"]["branch"]))] += 1
            layout_counts.update(row["layouts"].keys())
    st.put(out/"summary.json", dict(images=len(values), parents=state["receipts"], samples=state["samples"],
           counts=dict(counts), layout_counts=dict(layout_counts), id_hash=st.digest(list(samples)),
           layouts=plan.LAYOUTS, action_matches=len(values), choices_sha256=st.sha(choices)), new=True)


if __name__ == "__main__":
    main(sys.argv[1])
