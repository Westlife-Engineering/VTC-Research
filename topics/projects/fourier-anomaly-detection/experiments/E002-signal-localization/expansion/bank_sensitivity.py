"""Post hoc, CPU-only K4/K16 sensitivity and exact Vial tie replay for X.

COMPACT is the portable subset. All frame, group, training-fold, task and
candidate identifiers remain in the original run. No selector is changed.
"""
from __future__ import annotations

import argparse
from hashlib import sha256
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import zlib

import numpy as np
import pandas as pd

from signalops import statistics as st
from signalops.audit import axes, sparse_components
from signalops.prepare import data, identities
from signalops.provenance import ARMS, HERE, ROOT, checked, digest, elapsed, new_id, read, sha, t0, write
from .runner import STUDY, snapshot

COMPACT = ("bank_changes.csv", "bank_classes.csv", "bank_operators.csv", "bank_folds.csv", "bank_ties.csv")
SOLVERS = ("Std", "Cov", "RGB")
METHODS = {f"K{k}{op}": (k, op) for k in (4, 16) for op in SOLVERS}
AREAS = (10, 5, 20)
KEY = ["uid", "arm", "method", "area"]
BY = ["db", "category", "group"]
OUTPUT = STUDY / "bank_sensitivity"
SCORED, TABLES, META = STUDY / "scored", STUDY / "tables", ROOT / "meta"
RUN = "20261226T013958Z-gpu41-8945e1bcd3914ec7979717de63f34807"
PREPARED = "0b2412da40b692dd7433dd1e74190d2826828dba6d32180e6909366414c0c68c"
METRICS = "a2da178a7ce8429e71c996a9040f0bf64e9ad80e1cc143aa8875050fee351699"


def require(ok, message):
    if not ok:
        raise ValueError(message)


def source_inputs():
    """Pin the original X receipts. No upstream score dispatch or lock rewrite."""
    require(ROOT.name == RUN, "expected the completed X development run")
    prepared = read(checked(META/"prepared.json", PREPARED))
    audit = read(checked(META/"audit.json", prepared["inputs"]))
    pool, pixels = read(META/"pool.json"), read(META/"pixels.json")
    require(digest(pool) == audit["pool"] and digest(pixels) == prepared["decoded"], "pool provenance")
    uids = [u for c in pool.values() for role in ("queries", "cal", "bank") for u in c[role]]
    require(set(uids) == set(pixels) and len(uids) == len({p["rgb"] for p in pixels.values()})
            == prepared["count"] == 694, "ID or RGB collision")
    for c in pool.values():
        ranks = [1, 2, 3, *range(36, 49)] if c["db"] == "real" else list(range(1, 17))
        require(c["ranks"] == ranks and len(c["bank"]) == 16 and len(c["cal"]) >= 19, "training ranks")
    metrics = read(checked(TABLES/"metrics.json", METRICS))
    score = read(checked(SCORED/"score.json", metrics["input"]))
    require(metrics["protocol"] == score["protocol"], "table protocol")
    files = score["source"]["files"]
    require(digest(files) == score["source"]["source"] == metrics["source"]["source"], "source binding")
    for name in ("expansion/bank.py", "expansion/prepare.py", "expansion/worker.py", "expansion/runner.py",
                 "expansion/score.py", "signalops/statistics.py", "signalops/windows.py", "signalops/audit.py",
                 "signalops/prepare.py"):
        checked(HERE/name, files[name])
    for name in ("images.pkl", "regions.pkl", "roster.csv"):
        checked(SCORED/name, score["files"][name])
    for name in ("macro_metrics.csv", "diag_packets.csv"):
        checked(TABLES/name, metrics["files"][name])
    return pool, pixels, metrics["protocol"], metrics["input"]


def frames():
    """Recompute each image's endpoints from per-component integer counts."""
    x = pd.read_pickle(SCORED/"images.pkl")
    x = x[x.method.isin(METHODS)].copy()
    roster = st.load_roster(SCORED/"roster.csv")
    require(not x.duplicated(KEY).any() and (x.hot == 1).all(), "image keys")
    for col in ("db", "category", "group", "kind", "stratum", "light", "pixels", "regions"):
        require((x[col].to_numpy() == roster.loc[x.uid, col].to_numpy()).all(), f"roster {col}")
    r = pd.read_pickle(SCORED/"regions.pkl")
    r = r[r.method.isin(METHODS)].copy()
    require(not r.duplicated(KEY + ["component"]).any() and (r.draws == 1).all()
            and (r.hot == 1).all() and (r.pixels > 0).all() and (r.first_covered <= r.covered).all()
            and (r.covered <= r.pixels).all() and (r.first_covered >= 0).all(), "component counts")
    r["half"] = 2*r.covered >= r.pixels
    r["half1"] = 2*r.first_covered >= r.pixels
    r["fraction"] = r.covered / r.pixels
    require((r.half == r.ge50).all(), "half-coverage boundary")
    agg = r.groupby(KEY).agg(coverage=("half", "mean"), first=("half1", "mean"),
                             continuous=("fraction", "mean"), regions=("component", "size"),
                             covered_pixels=("covered", "sum"), pixels=("pixels", "sum"))
    agg["weighted"] = agg.covered_pixels / agg.pixels
    agg["miss"] = (agg.covered_pixels == 0).astype(float)
    tiny = x[x.kind == "tiny"].set_index(KEY)
    require(len(agg) == len(tiny) and agg.index.isin(tiny.index).all(), "missing regions")
    for col in ("coverage", "first", "weighted", "miss", "regions", "pixels", "covered_pixels"):
        np.testing.assert_allclose(agg[col], tiny.loc[agg.index, col], rtol=0, atol=1e-12)
    x = x.set_index(KEY)
    x["continuous"] = agg["continuous"]
    x["gated"] = x.coverage * x.opened
    return x.sort_index(), len(r)


def vial_masks(pool, frame):
    """Access masks only for the sealed Vial tiny development UIDs."""
    require((META/"anonymous.key").is_file(), "missing X identity map")
    roster = identities()
    selected = frame.reset_index()
    selected = selected[(selected.category == "vial") & (selected.kind == "tiny")]
    require(selected.group.nunique() == 1 and selected.uid.nunique() == 7, "Vial roster")
    out, hashes = {}, {}
    for uid in sorted(selected.uid.unique()):
        r = roster[uid]
        require(uid in pool["vial"]["queries"] and r["role"] == "dev" and r["tiny"]
                and r["category"] == "vial" and r["group"] == selected.group.iloc[0], "Vial role")
        mask = data.load_mask(r)
        require(len(sparse_components(mask)) == 1 and int(mask.sum()) == r["mask_pixels"]
                and mask.shape == (r["height"], r["width"]), "Vial mask")
        y, x = out[uid] = np.nonzero(mask)
        hashes[uid] = dict(mask_sha256=r["mask_sha256"], pixels=int(mask.sum()),
                           bbox_xyxy_exclusive=[int(x.min()), int(y.min()), int(x.max())+1, int(y.max())+1],
                           decoded=sha256(np.ascontiguousarray(mask, dtype=np.uint8)).hexdigest())
    return out, hashes


def tie_options(w, h, area, counts, header, uid):
    """Replay both greedy steps, keeping every legal pair attaining each step's maximum."""
    above, same, _, error = map(int, header)
    x, y, side, eligible = axes(w, h, area)
    quota = 10*w*h - 1000*above
    den = 1000 * same * side**2
    require(not error and above >= 0 and above+same <= w*h and 0 < quota <= 1000*same
            and counts.shape == (len(x), 2) and counts.min() >= 0
            and counts.sum(1).max() <= side**2 and 0 < den < 2**63, "integral packet")
    values = counts[:, 0].astype(np.int64)*(same*1000) + counts[:, 1].astype(np.int64)*quota

    def best(mask):
        allowed = np.flatnonzero(mask & (values == values[mask].max()))
        def order(i):
            return sha256(f"42/{uid}/{x[i]}/{y[i]}/{side}/{side}".encode()).digest()
        return allowed, min(allowed, key=order)

    first, chosen = best(eligible)
    options, selected = [], None
    for i in first:
        second, next_best = best((abs(x-x[i]) >= side) | (abs(y-y[i]) >= side))
        for j in second:
            actual = i == chosen and j == next_best
            coords = [int(x[i]), int(y[i]), int(x[j]), int(y[j]), int(side)]
            if actual:
                selected = [area, 10, *coords, int(values[i])/den, int(values[j])/den, len(first), len(second)]
            options.append([*coords, int(actual), len(first), len(second)])
    return selected, np.array(options, dtype=np.int64)


def measure_options(options, y, x):
    """Count original foreground pixel centers, directly and independently from the scores."""
    def count(px, py):
        return int(((x >= px) & (x < px + side) & (y >= py) & (y < py + side)).sum())

    side = options[0, 4]
    values = {(px, py): count(px, py) for px, py in set(map(tuple, options[:, :4].reshape(-1, 2)))}
    return np.array([values[a,b] + values[c,d] for a,b,c,d in options[:, :4]])


def vial_replay(folder, req, rec, key, uid, frame, mask):
    w, h = req["native"]
    start, size = rec["integrals"]
    with (folder/"grid.z").open("rb") as f:
        f.seek(start)
        packed = np.frombuffer(zlib.decompress(f.read(size)), dtype="<i4")
    pos, rows = 4, []
    for winner in rec["windows"]:
        area = winner[0]
        end = pos + 2*len(axes(w, h, area)[0])
        counts = packed[pos:end].reshape(-1, 2)
        pos = end
        actual, options = tie_options(w, h, area, counts, packed[:4], uid)
        require(winner == actual, "replayed geometry, ties or score differ")
        covered = measure_options(options, *mask)
        image = frame.loc[uid, key["arm"], key["method"], area]
        chosen = options[:, 5].astype(bool)
        pixels = len(mask[0])
        require(chosen.sum() == 1 and covered[chosen][0] == image.covered_pixels and image.pixels == pixels,
                "Vial original-mask coverage differs")
        for (a,b,c,d,s,used,n1,n2), n in zip(options, covered):
            rows.append(dict(**key, uid=uid, light=image.light, area=area, x1=a, y1=b, x2=c, y2=d,
                             side=s, chosen=used, ties1=n1, ties2=n2, covered=n, pixels=pixels,
                             ratio=n/pixels, half=int(2*n >= pixels)))
    require(pos == len(packed), "extra packed counts")
    return rows


def packets(pool, pixels, protocol, frame):
    tasks = pd.read_csv(TABLES/"diag_packets.csv")
    tasks = tasks[tasks.op.isin(METHODS)]
    observed = set()
    sources, folds, options = [], [], []
    masks, mask_proof = vial_masks(pool, frame)
    checked_rows = 0
    for task in tasks.itertuples():
        cat, arm, method = task.category, task.arm, task.op
        k, solver = METHODS[method]
        c = pool[cat]
        ids = c["bank"][:k]
        parent = ROOT / "tasks" / task.task
        proof = read(parent/"accepted.json")
        require(proof["kind"] == "quality" and proof["task"] == task.task and proof["attempt"] == task.attempt,
                "unaccepted quality packet")
        folder = parent / task.attempt
        for name, fp in proof["files"].items():
            checked(folder/name, fp)
        req = read(folder/"request.json")
        seal = read(checked(folder/"seal.json", task.seal_sha256))
        held = read(checked(folder/"heldout.json", task.heldout_sha256))
        require(digest(["quality", req]) == task.task and digest(req) == proof["request"] == seal["request"]
                and all(proof["files"][f] == fp for f, fp in seal["files"].items())
                and req["protocol"] == protocol == task.protocol
                and req["op"] == method and req["arm"] == arm and req["methods"] == seal["methods"] == [method]
                and req["native"] == [c["width"], c["height"]] and seal["reference"]["uids"] == ids,
                "packet provenance")
        for role, uids in (("reference", ids), ("support", c["cal"]), ("queries", c["queries"])):
            expected = []
            for u in uids:
                shape = pixels[u]["shapes"][arm]
                require(req["size"] == [shape["width"], shape["height"]], "input size")
                expected.append(dict(uid=u, rgb=pixels[u]["rgb"], effective=shape["rgb"]))
            require(req[role] == expected, f"changed {role} roster or order")
        key = dict(category=cat, arm=arm, method=method, solver=solver, k=k)
        require(len(held) == k, "missing fold")
        for i, fold in enumerate(held):
            require(fold["uid"] == ids[i] and fold["train"] == ids[:i]+ids[i+1:], "LOO leakage")
            folds.append(dict(**key, rank=i+1, uid=ids[i], mean=fold["mean"], top=fold["top"]))
        records = [json.loads(t) for t in (folder/"pred.jsonl").read_bytes().splitlines()]
        keys = req["support"] + req["queries"]
        require(len(keys) == len(records) and all(not r["failed"] and r["uid"] == u["uid"]
                and r["effective"] == u["effective"] for r, u in zip(records, keys)), "prediction alignment")
        n = len(c["cal"])
        cut = sorted(r["scores"][method] for r in records[:n])[(95*(n+1)+99)//100-1]
        for row in records[n:]:
            uid = row["uid"]
            rec = row["methods"][method]
            require(tuple(v[0] for v in rec["windows"]) == AREAS, "area order")
            for area, hot, x, y, xx, yy, side, v1, v2, n1, n2 in rec["windows"]:
                entry = frame.loc[uid, arm, method, area]
                require(hot == 10 and entry.category == cat and
                        [x,y,xx,yy,side,v1,v2,n1,n2,rec["score"],cut,int(rec["score"] > cut)] ==
                        [entry.x1,entry.y1,entry.x2,entry.y2,entry.side,entry.window1,entry.window2,
                         entry.ties1,entry.ties2,entry.score,entry.threshold,entry.opened], "scored row differs")
                checked_rows += 1
            if uid in masks:
                options.extend(vial_replay(folder, req, rec, key, uid, frame, masks[uid]))
        sources.append(dict(**key, task=task.task, attempt=task.attempt, accepted=sha(parent/"accepted.json"),
                            seal=task.seal_sha256, heldout=task.heldout_sha256, grid=proof["files"]["grid.z"]))
        observed.add((cat, arm, method))
    require(observed == {(c,a,m) for c in pool for a in ARMS for m in METHODS}
            and len(observed) == len(tasks) and len(frame) == checked_rows, "incomplete quality coverage")
    return pd.DataFrame(sources), pd.DataFrame(folds), pd.DataFrame(options), mask_proof


def overlap(left, right):
    """Area of intersection of two unions divided by the area of one two-square union."""
    s = left.side
    require((s == right.side).all() and (s > 0).all(), "mismatched window side")
    for pair in (left, right):
        require(((abs(pair.x1-pair.x2) >= s) | (abs(pair.y1-pair.y2) >= s)).all(), "overlap inside a pair")
    return sum((s - abs(left["x"+a]-right["x"+b])).clip(lower=0) *
               (s - abs(left["y"+a]-right["y"+b])).clip(lower=0)
               for a in "12" for b in "12") / (2*s**2)


def macro(x):
    return x.groupby(["db", "category"]).mean(numeric_only=True).groupby("db").mean().mean()


def pairing(x, first, second):
    a = x[x.method == first].set_index("uid", verify_integrity=True).sort_index()
    b = x[x.method == second].set_index("uid", verify_integrity=True).sort_index()
    cols = [*BY, "light", "kind", "stratum", "arm", "area"]
    require(len(a) and a[cols].equals(b[cols]), "different sample or order")
    v = a[cols].copy()
    v["overlap"] = overlap(a, b)
    v["tied"] = (a[["ties1", "ties2"]].max(axis=1) > 1) | (b[["ties1", "ties2"]].max(axis=1) > 1)
    for field in ("coverage", "continuous", "weighted", "miss", "first", "gated", "opened", "score", "threshold"):
        v[field+"_4"], v[field+"_16"] = a[field], b[field]
    v["drop"] = (b.coverage < a.coverage - st.EPSILON)
    return v


def summarize(x):
    """x contains only tiny development frames in one arm and area."""
    g = x.groupby(BY).mean(numeric_only=True).reset_index()
    a = macro(g)
    r, _ = st.paired_metric(x, x.coverage_16, x.coverage_4, x.kind.eq("tiny"))
    require(r["paired_images"] == len(x) and r["paired_groups"] == len(g), "incomplete pairs")
    out = {key: r[key] for key in ("paired_images", "paired_groups", "group_increased", "group_decreased",
                                   "group_tied", "ci_low", "ci_high", "status", "bootstrap_valid")}
    for name in ("coverage", "weighted", "continuous", "miss", "first", "gated", "opened"):
        left, right = a[name+"_4"], a[name+"_16"]
        out[name+"_4"], out[name+"_16"], out[name+"_delta"] = left, right, right-left
    require(abs(out["coverage_delta"]-r["delta"]) <= 1e-12, "aggregation mismatch")
    return dict(**out, overlap=a.overlap, tied_frames=int(x.tied.sum()), decreased_frames=int(x["drop"].sum()),
                decreased_without_ties=int((x["drop"] & ~x.tied).sum()))


def comparisons(frame):
    tiny = frame[frame.kind == "tiny"].reset_index()
    rows, controls, details = [], [], []
    for (arm, area), x in tiny.groupby(["arm", "area"]):
        for k in (4, 16):
            a = x[x.method == f"K{k}Std"].set_index("uid").sort_index()
            b = x[x.method == f"K{k}Cov"].set_index("uid").sort_index()
            require(a.index.equals(b.index), "unmatched methods")
            g = a[BY].assign(overlap=overlap(a, b), delta=b.coverage-a.coverage).groupby(BY).mean().reset_index()
            controls.append(dict(arm=arm, area=area, k=k, overlap=macro(g).overlap,
                                 cov_minus_std=macro(g).delta, frames=len(a),
                                 changed_frames=int((a.coverage != b.coverage).sum())))
        for op in SOLVERS:
            v = pairing(x, f"K4{op}", f"K16{op}")
            details.append(v.assign(solver=op).reset_index())
            for subset, excluded in (("all", []), ("no_vial", ["vial"]), ("no_vial_usb", ["vial","usb_adaptor"])):
                u = v[~v.category.isin(excluded)]
                rows.append(dict(arm=arm, area=area, solver=op, subset=subset, **summarize(u)))
    detail = pd.concat(details, ignore_index=True)
    keys = ["arm", "area", "solver", *BY]
    groups = detail.groupby(keys).mean(numeric_only=True).reset_index()
    classes = groups[groups.area == 10].groupby(keys[:-1])
    cls = classes.mean(numeric_only=True).assign(groups=classes.size()).reset_index()
    cls["coverage_delta"] = cls.coverage_16 - cls.coverage_4
    cls["contribution"] = cls.coverage_delta / (2 * cls.groupby(["arm","solver","db"]).category.transform("size"))
    for col in ("continuous", "weighted", "miss", "first", "gated"):
        cls[col+"_delta"] = cls[col+"_16"] - cls[col+"_4"]
    changes = pd.DataFrame(rows)
    by = ["arm","solver"]
    main = changes[(changes.area == 10) & (changes.subset == "all")].set_index(by)
    np.testing.assert_allclose(cls.groupby(by).contribution.sum(), main.sort_index().coverage_delta, atol=1e-12)
    reported = pd.read_csv(TABLES/"macro_metrics.csv", float_precision="round_trip")
    published = reported[reported.db.eq("equal-db") & reported.hot.eq(1)].set_index(["arm","area","method"])
    for row in changes[changes.subset == "all"].itertuples():
        for k in (4, 16):
            ref = published.loc[row.arm, row.area, f"K{k}{row.solver}"]
            for metric in ("coverage", "weighted", "miss", "first"):
                require(abs(ref[metric] - getattr(row, f"{metric}_{k}")) < 1e-12, f"macro mismatch: {metric}")
    return changes, cls, pd.DataFrame(controls), detail, groups


def fold_summary(folds):
    keys = ["category", "arm", "solver", "rank", "uid"]
    left = folds[folds.k == 4]
    right = folds[(folds.k == 16) & (folds["rank"] <= 4)]
    matched = left.merge(right, on=keys, validate="one_to_one", suffixes=("_4","_16"))
    require(len(matched) == len(left) == len(right), "different holdout IDs")
    rows = []
    for field in ("mean", "top"):
        require((matched[field+"_16"] > 0).all(), "undefined holdout ratio")
        matched[field+"_ratio"] = matched[field+"_4"] / matched[field+"_16"]
    for (op, arm), g in matched.groupby(["solver","arm"]):
        row = dict(solver=op, arm=arm, paired=len(g))
        for name in ("mean", "top"):
            ratio = g[name+"_ratio"]
            row.update({name+"_larger_4": int((ratio > 1).sum()), name+"_median_4_over_16": ratio.median(),
                        name+"_min": ratio.min(), name+"_max": ratio.max()})
        rows.append(row)
    return pd.DataFrame(rows), matched


def tie_summary(options):
    key = ["arm", "area", "method", "uid"]
    chosen = options[options.chosen == 1].set_index(key, verify_integrity=True)
    by = options.groupby(key)
    frames = by.agg(pairs=("chosen","size"), winning_pairs=("half","sum"), low=("half","min"),
                    high=("half","max"), low_ratio=("ratio","min"), high_ratio=("ratio","max"))
    require((by.chosen.sum() == 1).all() and len(chosen) == len(frames), "missing deterministic tie winner")
    frames["selected"] = chosen.half
    frames["selected_ratio"] = chosen.ratio
    frames["touched"] = chosen.covered > 0
    frames["sensitive"] = frames.low != frames.high
    summary = frames.groupby(key[:-1]).agg(
        images=("selected","size"), pairs=("pairs","sum"), winning_pairs=("winning_pairs","sum"),
        sensitive_images=("sensitive","sum"), selected_hits=("selected","sum"), touched=("touched","sum"),
        min_hits=("low","sum"), max_hits=("high","sum"), min_ratio=("low_ratio","mean"),
        max_ratio=("high_ratio","mean"), selected_ratio=("selected_ratio","mean"))
    return summary.reset_index()


def analyze():
    pool, pixels, protocol, score_hash = source_inputs()
    frame, regions = frames()
    sources, folds, options, masks = packets(pool, pixels, protocol, frame)
    print("Original inputs verified", len(sources), "quality packets,", len(frame), "windows,", regions, "regions")
    changes, classes, operators, details, groups = comparisons(frame)
    holdouts, matched = fold_summary(folds)
    ties = tie_summary(options)
    require(len(ties) == len(AREAS)*len(METHODS)*len(ARMS) and ties.images.eq(7).all(), "incomplete Vial replay")
    compact = dict(zip(COMPACT, (changes, classes, operators, holdouts, ties)))
    raw = {"frames.csv": details, "groups.csv": groups, "fold_pairs.csv": matched,
           "vial_options.csv": options, "sources.csv": sources}
    files = {}
    for name, df in {**compact, **raw}.items():
        if name in COMPACT:
            require(not set(df.columns).intersection({"uid","group","task","attempt","light"}), "private field")
        files[name] = df.to_csv(index=False, lineterminator="\n").encode("utf8")
    inputs = dict(run=RUN, protocol=protocol, prepared=PREPARED, scored=score_hash, tables=METRICS, masks=masks)
    audit = dict(tasks=len(sources), folds=len(folds), windows=len(frame), regions=regions,
                 tie_options=len(options), tie_rows=int(ties.images.sum()))
    return files, inputs, audit


def verify(target):
    receipt = target/"receipt.json"
    checked(receipt, (target/"receipt.sha256").read_text().strip())
    rec = read(receipt)
    require(set(rec["files"]) == {p.name for p in target.iterdir()} - {"receipt.json","receipt.sha256"},
            "unexpected output files")
    for name, expected in rec["files"].items():
        checked(target/name, expected)
    source = rec["source"]
    directory = ROOT/"source"/source["id"]
    require(digest(source["files"]) == source["source"] == digest(read(directory/"fingerprints.json")),
            "snapshot binding")
    for name, fp in source["files"].items():
        checked(directory/name, fp)
    return rec


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--replay", action="store_true", help="recompute and check the receipt without writing")
    args = parser.parse_args()
    start = t0()
    require(ROOT.name == RUN, "only X development inputs are supported")
    if args.replay:
        saved = verify(OUTPUT)
        for name in ("expansion/bank_sensitivity.py", "expansion/tests/test_bank_sensitivity.py"):
            checked(HERE/name, saved["source"]["files"][name])
    else:
        require(not OUTPUT.exists(), "output exists; use --replay")
        source = snapshot(new_id())
    files, inputs, audit = analyze()
    hashes = {name: sha256(blob).hexdigest() for name, blob in files.items()}
    if args.replay:
        require(saved["inputs"] == inputs and saved["audit"] == audit and saved["files"] == hashes, "replay mismatch")
    else:
        with TemporaryDirectory(prefix="banksens-", dir=ROOT/"tmp") as tmp:
            target = Path(tmp)/"results"
            target.mkdir()
            for name, blob in files.items():
                (target/name).write_bytes(blob)
            write(target/"receipt.json", dict(inputs=inputs, audit=audit, source=source,
                  files=hashes, compact=COMPACT, cmd=sys.orig_argv, execution=elapsed(start),
                  bootstrap=st.BOOTSTRAP_DRAWS, seed=st.BOOTSTRAP_SEED, post_hoc=True))
            (target/"receipt.sha256").write_text(sha(target/"receipt.json") + "\n")
            verify(target)
            target.rename(OUTPUT)
        verify(OUTPUT)
    print("Replayed" if args.replay else "Saved", OUTPUT, "receipt SHA-256", sha(OUTPUT/"receipt.json"), audit)


if __name__ == "__main__":
    main()
