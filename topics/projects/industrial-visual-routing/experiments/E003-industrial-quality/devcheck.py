"""Gate inferred pilots by identity and independently rescore controls and dev probes."""

from shared.scoring import *
from shared.evidence import *
from shared.public_stats import summarize
from transformers import AutoTokenizer
from itertools import combinations
from pathlib import Path
import sys, collections


def compact(s, r):
    res = reading(r) if s["source"] == "TRODO" else defect(r)
    if "natural" in res:
        res["ok"] = res["natural"]
        res["positive"] = int(r["s"] > 0)
        res["sign_ok"] = int(r["gold"] == res["positive"])
    return dict(
        source=s["source"],
        scale=r["scale"],
        id=s["id"],
        arm=r["arm"],
        gold=r["gold"],
        raw=r["raw"],
        stop=r["stop"],
        eligible=r.get("eligible"),
        exclusion=r.get("exclude", ""),
        **res,
        **coverage(s, r),
    )


def paired_dev(samples, by, scale, d):
    vals = []
    deltas = []
    good = {s["id"]: s for s in samples}
    for label, lookup in by.items():
        a = list(lookup.values())
        n = len(a)
        counts = dict(
            scale=scale,
            source=d,
            arm=label,
            n=n,
            valid=sum(r["valid"] for r in a),
            ok=sum(r["ok"] for r in a),
            mean=np.mean([r["ok"] for r in a]),
        )
        if d == "TRODO":
            counts.update(
                numeric_ok=sum(r["numeric_ok"] for r in a),
                cer=sum(r["edits"] for r in a) / sum(r["chars"] for r in a),
                extra_point=sum(r["point_spurious"] for r in a),
                dropped_point=sum(r["point_missing"] for r in a),
            )
        else:
            g = np.array([r["gold"] for r in a])
            p = np.array([r["s"] for r in a])
            roc, ap = rank_scores(g, p, np.ones((1, n)))
            counts.update(
                auroc=roc[0],
                ap=ap[0],
                npos=g.sum(),
                nneg=n - g.sum(),
                pred_yes=sum(r["natural_yes"] for r in a),
                sign_ok=sum(r["sign_ok"] for r in a),
                mean_logit=p.mean(),
            )
        if any("coverage" in r for r in a):
            counts["coverage"] = np.mean([r["coverage"] for r in a if "coverage" in r])
        vals.append(counts)
    contrasts = [(k, "D") for k in by if k != "D"]
    contrasts += [
        ("C", "L"),
        ("C", "B"),
        ("Q", "N"),
        ("C128g9", "C128"),
        ("B128g9", "B128"),
        ("C128g9", "B128g9"),
        ("C128", "B128"),
        ("LD", "LP"),
        ("UD", "UP"),
        ("Pad", "D"),
        ("HiPad", "Hi"),
    ]
    for l in ["C", "V"]:
        contrasts.extend([(l + "target", l + "random"), (l + "target", l), (l + "random", l)])
    for l, ref in dict.fromkeys(contrasts):
        if l not in by or ref not in by:
            continue
        targets = l in ORACLE
        keys = sorted(set(by[l]) & set(by[ref]))
        missing = Counter(by[l][k]["exclusion"] for k in keys if targets and not by[l][k]["eligible"])
        if targets:
            keys = [k for k in keys if by[l][k]["eligible"]]
        if not keys:
            continue
        cohort = [good[k] for k in keys]
        w = weights(cohort)
        out = dict(
            scale=scale,
            source=d,
            arm=l,
            reference=ref,
            excluded=sum(missing.values()),
            reasons=json.dumps(missing),
        )
        results = {}
        for key in (l, ref):
            data = [by[key][z] for z in keys]
            items = {k: np.array([a[k] for a in data]) for k in data[0] if all(k in a for a in data)}
            metrics = {"correct": ratio(w @ items["ok"], w.sum(axis=1))}
            if d == "TRODO":
                metrics["CER"] = ratio(w @ items["edits"], w @ items["chars"])
                metrics["numeric"] = ratio(w @ items["numeric_ok"], w.sum(axis=1))
            else:
                metrics["positive"] = ratio(w @ items["positive"], w.sum(axis=1))
                if 0 < items["gold"].sum() < len(items["gold"]):
                    metrics["AUROC"], metrics["AP"] = rank_scores(items["gold"], items["s"], w)
            if "coverage" in items:
                metrics["coverage"] = ratio(w @ items["coverage"], w.sum(axis=1))
            results[key] = items, metrics
        diff = transfer(results[ref][0]["ok"], results[l][0]["ok"])
        for m, v in results[l][1].items():
            if m not in results[ref][1]:
                continue
            deltas.append(dict(**out, metric=m, **ci(v - results[ref][1][m]), **diff))
    return vals, deltas


def questions(d, allrows):
    results = []
    grouped = defaultdict(list)
    for s, pairs in allrows:
        grouped[s["group_id"]].append((s, pairs))
    for group, rows in grouped.items():
        if d == "POPE":
            assert len(rows) == 6
        if len(rows) < 2:
            continue
        for label in rows[0][1]:
            if label == "Wrong":
                continue
            rows_l = [ps[label] for s, ps in rows]
            cols = {r["mapping"]["input_hash"] for r in rows_l}
            vis = {r["mapping"]["visual_hash"] for r in rows_l}
            assert len(cols) == len(vis) == 1
            erc = np.array([r["erc"] for r in rows_l if "erc" in r])
            js = [
                len(x & y) / len(x | y)
                for a, b in combinations(rows_l, 2)
                for x, y in [(set(a["selected"]), set(b["selected"]))]
            ]
            results.append(
                dict(
                    source=d,
                    arm=label,
                    group=group,
                    n=len(rows_l),
                    pairs=len(js),
                    jaccard=np.mean(js),
                    min_jaccard=min(js),
                    erc_delta=np.max(np.ptp(erc, axis=0)) if len(erc) else None,
                    positives=sum(s["answer"] == "yes" for s, a in rows) if d == "POPE" else None,
                )
            )
    return results


def agree_release(d, by):
    run = Path(os.environ["P1"])
    n = 0
    for l, k in [("C", 192), ("D", 576), ("C64", 64)]:
        if l not in by:
            continue
        ref = {r["id"]: r for r in raw_rows(run / "attempt-01" / f"pilot-{d}-{k}-00.jsonl.gz")}
        assert len(by[l]) == len(ref)
        for r in by[l]:
            src = ref[r["id"]]
            assert all(
                src[metric] == r[metric]
                for metric in (
                    "raw",
                    "nt",
                    "selected",
                    "final",
                    "score",
                    "layer_lengths",
                    "position_hash",
                )
            ), (d, l, r["id"])
            assert src["input_hash"] == r["mapping"]["input_hash"]
            n += 1
    return n


def main():
    dest = Path(sys.argv[1])
    gates = []
    pilots = []
    agg = []
    allpairs = []
    direction = []
    public = []
    devcontrast = []
    trans = []
    oracle = []
    fail = []
    for run in parentruns():
        cfg = load(run / "config.json")
        scale = cfg["scale"]
        if cfg["kind"] in ("parity", "sizecheck", "hi3check", "peercheck"):
            parsed = parity(run)
            gates.append(
                dict(
                    tag=cfg["tag"],
                    arm="all",
                    rows=len(parsed),
                    teacher=max(max(x["teacher_diffs"]) for x in parsed),
                    kv_layers=min(x["equal_kv_layers"] for x in parsed),
                    peak=max(x["max_allocated"] for x in parsed),
                )
            )
            continue
        if cfg["kind"] == "hi3":
            # Join the original 3B dev outputs by ID to the disjoint geometry run.
            extra = idrun("dev3")
        tok = AutoTokenizer.from_pretrained(MODELS[scale], local_files_only=True)
        for d in sorted({t["source"] for t in cfg["jobs"]}):
            if cfg["kind"] == "hi3":
                addon = {s["id"]: p["D"] for s, p in groups(extra, d)}
            rows = []
            c = Counter()
            score = defaultdict(dict)
            general = defaultdict(list)
            inputs = prepared(d, "pilot")
            lut = {s["id"]: s for s in inputs}
            for s, pairs in groups(run, d):
                if cfg["kind"] == "hi3":
                    pairs["D"] = addon[s["id"]]
                rows.append((s, pairs))
                for l, r in pairs.items():
                    text = tok.decode(r["generated_ids"][: r["nt"]], skip_special_tokens=True)
                    assert text.strip() == r["raw"].strip()
                    if cfg["kind"] == "hi3" and l == "D":
                        pass
                    else:
                        c["n"] += 1
                    for k in ("degenerate_steps", "negative_steps"):
                        c[k] += r.get(k, 0)
                    c["empty"] += int(not r["raw"].strip())
                    c["cap"] += int(r["stop"] == "limit")
                    if l == "Wrong":
                        w = lut[s["wrong_id"]]
                        assert w["group_id"] != s["group_id"]
                        assert r["mapping"]["visual_hash"] != pairs["D"]["mapping"]["visual_hash"]
                        c["mismatch"] += int(field(w) != field(s))
                        c["wrong"] += 1
                    if d in IND:
                        event = compact(s, r)
                        score[l][s["id"]] = event
                        if cfg["kind"] != "hi3" or l != "D":
                            pilots.append(event)
                    else:
                        general[l].append(r)
            if d in IND:
                a, b = paired_dev(inputs, score, scale, d)
                agg.extend(a if cfg["kind"] != "hi3" else [r for r in a if r["arm"] != "D"])
                allpairs.extend(b)
            else:
                pairs = [
                    ("Q", "N"),
                    ("Qshuffle", "Q"),
                    ("Qneg", "Q"),
                    ("Qcompact", "Q"),
                    ("C", "B"),
                    ("C", "L"),
                    ("C128g9", "C128"),
                    ("B128g9", "B128"),
                ]
                c["release_matches"] = agree_release(d, general)
                a, b, z, _ = summarize(d, inputs, general, "D", pairs=pairs)
                public.extend(a)
                devcontrast.extend(b)
                trans.extend(z)
                direction.extend(questions(d, rows))
            gates.append(dict(tag=cfg["tag"], task=d, scale=scale, **c))
            print(gates[-1], flush=True)
        if cfg["tag"] == "dev7b":
            # The interrupted run changed only the serialization order. Check
            # that re-running gives byte-equivalent data after a keyed join.
            old = idrun("dev7")
            checked = 0
            for file in (old / "attempt-01").glob("*.partial"):
                name = file.name.split(".")[0]
                ref = {(r["id"], r["arm"]): r for r in raw_rows(run / "outputs" / (name + ".jsonl.gz"))}
                prior = list(raw_rows(file))
                assert len(prior) == len(ref) and all(ref[r["id"], r["arm"]] == r for r in prior)
                checked += len(prior)
            gates.append(dict(tag="compare-order-retry", rows=checked))
            assert checked == 2400
    for name, tab in [
        ("checks", gates),
        ("dev_items", pilots),
        ("dev_summary", agg),
        ("dev_pairs", allpairs),
        ("same_image", direction),
        ("dev_general", public),
        ("general_pairs", devcontrast),
        ("general_transitions", trans),
    ]:
        if tab:
            write(dest / (name + ".csv"), tab)


if __name__ == "__main__":
    main()
