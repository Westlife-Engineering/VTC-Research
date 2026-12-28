"""DScale5g. Post-hoc paired diagnosis of new normals on the accepted A6 recheck."""
import csv
import json
import os
import platform
import sys
from pathlib import Path

import numpy as np

from . import camera_memory as cm, score_io as io
from .camera_memory import ARCHES, FIELDS, digest, read_json, verified
from .score_io import check

SOURCE = "dscale5-recheck-20261228T125416Z-gpu41-770b02b9-f096-4659-8a2e-67c137a13cd5"
SUMMARY = "b588d774144e76e240eec7006ffc09d1ac3e52485d429b69e94ca98e74dd126a"
PLAN = "42c09227fd0a8b4a75d353fa7e1764cf5b8a8afc4df2b55b9dddc5d1a3176a41"
PANEL = "a6_recheck"
LOCK = "6860040c1ed97086cbb070780263b47bc2d4f96f3d8d33daf243eb4d419ec9d2"
STEPS = (1056, 960, 1152)
ARMS = ("camera", "newnormal")
ROUTES = ("global", "div", "pool")
SEED, DRAWS = 20261228, 2000
EVENTS = ("vis_alarm", "singles", "joint_strict")


def factor(scores, truth, negative):
    """Alarm log odds, binary CE, conditional CE and strict positive winner."""
    check(negative in scores and truth in scores and len(scores) > 1, "missing candidate")
    pos = [scores[k] for k in sorted(scores) if k != negative]
    top = max(pos)
    norm = np.logaddexp.reduce(np.asarray(pos) - top)
    margin = (top - scores[negative]) + norm
    positive = truth != negative
    binary = np.logaddexp(0., -margin if positive else margin)
    specific = (top - scores[truth]) + norm if positive else 0.
    strict = positive and scores[truth] == top and pos.count(top) == 1
    return margin, binary, specific, strict


def decode(rows, lines, run, adapter):
    """Canonical order, three independent menus per object, fixed single support."""
    check(len(lines) == len(rows)*3, "triplet coverage")
    points, alarms = [], []
    for i, row in enumerate(rows):
        parts, correct = [], []
        for j, field in enumerate(FIELDS):
            q = row["questions"][field]
            p = json.loads(lines[i*3+j], object_pairs_hook=io.unique_keys)
            check(p["panel"] == PANEL and p["run_id"] == run and p["adapter"] == adapter
                  and p["layout_id"] == p["index"] == i and p["route"] == ROUTES[i % 3]
                  and p["field"] == field and p["kq"] == 64 and p["kr"] == [16] and p["kextra"] == 0
                  and all(p[k] == row[k] for k in ("object_id", "view_id", "group_id", "support_view_ids")),
                  "alignment")
            z, winner, ce = cm.decode(q, p)
            truth = q["semantic_answer"]
            negative = "No" if j == 0 else io.NONE
            check((truth != negative) == (row["visibility"] == "visible"), "visibility")
            m, binary, cond, strict = factor(z, truth, negative)
            check(abs(ce - (binary+cond)) < 1e-12 and (j or cond == 0.), "CE decomposition")
            if j == 0:
                vis_alarm = winner == "Yes"
                check(winner in ("No", "Yes"), "invalid vis answer")
            correct.append(winner == truth)
            parts.append((m, binary, cond, strict, ce))
        alarms.append([p[0] for p in parts])
        points.append(dict(ce=sum(p[4] for p in parts)/3, binary=sum(p[1] for p in parts)/3,
                           type_specific=parts[1][2]/3, loc_specific=parts[2][2]/3,
                           specific=(parts[1][2]+parts[2][2])/3, score=np.mean(alarms[-1]),
                           vis_alarm=vis_alarm, singles=all(correct),
                           joint_strict=parts[1][3] and parts[2][3]))
    return {k: np.array([r[k] for r in points], float) for k in points[0]}, np.array(alarms)


def read_arm(root, rows, src, choice):
    arch, arm, step = src["arch"], src["mode"], int(src["step"])
    d = root/"runs"/src["run"]
    c = read_json(d/"config.json", src["config"])
    check(c["label"] == src["label"] == f"DScale5-recheck-{arm}-{arch}-{step}"
          and c["fit_stage"] == src["stage"] == "recheck" and c["fit_step"] == step
          and c["large_arm"] == arm and c["arch"] == arch and c["fit_choice_sha256"] == choice
          and c["init_sha256"] == src["checkpoint_sha256"] and Path(c["init"]).parent.name == src["parent"]
          and c["panels"] == [PANEL] and c["manifests"] == {str(root/"manifests"/(PANEL+".jsonl")): LOCK}
          and c["fields"] == list(FIELDS) and c["routes"] == list(ROUTES) and c["slots"] == [0]
          and c["k"] == 64 and c["ref_k"] == [16] and c["seed"] == 42, "noncanonical endpoint")
    evidence = read_json(d/"evidence.json", src["evidence"])
    receipt = evidence["pred.jsonl"]
    blob = verified(d/"pred.jsonl", receipt["sha256"])
    check(len(blob) == receipt["size"], "prediction length")
    points, z = decode(rows, blob.splitlines(), d.name, c["adapter"])
    return points, z, dict(src, predictions=receipt)


def pairs(z, products, state, route, negative, same_route=False):
    """All visible-negative pairs matched within product and question."""
    mask = (state != "visible") if negative == "negative" else (state == negative)
    pos, neg = np.flatnonzero(state == "visible"), np.flatnonzero(mask)
    keep = products[pos, None] == products[neg]
    if same_route:
        keep &= route[pos, None] == route[neg]
    a, b = np.nonzero(keep)
    gap = z[pos[a]] - z[neg[b]]
    return products[neg[b]], gap.mean(1), (.5+.5*np.sign(gap)).mean(1)


def average(group, x, weights, overlap=None):
    """Resample products once per pair, not once for each of its objects."""
    n = weights.shape[1]
    counts = np.bincount(group, minlength=n)
    totals = np.bincount(group, weights=x, minlength=n)
    if overlap is not None:
        check(np.all(counts[overlap] > 0), "missing overlap")
        totals = np.divide(totals, counts, out=np.zeros(n), where=overlap)
        counts = overlap.astype(int)
    denom = weights @ counts
    check((denom > 0).all(), "empty product draw")
    return (weights @ totals)/denom


def confidence(z, visible):
    signed = np.where(visible, -.5, .5) * z.mean(1)
    strength = np.logaddexp(-z/2, z/2).mean(1)
    return signed, strength


def response_terms(z, left, right):
    """First question only. Each group's denominator is all visible objects."""
    loss = np.logaddexp(0., -z[:, 0])
    return dict(vis_loss=loss, vis_both_miss=loss*((left == 0) & (right == 0)),
                vis_both_alarm=loss*((left == 1) & (right == 1)), vis_switch=loss*(left != right))


def estimates(points, z, group, state, route, weights, answers):
    stats = {}
    negs = ("normal", "invisible")
    overlap = np.logical_and.reduce([np.bincount(group[state == s], minlength=weights.shape[1]) > 0
                                     for s in negs])

    def add(subset, field, idx, values):
        stats[subset, field] = (len(values), average(idx, values, weights), values if field in EVENTS else None)
        if subset in negs and field in ("ce", "score", "rank"):
            result = average(idx, values, weights, overlap)
            stats["shared_"+subset, field] = (int(overlap.sum()), result, None)

    for subset in ("all", "visible", *negs):
        keep = state == subset if subset != "all" else np.ones(len(group), bool)
        for field, x in points.items():
            if subset in negs and field not in ("ce", "score", "vis_alarm"):
                continue
            if subset == "all" and field in EVENTS:
                continue
            add(subset, field, group[keep], x[keep])
    signed, strength = confidence(z, state == "visible")
    for subset in ("all", "visible", *negs):
        keep = state == subset if subset != "all" else np.ones(len(group), bool)
        add(subset, "signed", group[keep], signed[keep])
        add(subset, "strength", group[keep], strength[keep])
        expected = "ce" if subset in negs else "binary"
        check(np.max(np.abs(stats[subset, "signed"][1] + stats[subset, "strength"][1]
                            - stats[subset, expected][1])) < 1e-12, "binary split")
    pos = state == "visible"
    for name, values in response_terms(z, *answers).items():
        add("visible", name, group[pos], values[pos])
    loss, miss, alarm, switch = (stats["visible", k][1] for k in
                                 ("vis_loss", "vis_both_miss", "vis_both_alarm", "vis_switch"))
    check(np.max(np.abs(loss-miss-alarm-switch)) < 1e-12, "response split")
    for subset in ("negative", *negs):
        idx, gap, rank = pairs(z, group, state, route, subset)
        add(subset, "gap", idx, gap)
        add(subset, "rank", idx, rank)
        idx, _, rank = pairs(z, group, state, route, subset, True)
        add(subset, "rank_route", idx, rank)
    for field in ("ce", "score", "rank"):
        n, normal, _ = stats["shared_normal", field]
        stats["shared_normal-invisible", field] = (n, normal-stats["shared_invisible", field][1], None)
    for subset in ("all", "visible"):
        ce, binary, specific, typ, loc = (stats[subset, k][1] for k in
                                          ("ce", "binary", "specific", "type_specific", "loc_specific"))
        check(np.max(np.abs(ce-binary-specific)) < 1e-12
              and np.max(np.abs(specific-typ-loc)) < 1e-12, "draw identity")
    check(np.max(np.abs(stats["all", "signed"][1] + stats["negative", "gap"][1]/4)) < 1e-12,
          "balanced margin")
    return stats


def contrasts(step, stats):
    for key in stats[ARCHES[0], ARMS[0]]:
        effects = {}
        for arch in (*ARCHES, "interaction"):
            up = down = None
            if arch == "interaction":
                before, after = (effects[a] for a in ARCHES)
            else:
                (n, before, x), (m, after, y) = (stats[arch, arm][key] for arm in ARMS)
                check(n == m, "paired denominator")
                if x is not None:
                    up, down = int((y > x).sum()), int((y < x).sum())
            diff = effects[arch] = after-before
            lo, hi = np.quantile(diff[1:], [.025, .975])
            yield dict(step=step, arch=arch, subset=key[0], metric=key[1], n=n, before=before[0],
                       after=after[0], delta=diff[0], lo=lo, hi=hi, up=up, down=down)


def run(root):
    source = root/"scores"/SOURCE
    summary = read_json(source/"summary.json", SUMMARY)
    check(summary["stage"] == "recheck" and summary["draws"] == DRAWS and summary["seed"] == SEED
          and summary["modules"]["score_io"] == digest(Path(io.__file__).read_bytes()), "source drift")

    def table(name):
        return csv.DictReader(verified(source/name, summary["outputs"][name]).decode().splitlines())

    keys = [(a, m, t) for t in STEPS for a in ARCHES for m in ARMS]
    sources = {}
    for r in table("sources.csv"):
        key = r["arch"], r["mode"], int(r["step"])
        if key in keys:
            check(key not in sources, "duplicate endpoint")
            sources[key] = r
    check(set(sources) == set(keys) and len({s["run"] for s in sources.values()}) == 12, "endpoint set")

    files = []
    rows, qs, meta = io.load_manifest(root/"manifests"/(PANEL+".jsonl"), FIELDS, files, shot=1)
    check(files[0]["sha256"] == LOCK and len(rows) == meta["groups"] == 576
          and len(qs) == 1728 and meta["role"] == "train", "panel")
    products, group = np.unique([r["category"] for r in rows], return_inverse=True)
    state = np.array([r["visibility"] for r in rows])
    route = np.arange(len(rows)) % 3
    check(len(products) == 24 and all(np.all(np.bincount(group[mask], minlength=24) == 4)
          for j in range(3) for mask in ((route == j) & (state == "visible"),
                                        (route == j) & (state != "visible"))), "product balance")
    draws = np.random.default_rng(SEED).multinomial(24, np.full(24, 1/24), size=DRAWS)
    weights = np.vstack((np.ones(24), draws))
    result, evidence = [], []
    for step in STEPS:
        stats = {}
        for arch in ARCHES:
            data = [read_arm(root, rows, sources[arch, arm, step], summary["choice"]) for arm in ARMS]
            answers = [p["vis_alarm"] for p, _, _ in data]
            for arm, (points, z, receipt) in zip(ARMS, data, strict=True):
                evidence.append(receipt)
                stats[arch, arm] = estimates(points, z, group, state, route, weights, answers)
        result.extend(contrasts(step, stats))
    # Reconcile CE values and original product intervals, including the 960-step choice.
    reference = {(r["policy"], r["arch"], r["subset"], r["metric"]): r for r in table("comparisons.csv")
                 if r["contrast"] == "newnormal_minus_camera"}
    for r in result:
        if r["metric"] not in ("ce", *EVENTS) or r["subset"].startswith("shared_"):
            continue
        step = "chosen" if r["step"] == 960 else str(r["step"])
        expected = reference[step, r["arch"], r["subset"], r["metric"]]
        check(r["n"] == int(expected["n"]) and all(abs(float(expected[k])-r[k]) < 1e-12
              for k in ("before", "after", "delta", "lo", "hi"))
              and all(str(r[k]) == expected[k] for k in ("up","down") if r[k] is not None),
              "DScale5 comparison mismatch")
    return result, evidence, digest(draws.astype("<i8").tobytes())


def main():
    root = Path(os.environ["LT_ROOT"])
    d = Path(sys.argv[1])
    check(len(sys.argv) == 2 and d.resolve() == d and d.parent == root/"scores"
          and d.name.startswith("dscale5g-") and os.environ["CUDA_VISIBLE_DEVICES"] == ""
          and not (d/"summary.json").exists(), "output or device")
    verified(d/"analysis-plan.md", PLAN)
    table, evidence, draw_hash = run(root)
    path = d/"normal_transfer.csv"
    cm.save(path, table)
    files = [Path(__file__), Path(cm.__file__), Path(io.__file__), Path("tests/test_normal_transfer.py")]
    summary = dict(stage="score-only", parent=SOURCE, sha256=SUMMARY, plan=PLAN, panel=LOCK,
                   command=sys.argv, python=sys.version, numpy=np.__version__, host=platform.node(),
                   affinity=sorted(os.sched_getaffinity(0)), seed=SEED, draws=DRAWS, draw_sha256=draw_hash,
                   modules={p.name: digest(p.read_bytes()) for p in files}, sources=evidence,
                   outputs={path.name: digest(path.read_bytes())})
    with (d/"summary.json").open("x") as f:
        json.dump(summary, f, indent=2, sort_keys=True, allow_nan=False)
        f.write("\n")
    print(len(evidence), "endpoints verified,", len(table), "rows", d, digest((d/"summary.json").read_bytes()))


if __name__ == "__main__":
    main()
