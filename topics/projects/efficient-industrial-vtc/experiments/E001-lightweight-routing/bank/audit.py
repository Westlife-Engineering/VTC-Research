"""Recompute historical E006 alarm metrics from the frozen score files on CPU."""

import argparse
from collections import defaultdict
import csv
import gzip
import hashlib
import io
import json
from pathlib import Path

import numpy as np

from .assets import AP192, LEGACY_ROOT, P61, frozen_merger_stats, legacy_cuts, legacy_indexes
from .native import E006, RUN_ROOT
from .policy import CONCENTRATION_THRESHOLD, LOW_SWITCH, RISK_THRESHOLD, carried


DATASETS = ("VisA", "MVTec", "KSDD2")
METHODS = ("D", AP192, P61)
ROW_KEYS = ("source", "split", "id", "category", "group_id", "sha256", "pixel_sha", "revision")


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def read(path, expected):
    data = Path(path).read_bytes()
    if digest(data) != expected:
        raise ValueError(f"source digest changed: {path}")
    return data


def observations(pointer):
    data = gzip.decompress(read(pointer["path"], pointer["sha256"]))
    groups = defaultdict(list)
    for line in data.splitlines():
        row = json.loads(line)
        groups[row["product"].split("/")[0], row["split"]].append(row)
    return groups


def old_scores(evidence, inventory, rows):
    manifest = json.loads(read(evidence["uri"].removeprefix("ssh://gpu41"), evidence["sha256"]))
    ancestry = Path("runs") / manifest["run_id"]
    members = manifest["members"]

    def member(name):
        relative = str(ancestry / name)
        return read(LEGACY_ROOT / relative, members[relative][1])

    seal = json.loads(member("accepted.json"))
    index = json.loads(member("index.json"))
    ids = [row["id"] for row in rows]
    keys = [[inventory[sid][field] for field in ROW_KEYS] for sid in ids]
    assert len(ids) == len(set(ids)) == len(index) == seal["images"] and set(ids) == set(index)
    assert digest(json.dumps(keys, allow_nan=False, separators=(",", ":"), sort_keys=True).encode()) == seal["order"]
    matrix = np.load(io.BytesIO(member("scores.npy")), allow_pickle=False)
    assert matrix.shape == (len(ids), len(seal["arms"])) and np.isfinite(matrix).all()
    out = {arm: matrix[:, seal["arms"].index(arm)] for arm in ("D", AP192)}
    assert np.array_equal(out["D"], [row["arms"]["D"]["s"] for row in rows])
    out[P61] = np.array([row["arms"][P61]["s"] for row in rows])
    return out


def ranking(labels, scores):
    order = np.argsort(-scores, kind="stable")
    labels, scores = labels[order], scores[order]
    end = np.r_[np.flatnonzero(scores[1:] != scores[:-1]), len(labels) - 1]
    tp = np.cumsum(labels)[end]
    fp = end + 1 - tp
    ap = np.dot(np.diff(np.r_[0, tp]), tp / (end + 1)) / tp[-1]
    auc = np.dot(np.diff(np.r_[0, fp]), tp + np.r_[0, tp[:-1]]) / (2 * fp[-1] * tp[-1])
    return auc, ap


def recompute(dataset, cal, test, cal_scores, test_scores, old_cuts):
    products = sorted({row["product"].split("/")[1] for row in test})
    labels = np.array([row["gold"] for row in test], dtype=bool)
    micro = np.array([row["micro"] for row in test], dtype=bool)
    assert np.all(~micro | labels) and all(not row["gold"] for row in cal)
    alarms, stats = {}, []
    for method in METHODS:
        rank = []
        alarm = np.zeros(len(test), dtype=bool)
        for category in products:
            product = f"{dataset}/{category}"
            ca = np.array([row["product"] == product for row in cal])
            te = np.array([row["product"] == product for row in test])
            normal = cal_scores[method][ca]
            pos = (95 * len(normal) + 99) // 100 - 1
            cutoff = np.sort(normal)[pos]
            assert cutoff == old_cuts[method, dataset, category]
            assert np.sum(normal > cutoff) <= len(normal) // 20
            rank.append(ranking(labels[te], test_scores[method][te]))
            alarm[te] = test_scores[method][te] > cutoff
        if method in ("D", P61):
            assert np.array_equal(alarm, [r["arms"][method]["alarm"] for r in test])
        auc, ap = np.asarray(rank).mean(0)
        stats.append(dict(dataset=dataset, method=method, cal=len(cal), test=len(test),
                          products=len(products), normal=int((~labels).sum()), positive=int(labels.sum()),
                          micro_n=int(micro.sum()), micro=int((alarm & micro).sum()),
                          fp=int((alarm & ~labels).sum()), tp=int((alarm & labels).sum()),
                          AUROC=float(auc), AP=float(ap)))
        alarms[method] = alarm
    delta = alarms[P61] ^ alarms[AP192]
    paired = [
        dict(dataset=dataset, subset=subset, n=int(mask.sum()),
             AP192_to_P61_alarm=int((mask & delta & alarms[P61]).sum()),
             P61_to_AP192_alarm=int((mask & delta & alarms[AP192]).sum()))
        for subset, mask in (("micro", micro), ("positive", labels), ("normal", ~labels))
    ]
    return stats, paired


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("output_dir", type=Path)
    args = parser.parse_args()
    output = args.output_dir.resolve()
    if RUN_ROOT not in output.parents:
        parser.error(f"output_dir must be under {RUN_ROOT}")
    output.mkdir()
    assets, replay = legacy_indexes()
    files = replay["files"]
    raws = observations(files["observations.jsonl.gz"])
    historical = json.loads((E006 / "results/execution.json").read_bytes())["files"]
    fixed_quality = {
        (r["dataset"], r["arm"]): r
        for r in csv.DictReader((E006 / "results/quality.csv").read_text().splitlines())
        if r["category"] == "ALL" and r["arm"] in ("D", AP192)
    }
    policy_quality = {
        (r["dataset"], r["method"]): r
        for r in csv.DictReader(read(files["quality.csv"]["path"], files["quality.csv"]["sha256"])
                                .decode().splitlines())
        if r["method"] == P61
    }
    cutoffs = legacy_cuts()
    all_stats, all_paired = [], []
    for dataset in DATASETS:
        manifest = assets["data"]["archives"][dataset]["manifest"]
        inventory = {row["id"]: row for row in json.loads(read(manifest["path"], manifest["sha256"]))}
        cal, test = (raws[dataset, key] for key in ("cal", "test"))
        assert set(row["id"] for row in cal).isdisjoint(row["id"] for row in test)
        for row in cal + test:
            item = inventory[row["id"]]
            assert item["gold"] == row["gold"] and item["group_id"] == row["group"]
        cal_scores = old_scores(historical[f"cal-{dataset}"], inventory, cal)
        test_scores = old_scores(historical[f"test-{dataset}"], inventory, test)
        stats, pairs = recompute(dataset, cal, test, cal_scores, test_scores, cutoffs)
        for row in stats:
            method = row["method"]
            prior = (policy_quality if method == P61 else fixed_quality)[dataset, method]
            for field in ("fp", "tp", "AUROC", "AP", "micro"):
                key = field if method == P61 else {"AUROC": "auroc", "AP": "ap", "micro": "micro_tp"}.get(field, field)
                assert abs(float(prior[key]) - row[field]) < 1.0e-12, (row, field)
        all_stats.extend(stats)
        all_paired.extend(pairs)
        print(f"{dataset}: {len(cal)} calibration and {len(test)} test examples verified", flush=True)
    for name, rows in (("historical_quality", all_stats), ("historical_pairs", all_paired)):
        with (output / f"{name}.csv").open("x", newline="") as fp:
            writer = csv.DictWriter(fp, fieldnames=tuple(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    state = {}
    for product, bank in sorted(assets["banks"].items()):
        dataset, category = product.split("/")
        stats, sha = frozen_merger_stats(dataset, category, bank["n"])
        state[product] = dict(normal_maps_sha256=sha, references=bank["n"],
                              stats={key: [a.tolist() for a in vals] for key, vals in stats.items()})
    rules = dict(risk=RISK_THRESHOLD, low_switch=LOW_SWITCH, concentration=CONCENTRATION_THRESHOLD,
                 budgets=[dict(k=k, prefix=carried(178, k), disagreement_cutoff=carried(4, k),
                               concentration=[carried(48, k), k]) for k in (192, 72)],
                 source="Frozen E006 normal-reference leave-one-image-out merger maps",
                 products=state)
    (output / "merger_only_frozen.json").write_text(json.dumps(rules, allow_nan=False, indent=2) + "\n")


if __name__ == "__main__":
    main()
