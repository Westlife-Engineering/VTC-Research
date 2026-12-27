"""D6v. Direct head readout and within-acquisition comparisons on six development products."""

import json
from collections import defaultdict

import numpy as np
import torch

from bias.pair_score import sample_groups, summary
from common import OUT, PRODUCTS, EXPAND, parent_file, paired, product_rows, read_jsonl, save
from synth.train import network


def inputs(ids):
    records = defaultdict(dict)
    experiments = []
    g02 = None
    for run in ids:
        tag = json.loads(parent_file(run, "config.json").read_text())["tag"]
        if tag.startswith("D6-"):
            rows = read_jsonl(parent_file(run, "visual.jsonl"))
            p = rows[0]["product"]
            records[p]["manifest"] = ([r["id"] for r in rows], parent_file(run, "features.npy"))
            records[p]["check"] = rows
        elif tag.startswith("D6v-"):
            d = json.loads(parent_file(run, "summary.json").read_text())
            for p, items in d["ids"].items():
                records[p][d["domain"]] = (items, parent_file(run, p + ".npy"))
        elif tag.startswith(("D3s-", "D4-", "D6a-")):
            settings = json.loads(parent_file(run, "settings.json").read_text())
            name = "d4" if tag.startswith("D4-") else "d3"
            variant = settings.get("features", "all")
            suffix = str(settings["seed"] - 32749) if variant == "all" else variant
            experiments.append((name + "." + suffix, run, settings))
        elif tag.startswith("G02"):
            g02 = run
        else:
            raise ValueError(tag)
    assert set(records) == set(PRODUCTS + EXPAND) and g02 and len(experiments) == 8
    return records, experiments, g02


def extract(arr, experiments):
    x = torch.from_numpy(arr)
    out = {"global16": x[:, :, 8].topk(2).values.mean(1).numpy()}
    for prefix, run, settings in experiments:
        mu = torch.tensor(settings["mu"])
        sigma = torch.tensor(settings["sigma"])
        mask = torch.tensor(settings.get("mask", [True] * 24))
        z = ((x - mu) / sigma) * mask
        for arm in settings["arms"]:
            key = prefix + "." + arm
            model = network()
            checkpoint = torch.load(
                parent_file(run, arm + "-best.pt"), map_location="cpu", weights_only=False
            )
            model.load_state_dict(checkpoint["net"])
            logits = model.eval()(z).squeeze(-1)
            out[key] = logits.topk(2).values.mean(1).numpy().copy()
    return out


def product(p, data, experiments, hm):
    rows, hidden, g = sample_groups(p)
    trainfit = product_rows(p, "trainfit", roles=("trainfit",))["trainfit"]
    arrays = []
    for kind, seq in [("manifest", rows), ("visibility", hidden), ("trainfit", trainfit)]:
        ids, path = data[kind]
        assert ids == [r["id"] for r in seq]
        arr = np.load(path)
        assert arr.shape == (len(ids), 576, 24) and np.isfinite(arr).all()
        arrays.append(arr)
    z = extract(np.concatenate(arrays), experiments)
    m = len(rows)
    h = m + len(hidden)
    check = {}
    if "check" in data:
        paired(data["check"], rows)
        for arm in ("d3.0.delta", "d3.0.position", "d4.0.location"):
            expected = np.array([r["values"][arm.replace(".0.", ".")] for r in data["check"]])
            check[arm] = float(np.max(abs(expected - z[arm][:m])))
            assert check[arm] < 1.0e-4
    base = json.loads(parent_file(hm, f"pairs-{p}-672.json").read_text())
    assert base["ids"] == data["manifest"][0] and base["controls"] == data["visibility"][0]
    for key in ("b16p.near", "b16c.near", "b20p.near"):
        i = base["columns"].index(key)
        z[key] = np.r_[np.array(base["x"])[:, i], np.array(base["h"])[:, i]]
    result = {}
    for arm, v in z.items():
        stats = summary(v[:m], v[m:h], **g)
        if len(v) > h:
            assert len(v[h:]) == g["nfit"] == 16
            alt = summary(np.r_[v[h:], v[16:m]], v[m:h], **g)
            for key in ("tp", "micro", "fp", "cut"):
                stats["trainfit_" + key] = alt[key]
        result[arm] = stats
    save(
        p + ".json",
        dict(
            scores={k: v.tolist() for k, v in z.items()},
            ids=[r["id"] for r in rows + hidden + trainfit],
            gap=check,
        ),
    )
    return result


def aggregate(tab, products):
    results = {}
    for arm in tab[products[0]]:
        rows = [tab[p][arm] for p in products]
        keys = (
            "micro",
            "fp",
            "n",
            "win",
            "tie",
            "near_n",
            "near_win",
            "near_tie",
            "trainfit_micro",
            "trainfit_fp",
        )
        counts = {k: sum(r[k] for r in rows) for k in keys if k in rows[0]}
        results[arm] = dict(auc=float(np.mean([r["auc_all"] for r in rows])), **counts)
    return results


@torch.inference_mode()
def main():
    ids = json.loads((OUT / "config.json").read_text())["parent_run_ids"]
    records, experiments, hm = inputs(ids)
    tab = {p: product(p, data, experiments, hm) for p, data in records.items()}
    result = dict(products=tab)
    for label, group in [("all", PRODUCTS + EXPAND), ("initial", PRODUCTS), ("expand", EXPAND)]:
        d = result[label] = aggregate(tab, group)
        print(label, "AUC micro fp n win tie near_n near_win near_tie trainfit_micro fp")
        for arm, stat in sorted(d.items()):
            print(arm, *[round(v, 4) for v in stat.values()])
    assert result["all"]["global16"]["n"] == 172 and result["all"]["global16"]["near_n"] == 163
    save("summary.json", result)


if __name__ == "__main__":
    main()
