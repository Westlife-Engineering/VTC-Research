"""AD05. Can synthetic sensitivity on untouched fit RGB predict real routing gains?"""

import json

import numpy as np

from common import OUT, PRODUCTS, metrics, paired, parent_file, product_rows, read_jsonl, save
from roles.data import load_rgb
from synth.edits import base_image, cheap_features
from synth.learn import fit, predict


def gain(record, nuisance):
    def utility(arm):
        s = record["scores"]
        return s["defect"][arm] - max(s["base"][arm], s[nuisance][arm])

    return utility("full") - utility("mean")


def evaluate(a, b, action, n, y, tiny):
    c = np.where(action, b, a)
    _, base = metrics(a[n:], y, tiny, a[:n])
    stat, _ = metrics(c[n:], y, tiny, c[:n], base)
    stat.update(
        full_fit=int(sum(action[:n])),
        full_dev=int(sum(action[n:])),
        dev_k=float(144 + 432 * action[n:].mean()),
    )
    # Every cyclic reassignment preserves exactly the same within-product budget histogram.
    shuffled = []
    for shift in range(len(y)):
        s = np.where(np.roll(action[n:], shift), b[n:], a[n:])
        shuffled.append(metrics(s, y, tiny, c[:n])[0])
    for key in ["auc", "tp", "fp", "micro"]:
        stat["shuffle_" + key] = float(np.mean([r[key] for r in shuffled]))
    return stat


def run(product, synth, records):
    rows = product_rows(product, roles=("fit", "dev"))
    seq = rows["fit"] + rows["dev"]
    paired(records, seq)
    n = len(rows["fit"])
    assert n == 16 and len(set((r["width"], r["height"]) for r in seq)) == 1
    y = [r["label"] for r in rows["dev"]]
    tiny = [r["tiny"] for r in rows["dev"]]
    scores = {k: np.array([r["scores"][k]["score"] for r in records]) for k in ("mean", "full", "k72")}
    features = dict(
        rgb=[cheap_features(base_image(load_rgb(r)), 0)["global_stats"] for r in seq],
        risk=[[v**j for j in range(1, 6)] for v in scores["k72"]],
    )
    decisions = dict(mean=np.zeros(len(seq), bool), full=np.ones(len(seq), bool))
    trace = dict(ids=[r["id"] for r in seq], features=features, models={})
    for proxy in ("light", "wide", "compact"):
        targets = [[np.mean([gain(synth[r["id"], t], proxy) for t in (0, 1, 4, 5)])] for r in rows["fit"]]
        for kind, x in features.items():
            model = fit(x[:n], targets)
            pred = predict(model, x).ravel()
            threshold = float(np.median(pred[:n]))
            key = kind + "_" + proxy
            decisions[key] = pred > threshold
            trace["models"][key] = dict(
                weights=model,
                y=targets,
                predictions=pred.tolist(),
                threshold=threshold,
                action=decisions[key].tolist(),
            )
    save(product + ".json", trace)
    result = {}
    a, b = scores["mean"], scores["full"]
    z = lambda v: (v - v[:n].mean()) / v[:n].std()
    for scale, left, right in [("raw", a, b), ("z", z(a), z(b))]:
        result[scale] = {name: evaluate(left, right, flags, n, y, tiny) for name, flags in decisions.items()}
        print(product, scale, "full_dev K auc shuffle_auc tp micro fp")
        for key, s in result[scale].items():
            print(
                key,
                *[round(s[k], 3) for k in ["full_dev", "dev_k", "auc", "shuffle_auc", "tp", "micro", "fp"]]
            )
    return result


def main():
    config = json.loads((OUT / "config.json").read_text())
    synth, real = {}, {}
    for run_id in config["parent_run_ids"]:
        tag = json.loads(parent_file(run_id, "config.json").read_text())["tag"]
        if tag.startswith("AD02-"):
            for row in read_jsonl(parent_file(run_id, "interventions.jsonl")):
                key = row["id"], row["template"]
                assert key not in synth
                synth[key] = row
        else:
            assert tag.startswith("AD03-")
            records = read_jsonl(parent_file(run_id, "scores.jsonl"))
            real[records[0]["product"]] = records
    assert len(synth) == 128 and set(real) == set(PRODUCTS)
    save("summary.json", {p: run(p, synth, real[p]) for p in PRODUCTS})


if __name__ == "__main__":
    main()
