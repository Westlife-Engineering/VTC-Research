"""D5s. Fit-only z scores and triggering, paired with existing mean readouts."""

import json

import numpy as np

from common import OUT, EXPAND, read_jsonl, parent_file, product_rows, paired, metrics, save


def score(product, visual, original):
    rows = product_rows(product, "extension", roles=("fit", "dev"))
    seq = rows["fit"] + rows["dev"]
    paired(visual, seq)
    paired(original, seq)
    assert len({(r["width"], r["height"]) for r in seq}) == 1
    n = len(rows["fit"])
    y = np.array([r["label"] for r in rows["dev"]], bool)
    tiny = [r["tiny"] for r in rows["dev"]]
    values = {k: np.array([r["values"][k] for r in visual]) for k in visual[0]["values"]}
    values["mean"] = np.array([r["scores"]["mean"]["score"] for r in original])

    def z(x):
        assert x[:n].std() > 0
        return (x - x[:n].mean()) / x[:n].std()

    def assess(x, reference=None):
        stat, alert = metrics(x[n:], y, tiny, x[:n], reference)
        fp1 = np.sort(x[n:][~y])[-2]
        stat["fp1"] = int(sum((x[n:] > fp1) & ~y))
        stat["micro1"] = int(sum((x[n:] > fp1) & np.array(tiny, dtype=bool)))
        return stat, alert

    a = z(values["d3.direct"])
    b = z(values["d4.location"])
    initial = (a + b) / 2
    joint = (initial + z(values["mean"])) / 2
    baseline, alerts = assess(initial)
    result = {name: assess(v, alerts)[0] for name, v in values.items()}
    result.update(stop=baseline, always=assess(joint, alerts)[0])
    routes = {}
    for name, stat in [("risk", initial), ("disagree", abs(a - b))]:
        rule = stat > np.quantile(stat[:n], 0.75)
        routed = np.where(rule, joint, initial)
        score, _ = assess(routed, alerts)
        score["routed"] = int(rule[n:].sum())
        score["routed_positive"] = int(sum(rule[n:] & y))
        other = []
        for offset in range(len(y)):
            x = np.where(np.roll(rule[n:], offset), joint[n:], initial[n:])
            other.append(metrics(x, y, tiny, routed[:n])[0])
        for key in ("auc", "tp", "micro", "fp"):
            score["shuffle_" + key] = float(np.mean([v[key] for v in other]))
        result[name] = score
        routes[name] = rule.tolist()
    save(
        product + ".json",
        dict(ids=[r["id"] for r in seq], initial=initial.tolist(), joint=joint.tolist(), decisions=routes),
    )
    return result


def main():
    ids = json.loads((OUT / "config.json").read_text())["parent_run_ids"]
    vis = {}
    base = {}
    for run in ids:
        tag = json.loads(parent_file(run, "config.json").read_text())["tag"]
        if tag.startswith("D5-"):
            tab = read_jsonl(parent_file(run, "visual.jsonl"))
            vis[tab[0]["product"]] = tab
        else:
            assert tag.startswith("AD04-")
            tab = read_jsonl(parent_file(run, "scores.jsonl"))
            base[tab[0]["product"]] = tab
    assert set(vis) == set(base) == set(EXPAND)
    per = {p: score(p, vis[p], base[p]) for p in EXPAND}
    total = {}
    for name in per[EXPAND[0]]:
        fields = ("auc", "tp", "micro", "fp", "micro1", "fp1")
        if name in ("risk", "disagree"):
            fields += ("routed", "routed_positive", "shuffle_auc", "shuffle_micro", "shuffle_fp")
        total[name] = {
            k: sum(per[p][name][k] for p in EXPAND) / (4 if k.endswith("auc") else 1) for k in fields
        }
        print(name, *[round(f, 4) for f in total[name].values()])
    save("summary.json", dict(products=per, total=total))


if __name__ == "__main__":
    main()
