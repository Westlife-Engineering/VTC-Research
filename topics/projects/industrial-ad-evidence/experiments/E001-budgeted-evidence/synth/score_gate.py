"""D16s. Frozen gates at a normal-fit threshold and a matched retrospective budget."""

import json
import numpy as np
import torch

from common import OUT, PRODUCTS, EXPAND, parent_file, save, sha
from bias.pair_score import summary
from evidence.verify import groups
from scorecard import roc_weights
from synth.fit_gate import TARGETS, pairs, features, normalizer
from synth.train import margins, network
from synth.visibility import aggregate
from vision.analyze import reduce


def schedule(priority, reference, ids, n):
    nfit = int(reference[:16].sum())
    assert 0 <= nfit < 16
    order = np.sort(priority[:16])[::-1]
    cut = order[0] if nfit == 0 else (order[nfit - 1] + order[nfit]) / 2
    plan = priority > cut
    assert plan[:16].sum() == nfit
    matched = np.zeros(len(ids), bool)
    for a, b in ((0, 16), (16, n), (n, len(ids))):
        budget = int(reference[a:b].sum())
        index = sorted(range(a, b), key=lambda i: (-priority[i], sha(("gate/" + ids[i]).encode())))
        matched[index[:budget]] = True
    return plan, matched, float(cut)


def infer(runs, x):
    scores = {}
    for i, run in enumerate(runs):
        settings = json.loads(parent_file(run, "settings.json").read_text())
        assert settings["seed"] == 32749 + i
        xx = pairs(x, settings)
        for key in TARGETS:
            state = torch.load(parent_file(run, key + "-best.pt"), map_location="cpu", weights_only=False)
            net = network()
            net.load_state_dict(state["net"])
            scores[f"{key}.{i}"] = margins(net.eval(), xx).double().numpy()
    for key in TARGETS:
        scores[key] = np.mean([scores[f"{key}.{i}"] for i in range(3)], axis=0)
    return scores


def product(p, source, d13, runs):
    rows, h, g, _ = groups(p)
    ids = [r["id"] for r in rows + h]
    n = len(rows)
    check = json.loads(parent_file(d13, p + ".json").read_text())
    assert check["ids"] == ids
    first = np.array(check["scores"]["stop"])
    second = np.array(check["scores"]["b20.6.always"])
    mu, sd = normalizer(source, p)[0]
    heat = np.load(parent_file(source, p + "-392.npy"))[:, 0].astype(float)
    assert np.array_equal((reduce(heat, 2) - mu) / sd, first)
    x = features((heat - mu) / sd)
    scores = infer(runs, x)
    direct = first > 1
    arms = {"z": direct, "stop": np.zeros_like(direct), "always": np.ones_like(direct)}
    cut = {}
    for key, pred in {"first": first, **scores}.items():
        a, b, t = schedule(pred, direct, ids, n)
        arms[key + ".fitted"], arms[key + ".rank"], cut[key] = a, b, t
    assert np.array_equal(arms["first.rank"], direct)
    save(
        p + ".json",
        dict(
            ids=ids,
            cut=cut,
            plans={k: v.tolist() for k, v in arms.items()},
            priorities={k: v.tolist() for k, v in scores.items()},
        ),
    )
    stats = {}
    for key, take in arms.items():
        v = np.where(take, second, first)
        item = stats[key] = summary(v[:n], v[n:], **g)
        tiny = g["pos"][g["tiny"][g["pos"]]]
        item.update(
            roc05=float(roc_weights(v, g["neg"])[tiny].mean()),
            calls=int(take[16:n].sum()),
            calls_neg=int(take[g["neg"]].sum()),
            calls_hidden=int(take[n:].sum()),
            calls_fit=int(take[:16].sum()),
            diff=int((take[16:n] != direct[16:n]).sum()),
        )
    return stats


@torch.inference_mode()
def main():
    source, d13, *runs = json.loads((OUT / "config.json").read_text())["parent_run_ids"]
    assert len(runs) == 3
    primary = PRODUCTS + EXPAND
    tab = {p: product(p, source, d13, runs) for p in primary}
    results = {"products": tab}
    for label, group in (("all", primary), ("expand", EXPAND)):
        print(label, "auc roc05 micro fp win near_win calls diff calls_neg calls_hidden")
        total = results[label] = aggregate(tab, group)
        for key, obj in total.items():
            for col in ("roc05", "tp", "calls", "diff", "calls_neg", "calls_hidden", "calls_fit"):
                value = sum(tab[p][key][col] for p in group)
                obj[col] = value / len(group) if col == "roc05" else value
            if key.count(".") < 2:
                print(
                    key,
                    *[
                        round(obj[col], 4)
                        for col in (
                            "auc",
                            "roc05",
                            "micro",
                            "fp",
                            "win",
                            "near_win",
                            "calls",
                            "diff",
                            "calls_neg",
                            "calls_hidden",
                        )
                    ],
                )
    save("summary.json", results)


if __name__ == "__main__":
    main()
