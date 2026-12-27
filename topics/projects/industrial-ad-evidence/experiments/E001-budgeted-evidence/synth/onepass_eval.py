"""D8s. Reuse the same 392 input for the fixed 672-trained heads and reference readout."""

import json
import numpy as np
import torch

from common import OUT, PRODUCTS, EXPAND, parent_file, product_rows, save
from bias.pair_score import sample_groups, summary
from synth.visibility import aggregate, extract
from synth.fuse import zscores, bootstrap


@torch.inference_mode()
def main():
    ids = json.loads((OUT / "config.json").read_text())["parent_run_ids"]
    jobs = {}
    models = []
    for run in ids:
        tag = json.loads(parent_file(run, "config.json").read_text())["tag"]
        if tag.startswith("D8-"):
            for p in json.loads(parent_file(run, "summary.json").read_text()):
                assert p not in jobs
                jobs[p] = run
        else:
            settings = json.loads(parent_file(run, "settings.json").read_text())
            models.append((settings["features"] + str(settings["seed"]), run, settings))
    assert len(models) == 6 and len(jobs) == 6
    table, vals = {}, {}
    for p, run in jobs.items():
        rows, hidden, g = sample_groups(p)
        aux = product_rows(p, "trainfit", roles=("trainfit",))["trainfit"]
        seq = rows + hidden + aux
        x = np.load(parent_file(run, p + ".npy"))
        meta = json.loads(parent_file(run, p + ".json").read_text())
        assert meta["ids"] == [r["id"] for r in seq] and x.shape == (len(seq), 196, 24)
        z = extract(x, models)
        base = np.array(meta["scores"])
        scores = dict(b20=base, global16=z["global16"])
        for key in ("layer16", "vision"):
            combo = []
            for arm in ("position", "delta"):
                v = np.mean([zscores(z[f"{key}{seed}.{arm}"]) for seed in range(32749, 32752)], 0)
                scores[key + "_" + arm] = v
                combo.append(v)
            scores[key + "_mix"] = np.mean(combo, 0)
            for arm in ("position", "delta", "mix"):
                name = key + "_" + arm
                scores[name + "_plus"] = (scores[name] + zscores(base)) / 2
        m = len(rows)
        n = m + len(hidden)
        data = table[p] = {}
        for name, v in scores.items():
            stats = summary(v[:m], v[m:n], **g)
            alt = summary(np.r_[v[n:], v[16:m]], v[m:n], **g)
            stats.update(trainfit_micro=alt["micro"], trainfit_fp=alt["fp"])
            data[name] = stats
        vals[p] = g, {k: v[:n] for k, v in scores.items()}
        save(p + ".json", dict(ids=meta["ids"], scores={k: v.tolist() for k, v in scores.items()}))
    out = dict(products=table)
    for name, group in [("all", PRODUCTS + EXPAND), ("expand", EXPAND)]:
        stats = out[name] = aggregate(table, group)
        print(name, "AUC micro FP wins near_wins trainfit_micro FP")
        for arm, d in stats.items():
            print(
                arm,
                *[
                    round(d[key], 4)
                    for key in ("auc", "micro", "fp", "win", "near_win", "trainfit_micro", "trainfit_fp")
                ],
            )
    out["vs_baseline"] = {
        name: bootstrap(vals, PRODUCTS + EXPAND, name, "b20")
        for name in ("layer16_mix_plus", "vision_mix_plus")
    }
    print(out["vs_baseline"])
    save("summary.json", out)


if __name__ == "__main__":
    main()
