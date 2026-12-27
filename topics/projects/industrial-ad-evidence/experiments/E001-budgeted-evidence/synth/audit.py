"""D9s. Identical independent bank and normal fitting inputs for every arm."""

import json

import numpy as np
import torch

from common import OUT, PRODUCTS, EXPAND, parent_file, save
from bias.pair_score import sample_groups, summary
from synth.independent import pools
from synth.visibility import extract
from synth.fuse import zscores
from synth.cascade import analyze, summarize
from vision.analyze import reduce


def decode(ids):
    maps, checks, models = {}, {}, []
    for run in ids:
        cfg = json.loads(parent_file(run, "config.json").read_text())
        if cfg["tag"] == "D9bank":
            for h01 in cfg["parent_run_ids"]:
                spec = json.loads(parent_file(h01, "protocol.json").read_text())
                checks[(spec["product"], spec["side"])] = h01
            assert len(json.loads(parent_file(run, "summary.json").read_text())) == 12
        elif cfg["tag"].startswith("D9-"):
            for product in json.loads(parent_file(run, "summary.json").read_text()):
                maps[product] = run
        else:
            settings = json.loads(parent_file(run, "settings.json").read_text())
            models.append((settings["features"] + str(settings["seed"]), run, settings))
    assert len(checks) == 12 and set(maps) == set(EXPAND + PRODUCTS) and len(models) == 6
    return maps, checks, models


@torch.inference_mode()
def main():
    runs = json.loads((OUT / "config.json").read_text())["parent_run_ids"]
    maps, checks, models = decode(runs)
    out, records, sanity = {}, {}, {}
    for p, run in maps.items():
        orig, hidden, g = sample_groups(p)
        ref, seq, overlap = pools(p)
        rows = seq[: -len(hidden)]
        m = len(rows)
        assert [r["id"] for r in rows[16:]] == [r["id"] for r in orig[16:]]
        assert [r["id"] for r in seq[m:]] == [r["id"] for r in hidden]
        assert len(set((r["width"], r["height"]) for r in seq)) == 1
        picks = json.loads(parent_file(run, p + "-selection.json").read_text())
        assert overlap == picks["teacher_overlap"]
        assert picks["ids"] == [r["id"] for r in seq] and picks["ref"] == [r["id"] for r in ref]
        z = {}
        scores = {}
        for side in (392, 672):
            h01 = checks[p, side]
            control = json.loads(parent_file(h01, "protocol.json").read_text())
            assert picks["ids"] == control["ids"] and picks["ref"] == control["references"]
            base = json.loads(parent_file(run, f"{p}-{side}.json").read_text())["b20"]
            cols = control["channels"].index("20.raw.eight")
            mem = np.load(parent_file(h01, "maps.npy"), mmap_mode="r")
            old = reduce(mem[:, cols], 2)
            diff = np.max(np.abs(old - base))
            sanity[f"{p}-{side}"] = dict(n=len(base), max=float(diff))
            assert diff < 1e-5
            b = zscores(np.array(base))
            z[f"b20_{side}"] = b
            maps16 = extract(np.load(parent_file(run, f"{p}-{side}.npy")), models)
            for variant in ("layer16", "vision"):
                arms = []
                for target in ("position", "delta"):
                    seeds = []
                    for i in range(3):
                        v = zscores(maps16[f"{variant}{32749+i}.{target}"])
                        if side == 672 and variant == "vision":
                            z[f"{target}_{i}"] = v
                        seeds.append(v)
                    avg = np.mean(seeds, axis=0)
                    scores[f"{side}_{variant}_{target}"] = avg
                    arms.append(avg)
                mix = np.mean(arms, axis=0)
                scores[f"{side}_{variant}_mix"] = mix
                scores[f"{side}_{variant}_mix_plus"] = (mix + b) / 2
        case, pred = analyze(rows, hidden, g, z, p, True)
        for name, v in scores.items():
            case[name] = summary(v[:m], v[m:], **g)
            pred[1][name] = v
        out[p] = case
        records[p] = pred
        save(p + "-all.json", dict(ids=picks["ids"], scores={k: v.tolist() for k, v in pred[1].items()}))
    save("checks.json", sanity)
    summarize(out, records)


if __name__ == "__main__":
    main()
