"""D16h. Equal-parameter estimates of the value of a second encoder pass."""

import argparse
import json
import numpy as np
import torch

from common import OUT, PRODUCTS, parent_file, read_jsonl, save
from synth.attribute import marginal
from synth.proposal import population
from synth.train import train_head, margins, STEPS
from vision.analyze import reduce

TARGETS = ("imitate", "label", "change", "marginal", "win", "sham")


def features(x):
    # Only the current low-resolution distance map. No role or edit metadata.
    z = x.reshape(-1, 14, 14)
    ranked = -np.sort(-z.reshape(len(z), 196), axis=1)
    quantiles = np.quantile(ranked, [0, 0.1, 0.25, 0.5, 0.75, 0.9], axis=1).T
    rough = np.concatenate([np.abs(np.diff(z, axis=i)).reshape(len(z), -1) for i in (1, 2)], axis=1)
    contrast = np.stack(
        [
            ranked.std(1),
            ranked.mean(1),
            rough.mean(1),
            rough.std(1),
            rough.max(1),
            np.mean(ranked > 1, axis=1),
        ],
        axis=-1,
    )
    result = np.column_stack([ranked[:, :12], quantiles, contrast])
    return result.reshape(*x.shape[:-1], 24)


def normalizer(prior, p):
    ids = json.loads(parent_file(prior, f"{p}-392.json").read_text())["ids"]
    stats = []
    for side, k in ((392, 2), (672, 6)):
        meta = json.loads(parent_file(prior, f"{p}-{side}.json").read_text())
        assert meta["ids"] == ids and meta["channels"][0] == "direct"
        a = np.load(parent_file(prior, f"{p}-{side}.npy"), mmap_mode="r")[:16, 0]
        z = reduce(a, k)
        stats.append([z.mean(), z.std()])
    return stats


def data(runs):
    cache, meta, norm = [], [], {}
    for p, run in zip(PRODUCTS, runs, strict=True):
        source = json.loads(parent_file(run, "config.json").read_text())["parent_run_ids"][0]
        assert json.loads(parent_file(run, "summary.json").read_text())["product"] == p
        obs = read_jsonl(parent_file(run, "edited.jsonl"))
        assert [(r["id"], r["t"], r["part"]) for r in obs] == [
            (q["id"], t, q["part"]) for q in population() if q["product"] == p for t in range(12)
        ]
        raw = np.load(parent_file(run, "maps.npy"))
        (mu, sd), (mean, sigma) = norm[p] = normalizer(source, p)
        lo = raw[:, :, :196].astype(float)
        first = (reduce(lo, 2) - mu) / sd
        second = (reduce(raw[:, :, 196:], 6) - mean) / sigma
        x = features((lo - mu) / sd)
        cache.append((x, first, (first + second) / 2))
        meta.extend(obs)
    return [np.concatenate(v) for v in zip(*cache)], meta, norm


def targets(first, after, meta):
    s = np.stack([first, after], axis=2)
    vals = np.stack([marginal(case) for case in s])
    j, win = vals.transpose(2, 0, 1)
    rng = np.random.default_rng(32749)
    sham = j.copy()
    # Preserve the conditional target distribution in each product/split.
    for p in PRODUCTS:
        for part in ("train", "val", "test"):
            ix = [i for i, m in enumerate(meta) if m["product"] == p and m["part"] == part]
            sham[ix] = rng.permutation(j[ix].ravel()).reshape(-1, 3)
    label = np.zeros_like(first)
    label[:, 1] = 1
    return np.stack([first, label, after - first, j, win, sham], axis=-1)


def pairs(x, settings):
    z = (torch.as_tensor(x, dtype=torch.float32) - torch.tensor(settings["mu"])) / torch.tensor(
        settings["sd"]
    )
    return torch.stack([torch.zeros_like(z), z], dim=-2)


def test_policy(first, after, meta, pred):
    def rank(z):
        active = np.zeros_like(first, dtype=bool)
        # Charge unique images once. A repeated clean base must use one decision.
        for p in PRODUCTS:
            ix = np.where([r["product"] == p for r in meta])[0]
            unique = {}
            for i in ix:
                for j, key in enumerate(meta[i]["raw_hash"]):
                    unique.setdefault(key, []).append((i, j))
            assert len(unique) == 100
            budget = sum(first[points[0]] > 1 for points in unique.values())
            chosen = sorted(unique, key=lambda k: (-z[unique[k][0]], k))[:budget]
            for key in chosen:
                for ij in unique[key]:
                    active[ij] = True
        return active

    out = {}
    for name, z in pred.items():
        if name == "stop":
            take = np.zeros_like(first, dtype=bool)
        elif name == "always":
            take = np.ones_like(first, dtype=bool)
        else:
            take = rank(z)
        v = np.where(take, after, first)
        gap = v[:, 1] - np.maximum(v[:, 0], v[:, 2])
        choices = {k: bool(take[i, j]) for i, row in enumerate(meta) for j, k in enumerate(row["raw_hash"])}
        assert len(choices) == 200
        out[name] = dict(
            used=sum(choices.values()),
            population=len(choices),
            wins=int((gap > 0).sum()),
            mean=float(gap.mean()),
            scratch=int(sum(g > 0 and m["family"] == "scratch" for g, m in zip(gap, meta))),
            ring=int(sum(g > 0 and m["family"] == "ring" for g, m in zip(gap, meta))),
            by_type=take.sum(0).tolist(),
        )
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--resume")
    args = parser.parse_args()
    runs = json.loads((OUT / "config.json").read_text())["parent_run_ids"]
    if args.resume:
        runs.remove(args.resume)
        old = json.loads(parent_file(args.resume, "settings.json").read_text())
        assert old["runs"] == runs and old["seed"] == args.seed
    (x, first, after), meta, norm = data(runs)
    y = targets(first, after, meta)
    train, val, test = [np.array([m["part"] == part for m in meta]) for part in ("train", "val", "test")]
    assert [int(g.sum()) for g in (train, val, test)] == [240, 48, 96]
    sel = [m for m in meta if m["part"] == "test"]
    settings = dict(
        seed=args.seed,
        arms=TARGETS,
        steps=STEPS,
        batch=32,
        runs=runs,
        norm=norm,
        mu=x[train].mean((0, 1)).tolist(),
        sd=x[train].std((0, 1)).clip(1e-6).tolist(),
        center=y[train].mean((0, 1)).tolist(),
        scale=y[train].std((0, 1)).clip(1e-6).tolist(),
    )
    save("settings.json", settings)
    xx = pairs(x, settings)
    yy = torch.tensor((y - settings["center"]) / settings["scale"], dtype=torch.float32)
    preds = {"always": first[test], "stop": first[test], "z": first[test]}
    for i, key in enumerate(TARGETS):
        net = train_head(key, xx, yy[:, :, i], train, val, args.seed, resume=args.resume)
        state = torch.load(OUT / (key + "-best.pt"), weights_only=False)
        net.load_state_dict(state["net"])
        pred = margins(net.eval(), xx).detach().numpy()
        np.save(OUT / (key + ".npy"), pred)
        preds[key] = pred[test]
    stats = test_policy(first[test], after[test], sel, preds)
    for key, v in stats.items():
        print(key, v)
    save("summary.json", stats)


if __name__ == "__main__":
    main()
