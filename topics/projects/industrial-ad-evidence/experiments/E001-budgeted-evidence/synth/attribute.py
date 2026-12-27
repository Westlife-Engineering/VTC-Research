"""D4. Matched current-image policies with exact triplet marginal attribution."""

import argparse
from itertools import permutations
import json

import numpy as np
import torch

from common import OUT, save
from synth.proposal import VAR
from synth.train import load, pairs, train_head, margins, STEPS

TARGETS = ("location", "contrast", "abs_change", "same_j", "marginal_j", "marginal_win")


def value(s):
    return s[1] - max(s[0], s[2])


def marginal(s):
    total = np.zeros((3, 2))
    for perm in permutations(range(3)):
        z = s[:, 0].copy()
        old = value(z)
        for i in perm:
            z[i] = s[i, 1]
            new = value(z)
            total[i] += np.array([new - old, int(new > 0) - int(old > 0)])
            old = new
    start, end = value(s[:, 0]), value(s[:, 1])
    np.testing.assert_allclose(total.sum(0) / 6, [end - start, int(end > 0) - int(start > 0)], atol=1e-7)
    return total / 6


def cards(r):
    s = np.asarray([r["scores"][v] for v in VAR])
    position = 2 * r["edit"]["edited"] - 1
    gain = value(s[:, 1]) - value(s[:, 0])
    absolute = np.abs(s - s[:1])
    return np.column_stack(
        [
            [0, position, position],
            [0, position, -position],
            absolute[:, 1] - absolute[:, 0],
            np.full(3, gain),
            marginal(s),
        ]
    )


def evaluate(policy, scores):
    a, b, c = np.where(policy, scores[:, :, 1], scores[:, :, 0]).T
    return b - np.maximum(a, c)


def results(pred, scores, position):
    selected = pred > 0
    avg = evaluate(selected, scores)
    static = evaluate(selected[:, 1:2], scores)
    low = evaluate(np.zeros_like(selected), scores)
    oracle = scores[:, 1].max(1) - np.maximum(scores[:, 0].min(1), scores[:, 2].min(1))
    covered = selected == (position[:, None] > 0)
    return dict(
        n=len(scores),
        j=float(avg.mean()),
        wins=int(sum(avg > 0)),
        static=int(sum(static > 0)),
        low=int(sum(low > 0)),
        rescue=int(sum((avg > 0) & (low <= 0))),
        loss=int(sum((avg <= 0) & (low > 0))),
        oracle=int(sum(oracle > 0)),
        covered=covered.sum(0).tolist(),
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=32749)
    parser.add_argument("--inputs", choices=("all", "rgb", "vision"), default="all")
    args = parser.parse_args()
    runs = json.loads((OUT / "config.json").read_text())["parent_run_ids"]
    data = load(runs)
    x, targets, _, part, fam = pairs(data)
    y = torch.as_tensor(np.stack([cards(r) for r, _ in data]), dtype=torch.float32)
    s = np.array([[r["scores"][v] for v in VAR] for r, _ in data])
    train, val = part == "train", part == "val"
    mu = x[train].mean((0, 1, 2))
    sigma = x[train].std((0, 1, 2)).clamp_min(1e-6)
    idx = torch.arange(24) % 12
    mask = idx < 6 if args.inputs == "rgb" else idx >= 6 if args.inputs == "vision" else idx >= 0
    x = ((x - mu) / sigma) * mask
    scale = y[train].square().mean((0, 1)).sqrt().clamp_min(1e-6)
    save(
        "settings.json",
        dict(
            runs=runs,
            arms=TARGETS,
            features=args.inputs,
            mask=mask.tolist(),
            mu=mu.tolist(),
            sigma=sigma.tolist(),
            scale=scale.tolist(),
            seed=args.seed,
            steps=STEPS,
            batch=32,
            ids=[(r["id"], r["edit"]["t"]) for r, _ in data],
        ),
    )
    summary = {}
    for i, name in enumerate(TARGETS):
        net = train_head(name, x, y[:, :, i] / scale[i], train, val, args.seed)
        state = torch.load(OUT / (name + "-best.pt"), weights_only=False)
        net.load_state_dict(state["net"])
        pred = margins(net, x).detach().numpy()
        np.save(OUT / (name + "-preds.npy"), pred)
        obj = summary[name] = dict(step=state["step"])
        for group in ("scratch", "ring", "all"):
            take = (part == "test") & ((fam == group) | (group == "all"))
            obj[group] = results(pred[take], s[take], targets[take, 0].numpy())
        print(name, obj["all"])
    save("summary.json", summary)


if __name__ == "__main__":
    main()
