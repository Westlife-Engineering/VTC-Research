"""D3h. Paired utility regression, with common samples, initialization and steps."""

import argparse
import json

import numpy as np
import torch
from torch import nn

from common import OUT, expired, parent_file, read_jsonl, save
from synth.proposal import VAR, population

ARMS = ("position", "recon", "absolute", "delta", "paired")
ORDINAL = ("sign", "win")
STEPS = 320


def network():
    return nn.Sequential(nn.Linear(24, 32), nn.SiLU(), nn.Linear(32, 1, bias=False))


def labels(row):
    s = row["scores"]
    base, defect, light = [np.array(s[k]) for k in VAR]
    d = defect - base
    j = d - np.maximum(light - base, 0)
    edit = row["edit"]
    return [2 * edit["edited"] - 1, edit["recon"], abs(d[1]) - abs(d[0]), d[1] - d[0], j[1] - j[0]], j


def load(runs):
    items, source = {}, set()
    for run in runs:
        source.add(json.loads(parent_file(run, "source.json").read_text())["synth/proposal.py"])
        ids = json.loads(parent_file(run, "selection.json").read_text())["ids"]
        rows = read_jsonl(parent_file(run, "teacher.jsonl"))
        assert [(r["id"], r["edit"]["t"]) for r in rows] == [(i, t) for i in ids for t in range(12)]
        for i, key in enumerate(ids):
            assert key not in items
            f = np.load(parent_file(run, key + ".npy"))
            items[key] = (rows[i * 12 : i * 12 + 12], f)
    pop = population()
    assert len(source) == 1 and set(items) == {r["id"] for r in pop}
    dataset = []
    for r in pop:
        examples, feats = items[r["id"]]
        for obs, v in zip(examples, feats, strict=True):
            assert obs["product"] == r["product"] and obs["part"] == r["part"]
            dataset.append((obs, v))
    return dataset


def pairs(dataset):
    x, y, j, part, shapes = [], [], [], [], []
    for r, f in dataset:
        outputs, values = labels(r)
        x.append(f[:, r["edit"]["candidates"]])
        y.append(outputs)
        j.append(values)
        part.append(r["part"])
        shapes.append(r["edit"]["family"])
    return (
        torch.tensor(np.stack(x), dtype=torch.float32),
        torch.tensor(y, dtype=torch.float32),
        np.array(j),
        np.array(part),
        np.array(shapes),
    )


def margins(net, x):
    logits = net(x).squeeze(-1)
    return logits[..., 1] - logits[..., 0]


def train_head(name, x, y, train, val, seed, resume=None):
    torch.manual_seed(seed)
    net = network()
    optimizer = torch.optim.AdamW(net.parameters(), lr=0.003, weight_decay=0.01)
    best, path, log, start = float("inf"), OUT / (name + "-best.pt"), [], 0
    xt, yt = x[train], y[train]
    xv, yv = x[val], y[val]
    if resume is not None:
        state = torch.load(parent_file(resume, name + "-last.pt"), map_location="cpu", weights_only=False)
        assert state["seed"] == seed and state["name"] == name
        net.load_state_dict(state["net"])
        optimizer.load_state_dict(state["optimizer"])
        torch.set_rng_state(state["rng"])
        log, start, best = state["trace"], state["step"], state["best"]
        path.write_bytes(parent_file(resume, name + "-best.pt").read_bytes())
    loss_fn = nn.MSELoss()
    for step in range(start + 1, STEPS + 1):
        ix = torch.randint(len(xt), (32,))
        loss = loss_fn(margins(net, xt[ix]), yt[ix])
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        if step % 20 == 0:
            with torch.no_grad():
                vl = float(loss_fn(margins(net, xv), yv))
                tl = float(loss_fn(margins(net, xt), yt))
            assert np.isfinite(vl + tl)
            log.append(dict(step=step, train=tl, val=vl))
            state = dict(
                name=name,
                seed=seed,
                net=net.state_dict(),
                optimizer=optimizer.state_dict(),
                step=step,
                rng=torch.get_rng_state(),
                trace=log,
                best=min(best, vl),
            )
            if vl < best:
                best = vl
                torch.save(state, path)
            torch.save(state, OUT / (name + "-last.pt"))
            expired()
    return net


@torch.inference_mode()
def metrics(p, j, y):
    chosen = (p[:, 1] > 0).astype(int)
    selected = j[np.arange(len(j)), chosen]
    d = j[:, 1] - j[:, 0]
    return dict(
        n=len(p),
        covered=int(sum(chosen == (y[:, 0] > 0))),
        pair_gain=float(np.mean(selected - j[:, 0])),
        agreement=int(sum((chosen == (d > 0)) & (d != 0))),
        nonzero=int(sum(d != 0)),
        baseline=int(sum(j[:, 0] > 0)),
        wins=int(sum(selected > 0)),
        oracle=int(sum(j.max(1) > 0)),
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=32749)
    parser.add_argument("--resume")
    parser.add_argument("--ordinal", action="store_true")
    parser.add_argument("--inputs", choices=("all", "rgb", "vision", "layer16"), default="all")
    args = parser.parse_args()
    runs = json.loads((OUT / "config.json").read_text())["parent_run_ids"]
    if args.resume:
        assert args.resume in runs
        runs.remove(args.resume)
        old = json.loads(parent_file(args.resume, "settings.json").read_text())
        assert old["runs"] == runs
    data = load(runs)
    x, y, j, split, shape = pairs(data)
    arms = ARMS
    if args.ordinal:
        signs = torch.tensor(np.sign(np.round(j[:, 1] - j[:, 0], 6)), dtype=y.dtype)
        wins = torch.tensor((j[:, 1] > 0).astype(int) - (j[:, 0] > 0).astype(int), dtype=y.dtype)
        y = torch.cat([y, signs[:, None], wins[:, None]], dim=1)
        arms = ARMS + ORDINAL
    train = split == "train"
    val = split == "val"
    assert sum(train) == 240 and sum(val) == 48 and sum(split == "test") == 96
    mu = x[train, 1].mean((0, 1))
    sigma = x[train, 1].std((0, 1)).clamp_min(1e-6)
    idx = torch.arange(24) % 12
    mask = idx < 6 if args.inputs == "rgb" else idx >= 6 if args.inputs == "vision" else idx >= 0
    if args.inputs == "layer16":
        mask = (idx >= 6) & (idx < 9)
    x = ((x - mu) / sigma) * mask
    scale = y[train].square().mean(0).sqrt().clamp_min(1e-6)
    settings = dict(
        runs=runs,
        arms=arms,
        features=args.inputs,
        mask=mask.tolist(),
        mu=mu.tolist(),
        sigma=sigma.tolist(),
        scale=scale.tolist(),
        seed=args.seed,
        ids=[(r["id"], r["edit"]["t"]) for r, _ in data],
        train=240,
        val=48,
        test=96,
        steps=STEPS,
        batch=32,
    )
    save("settings.json", settings)
    summary = {}
    for k, name in enumerate(arms):
        net = train_head(name, x[:, 1], y[:, k] / scale[k], train, val, args.seed, args.resume)
        state = torch.load(OUT / (name + "-best.pt"), weights_only=False)
        net.load_state_dict(state["net"])
        p = margins(net, x).detach().numpy()
        np.save(OUT / (name + "-preds.npy"), p)
        result = summary[name] = dict(step=state["step"])
        for fam in ("scratch", "ring"):
            keep = (split == "test") & (shape == fam)
            result[fam] = metrics(p[keep], j[keep], y.numpy()[keep])
        print(name, result)
    save("summary.json", summary)


if __name__ == "__main__":
    main()
