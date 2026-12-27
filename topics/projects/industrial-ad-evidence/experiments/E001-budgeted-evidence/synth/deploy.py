"""D3r. Apply every model in all 144 regions, independent of edit locations."""

import argparse
import json

import numpy as np
import torch

from common import OUT, PRODUCTS, EXPAND, expired, metrics, paired, parent_file, product_rows, save
from engine import Engine
from roles.data import load_rgb
from synth.edits import base_image, layouts
from synth.measure import evaluate
from synth.proposal import VAR, GROUPS, population, edit_at, features, reference
from synth.train import ARMS, network, load


def heads(run):
    meta = json.loads(parent_file(run, "settings.json").read_text())
    models = {}
    for name in meta.get("arms", ARMS):
        state = torch.load(parent_file(run, name + "-best.pt"), map_location="cpu", weights_only=False)
        net = network()
        net.load_state_dict(state["net"])
        models[name] = net.eval()
    return (
        models,
        torch.tensor(meta["mu"]),
        torch.tensor(meta["sigma"]),
        torch.tensor(meta.get("mask", [True] * 24)),
    )


def choose(feat, params):
    def select(s):
        return np.sort(GROUPS[np.arange(144), s[GROUPS].argmax(1)])

    models, mu, sigma, mask = params
    x = ((torch.tensor(feat) - mu) / sigma) * mask
    logits = {name: net(x).squeeze(-1).detach().numpy() for name, net in models.items()}
    picks = {name: select(v) for name, v in logits.items()}
    picks["direct"] = select(feat[:, 8])
    logits["direct"] = feat[:, 8]
    top2 = {name: float(np.sort(v)[-2:].mean()) for name, v in logits.items()}
    return picks, top2


def read(engine, prep, feat, params):
    fixed = layouts(0)
    paths = {k: fixed[k] for k in ("k144", "mean", "full")}
    picks, top2 = choose(feat, params)
    for name, ix in picks.items():
        assert len(set(ix)) == 144
        paths[name] = (ix, ix)
    answers = {k: evaluate(engine, prep, *spec)["score"] for k, spec in paths.items()}
    return answers, {k: v.tolist() for k, v in picks.items()}, top2


def real(engine, bank, product, params):
    rows = product_rows(
        product, domain="extension" if product in EXPAND else "manifest", roles=("fit", "dev")
    )
    seq = rows["fit"] + rows["dev"]
    if product in EXPAND:
        assert all(r["cohort"] == "expand" for r in seq)
    n = len(rows["fit"])
    records = []
    with (OUT / "real.jsonl").open("x") as f:
        for i, r in enumerate(seq):
            expired()
            im = base_image(load_rgb(r))
            prep = engine.prepare(im, taps=(16,))
            ans, picks, top2 = read(engine, prep, features(im, prep, bank), params)
            obj = dict(id=r["id"], scores=ans, picks=picks, top2=top2)
            print(json.dumps(obj), file=f, flush=True)
            records.append(obj)
            if i % 10 == 0:
                print(i + 1, len(seq))
    paired(records, seq)
    summary = {}
    base = None
    for name in records[0]["scores"]:
        scores = [r["scores"][name] for r in records]
        stat, alerts = metrics(
            scores[n:], [r["label"] for r in rows["dev"]], [r["tiny"] for r in rows["dev"]], scores[:n], base
        )
        summary[name] = stat
        if base is None:
            base = alerts
    return summary


def synthetic(engine, bank, product, params, run):
    meta = json.loads(parent_file(run, "settings.json").read_text())
    teacher = {(r["id"], r["edit"]["t"]): (r, arr) for r, arr in load(meta["runs"]) if r["part"] == "test"}
    records = []
    with (OUT / "synthetic.jsonl").open("x") as f:
        for row in population():
            if row["part"] != "test" or row["product"] != product:
                continue
            expired()
            base = base_image(load_rgb(row))
            clean = None
            for t in range(12):
                ref, arr = teacher[(row["id"], t)]
                images, edit = edit_at(row, base, t)
                assert all(edit[k] == ref["edit"][k] for k in edit)
                results = {}
                for im, v, expected in zip(images, VAR, arr, strict=True):
                    if v == "base" and clean is not None:
                        results[v] = clean
                        continue
                    prep = engine.prepare(im, taps=(16,))
                    feat = features(im, prep, bank)
                    np.testing.assert_allclose(feat, expected, atol=1e-5, rtol=1e-5)
                    scores, picks, top2 = read(engine, prep, feat, params)
                    results[v] = dict(scores=scores, picks=picks, top2=top2)
                    if v == "base":
                        clean = results[v]
                obs = dict(id=row["id"], edit=edit, results=results)
                records.append(obs)
                print(json.dumps(obs), file=f, flush=True)
            print(product, len(records))
    assert len(records) == 48
    summary = {}
    for fam in ("scratch", "ring"):
        sub = [r for r in records if r["edit"]["family"] == fam]
        stats = summary[fam] = {}
        for name in records[0]["results"]["base"]["scores"]:
            a, b, c = np.asarray([[r["results"][v]["scores"][name] for v in VAR] for r in sub]).T
            j = b - np.maximum(a, c)
            if name == "k144":
                old = j > 0
            item = stats[name] = dict(
                n=len(j),
                wins=int(sum(j > 0)),
                j=float(j.mean()),
                gain=int(sum((j > 0) & ~old)),
                loss=int(sum((j <= 0) & old)),
            )
            if name in records[0]["results"]["defect"]["picks"]:
                item["covered"] = int(
                    sum(
                        r["edit"]["candidates"][r["edit"]["edited"]] in r["results"]["defect"]["picks"][name]
                        for r in sub
                    )
                )
    return summary


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("product", choices=PRODUCTS + EXPAND)
    parser.add_argument("kind", choices=("real", "synthetic"))
    args = parser.parse_args()
    (run,) = json.loads((OUT / "config.json").read_text())["parent_run_ids"]
    params = heads(run)
    engine = Engine()
    if args.product in EXPAND:
        assert args.kind == "real"
    bank = reference(engine, args.product)
    summary = (
        real(engine, bank, args.product, params)
        if args.kind == "real"
        else synthetic(engine, bank, args.product, params, run)
    )
    save("summary.json", summary)
    print(summary)


if __name__ == "__main__":
    main()
