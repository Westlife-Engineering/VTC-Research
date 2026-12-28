"""One-support weak supervision. Production inference needs only a Routes object and weights."""
from __future__ import annotations

import argparse
from functools import lru_cache
from hashlib import sha256
import json
import os
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


SEED, EPOCHS, BATCH = 42, 36, 64
LOC = ("upper-left", "upper-right", "lower-left", "lower-right")
MODES = ("context", "point", "query")
# Input order to the shared local head.
POINT = ("wide", "wide_mean", "wide_knn4", "reverse", "local", "reverse_local",
         "z_wide", "z_reverse", "z_local", "z_reverse_local")
SELF = ("h_norm", "h_norm_max", "h_dispersion", "z_norm", "z_self")
CONTEXT = ("wide", "reverse", "local", "z_wide", "z_reverse", "z_local")


def _neighborhood(field, hw):
    """Mean over the valid 8-neighborhood, excluding the cell itself."""
    x = field.view(1, -1, *hw)
    def total(t):
        return F.avg_pool2d(t, 3, 1, 1, divisor_override=1) - t
    count = total(torch.ones_like(x[:, :1]))
    return (total(x) / count).view_as(field)


def _unit(x):
    return F.normalize(x.float(), dim=-1)


@torch.no_grad()
def descriptors(pair):
    """Compute direct and contextual descriptors once, in FP32, without coordinates or text."""
    if pair.hw != (16, 16) or len(pair.refs) != 1:
        raise ValueError("expected 448 square and a single support")
    q, r = pair.q, pair.refs[0]
    with torch.autocast(device_type=pair.z.device.type, enabled=False):
        a, b = (_unit(t["h16"]).flatten(0, 1) for t in (q, r))
        sim = a @ b.T
        d = (1 - sim.amax(1)).view(-1, 4)
        val = dict(wide=d.amax(1), wide_mean=d.mean(1),
                   wide_knn4=(1 - sim.topk(4, dim=1).values.mean(1)).view(-1, 4).amax(1),
                   reverse=(1 - sim.amax(0)).view(-1, 4).amax(1))
        sim.view(pair.n, 4, pair.n, 4).masked_fill_(pair.far[:, None, :, None], -torch.inf)
        val["local"] = (1 - sim.amax(1)).view(-1, 4).amax(1)
        val["reverse_local"] = (1 - sim.amax(0)).view(-1, 4).amax(1)
        z = _unit(q["z"])
        sim = z @ _unit(r["z"]).T
        val.update(z_wide=1-sim.amax(1), z_reverse=1-sim.amax(0))
        sim.masked_fill_(pair.far, -torch.inf)
        val.update(z_local=1-sim.amax(1), z_reverse_local=1-sim.amax(0))
        h_norm = q["h16"].float().norm(dim=2)
        within = z @ z.T
        within.fill_diagonal_(-torch.inf)
        val.update(h_norm=h_norm.mean(1), h_norm_max=h_norm.amax(1),
                   h_dispersion=1-a.view(pair.n, 4, -1).mean(1).norm(dim=1),
                   z_norm=q["z"].float().norm(dim=1), z_self=1-within.amax(1))
        field = torch.stack([val[key] for key in CONTEXT])
        ring = _neighborhood(field, pair.hw)
        image = field.mean(1, keepdim=True)
        return torch.cat([torch.stack([val[key] for key in POINT + SELF]),
                          field - ring, field - image], dim=0).T.contiguous()


def _inputs(x, mode):
    if mode == "context":
        return x
    if mode == "point":
        return x[..., :len(POINT)+len(SELF)]
    if mode == "query":
        return x[..., len(POINT):len(POINT)+len(SELF)]
    raise ValueError("unknown descriptor set")


def _extract(out):
    from .routes import Routes
    from .routes_map_extract import load, panel, SHA
    support = lru_cache(maxsize=120)(load)
    rows = panel()
    features = []
    with (out/"cache.jsonl").open("x") as f:
        for i, row in enumerate(rows):
            q, qk, qhash = load(row["view_id"], row["image_sha256"])
            r, rk, rhash = support(row["support_view_ids"][0], row["support_sha256s"][0])
            x = descriptors(Routes(q, [r]))
            assert torch.isfinite(x).all()
            features.append(x)
            f.write(json.dumps(dict(group=row["group_id"], query=qk, query_hash=qhash,
                                    support=rk, support_hash=rhash)) + "\n")
            if i % 64 == 0:
                print(i, "pairs", flush=True)
    batch = dict(features=torch.stack(features), train_sha256=SHA,
                 ids=[r["group_id"] for r in rows])
    with (out/"features.pt").open("xb") as f:
        torch.save(batch, f)
    print(batch["features"].shape, support.cache_info())


def _predict(x, model):
    """Raw per-cell logits. The first channel is the fixed initial ranking."""
    p = model["params"]
    u = ((x - p["mean"]) / p["sd"]).clamp(-6, 6)
    hidden = F.gelu(F.linear(u, p["w1"], p["b1"]))
    return u[..., 0] - 2 + F.linear(hidden, p["w2"], p["b2"]).squeeze(-1)


def _summarize(field):
    return field.topk(2, dim=-1).values.mean(dim=-1)


def load_scorer(path, expected_sha256, device="cpu"):
    """Verify the frozen artifact before loading it on the target device."""
    data = Path(path).read_bytes()
    if sha256(data).hexdigest() != expected_sha256:
        raise ValueError("wrong learned scorer digest")
    import io
    model = torch.load(io.BytesIO(data), map_location=device, weights_only=True)
    if model.get("format") != "lt-weak-v1" or model["mode"] not in (*MODES, "metric"):
        raise ValueError("unsupported scorer")
    return model


@torch.no_grad()
def learned_evidence(routes, model):
    """Returns a scalar confidence logit and 256 pre-sort logits in raster order."""
    with torch.autocast(device_type=routes.z.device.type, enabled=False):
        if model["mode"] == "metric":
            field = _metric_predict(_channels(routes), model)
        else:
            x = _inputs(descriptors(routes), model["mode"])
            field = _predict(x, model)
        return _summarize(field), field


def _loss(field, labels):
    # Weak positives only specify a quadrant. Top two scores drive detection.
    visible = labels >= 0
    logits = field.view(-1, 2, 8, 2, 8).amax((2, 4)).reshape(-1, 4)
    det = F.binary_cross_entropy_with_logits(_summarize(field), visible.float())
    loc = F.cross_entropy(logits, labels, ignore_index=-1, reduction="sum") / len(field)
    return det + loc


def _fit(x, labels, mode):
    """Receive training samples only. Negative label -1 means no visible defect."""
    torch.manual_seed(SEED)
    x = _inputs(x, mode).contiguous()
    std, mean = torch.std_mean(x, dim=(0, 1), unbiased=False)
    d = x.shape[-1]
    p = dict(mean=mean, sd=std.clamp_min(1e-5))
    params = dict(w1=nn.Parameter(torch.randn(16, d) / d**.5), b1=nn.Parameter(torch.zeros(16)),
                  w2=nn.Parameter(torch.zeros(1, 16)), b2=nn.Parameter(torch.zeros(1)))
    model = dict(format="lt-weak-v1", mode=mode, params={**p, **params})
    opt = torch.optim.AdamW(params.values(), lr=.005, weight_decay=.01, foreach=False)
    loss_curve = []
    for _ in range(EPOCHS):
        running = 0.
        for batch in torch.randperm(len(x)).split(BATCH):
            opt.zero_grad(set_to_none=True)
            loss = _loss(_predict(x[batch], model), labels[batch])
            loss.backward()
            nn.utils.clip_grad_norm_(list(params.values()), 2., error_if_nonfinite=True)
            opt.step()
            running += float(loss.detach()) * len(batch)
        loss_curve.append(running / len(x))
    model["params"] = {k: v.detach() for k, v in model["params"].items()}
    calibration = _summarize(_predict(x[labels < 0], model)).numpy()
    model["cut"] = float(np.quantile(calibration, .9, method="higher"))
    return model, loss_curve


def _save_model(path, model):
    with path.open("xb") as f:
        torch.save(model, f)
    return sha256(path.read_bytes()).hexdigest()


def _run(out, source):
    from .routes_map_extract import panel, SHA
    from .routes_map_score import folds
    rows = panel()
    data = torch.load(source, map_location="cpu", weights_only=True)
    assert data["train_sha256"] == SHA and data["ids"] == [r["group_id"] for r in rows]
    features = data["features"]
    assert features.shape == (768, 256, 27) and torch.isfinite(features).all()
    block = torch.from_numpy(folds(rows))
    labels = torch.tensor([LOC.index(r["loc"]) if r["visibility"] == "visible" else -1 for r in rows])
    bank = {mode: torch.zeros(len(rows), 256) for mode in MODES}
    bank["wide"] = features[:, :, 0]
    cuts = {k: [] for k in bank}
    by_fold = []
    for f in range(4):
        hold = block == f
        assert int(hold.sum()) == 192
        training = features[~hold]
        y = labels[~hold]
        raw = _summarize(training[y < 0, :, 0]).numpy()
        cuts["wide"].append(float(np.quantile(raw, .9, method="higher")))
        for mode in MODES:
            fitted, losses = _fit(training, y, mode)
            path = out/f"{mode}-{f}.pt"
            digest = _save_model(path, fitted)
            model = load_scorer(path, digest)
            # No held-out labels passed to fitting, normalization or prediction.
            bank[mode][hold] = _predict(_inputs(features[hold], mode), model)
            cuts[mode].append(model["cut"])
            by_fold.append(dict(fold=f, mode=mode, loss=losses, sha256=digest))
            print(f, mode, losses[0], losses[-1], model["cut"], flush=True)
    raw = dict(cuts=cuts, folds=block, ids=data["ids"], field=bank)
    _save_model(out/"oof.pt", raw)
    final, losses = _fit(features, labels, "context")
    digest = _save_model(out/"context.pt", final)
    with (out/"fit.json").open("x") as f:
        json.dump(dict(seed=SEED, epochs=EPOCHS, batch=BATCH, folds=by_fold, cuts=cuts,
                       sha256=digest, loss=losses, cut=final["cut"], train=SHA,
                       features_sha256=sha256(source.read_bytes()).hexdigest()), f, allow_nan=False, indent=2)
    print("final", digest, "cut", final["cut"], flush=True)


def _evaluate(fit, out):
    from .routes_map_extract import panel
    from .routes_map_score import auc, folds, fields
    rows = panel()
    oof = torch.load(fit/"oof.pt", map_location="cpu", weights_only=True)
    block = oof["folds"].numpy()
    assert np.array_equal(block, folds(rows)) and oof["ids"] == [r["group_id"] for r in rows]
    product = np.array([r["category"] for r in rows])
    vis = np.array([r["visibility"] for r in rows])
    code = np.array([r["code"] for r in rows])
    truth = np.array([LOC.index(r["loc"]) if r["loc"] in LOC else -1 for r in rows])
    pos = vis == "visible"
    assert np.array_equal(truth >= 0, pos)
    tiny = np.array([0 < r["mask_pixels"] <= 1048 for r in rows])
    baseline = fields(oof["field"]["wide"].numpy())[0] == truth
    results = {}
    by_product = {}
    for mode, tensor in oof["field"].items():
        assert torch.isfinite(tensor).all()
        pred, conf = fields(tensor.numpy())
        score = conf["top"]
        alarm = score > np.asarray(oof["cuts"][mode])[block]
        hit = pred == truth
        def stats(idx):
            p = idx & pos
            return dict(n=int(p.sum()), auc=auc(score[p], score[idx & ~pos]),
                        tiny_n=int((tiny & p).sum()), tiny_hit=int((tiny & p & hit).sum()),
                        tiny_tp=int((tiny & p & alarm).sum()), loc=int((p & hit).sum()),
                        rescued=int((p & hit & ~baseline).sum()), lost=int((p & ~hit & baseline).sum()),
                        tp=int((alarm & p).sum()), joint=int((alarm & p & hit).sum()),
                        fp_normal=int((idx & alarm & (vis == "normal")).sum()),
                        fp_invisible=int((idx & alarm & (vis == "invisible")).sum()))
        overall = stats(np.ones(len(rows), bool))
        per_fold = [stats(block == f) for f in range(4)]
        groups = [stats(product == p) for p in sorted(set(product))]
        by_product[mode] = np.array([[g["auc"], g["loc"], g["tiny_hit"], g["tiny_n"]] for g in groups])
        overall.update(fold_auc=float(np.mean([m["auc"] for m in per_fold])),
                       product_auc=float(by_product[mode][:, 0].mean()))
        results[mode] = dict(overall=overall, folds=per_fold,
                             slices={c: stats((code == c) | ~pos) for c in sorted(set(code[pos]))})
        print(mode, overall)
    draws = np.random.default_rng(SEED).integers(0, 24, (10000, 24))
    for mode in (k for k in ("context", "point", "metric") if k in results):
        for base in ("wide", "point") if mode == "context" else ("wide",):
            d = by_product[mode] - by_product[base]
            diff = d[draws].mean(1)[:, :3]
            diff[:, 1] /= 16
            diff[:, 2] /= by_product[base][draws][:, :, 3].mean(1)
            ci = np.quantile(diff, [.025, .975], axis=0).tolist()
            results[mode]["ci_vs_" + base] = ci
            print(mode, base, ci)
    with (out/"summary.json").open("x") as f:
        json.dump(results, f, allow_nan=False, indent=2)


def _cli():
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["extract", "fit", "evaluate", "channels", "metric", "audit"])
    ap.add_argument("out", type=Path)
    ap.add_argument("--source", type=Path)
    args = ap.parse_args()
    assert os.environ["CUDA_VISIBLE_DEVICES"] == "" and len(os.sched_getaffinity(0)) <= 6
    if args.step == "audit":
        _audit(args.out, args.source)
    elif args.step == "extract":
        _extract(args.out)
    elif args.step == "channels":
        _extract_channels(args.out)
    elif args.step == "metric":
        _run_metric(args.out, args.source)
    elif args.step == "fit":
        _run(args.out, args.source)
    else:
        _evaluate(args.source, args.out)


@torch.no_grad()
def _channels(pair):
    """Freeze wide's correspondence and worst patch. Keep its 1280 nonnegative costs."""
    if pair.hw != (16, 16) or len(pair.refs) != 1:
        raise ValueError("expected 448 square and a single support")
    with torch.autocast(device_type=pair.z.device.type, enabled=False):
        a, b = (_unit(t["h16"]).flatten(0, 1) for t in (pair.q, pair.refs[0]))
        match, where = (a @ b.T).max(1)
        worst = match.view(-1, 4).argmin(1)
        select = torch.arange(pair.n, device=a.device)*4 + worst
        gap = (a[select] - b[where[select]]).square() * .5
        # Calibrate the skip path with the actual cosine even for zero-norm patches.
        return torch.cat([(1 - match[select]).unsqueeze(-1), gap], dim=-1)


def _extract_channels(out):
    from .routes import Routes
    from .routes_map_extract import load, panel, SHA
    support = lru_cache(maxsize=120)(load)
    rows = panel()
    groups = []
    with (out/"cache.jsonl").open("x") as f:
        for i, row in enumerate(rows):
            q, qk, qhash = load(row["view_id"], row["image_sha256"])
            r, rk, rhash = support(row["support_view_ids"][0], row["support_sha256s"][0])
            x = _channels(Routes(q, [r]))
            assert torch.isfinite(x).all()
            torch.testing.assert_close(x[:, 0], x[:, 1:].sum(-1), atol=2e-6, rtol=1e-5)
            groups.append(x)
            f.write(json.dumps(dict(group=row["group_id"], query=qk, query_hash=qhash,
                                    support=rk, support_hash=rhash)) + "\n")
            if len(groups) == 32:
                with (out/f"channels-{i//32:02d}.pt").open("xb") as file:
                    torch.save(dict(train_sha256=SHA, features=torch.stack(groups)), file)
                groups.clear()
                print(i+1, "pairs", flush=True)
    assert not groups


def _weights(theta):
    raw = 1 + .75*torch.tanh(theta)
    return raw / raw.mean()


def _metric_predict(x, model):
    p = model["params"]
    evidence = x[..., 0] + x[..., 1:] @ (_weights(p["theta"]) - 1)
    return (evidence - p["center"]) * p["scale"] + p["bias"]


def _candidates(x):
    # Computational shortcut during optimization only: eight candidates from
    # each quadrant, chosen by wide without access to the target quadrant.
    b, _, d = x.shape
    idx = x[..., 0].view(b, 2, 8, 2, 8).transpose(2, 3).reshape(b, 4, 64)
    which = idx.argsort(dim=2, descending=True, stable=True)[:, :, :8]
    starts = x.new_tensor([0, 8, 128, 136], dtype=torch.long).view(1, 4, 1)
    flat = (which//8)*16 + (which%8) + starts
    return x[torch.arange(b)[:, None, None], flat]


def _fit_metric(x, labels):
    torch.manual_seed(SEED)
    base = _summarize(x[..., 0].flatten(1))
    theta = nn.Parameter(torch.zeros(x.shape[-1]-1))
    bias = nn.Parameter(torch.zeros(()))
    model = dict(format="lt-weak-v1", mode="metric", params=dict(
        theta=theta, bias=bias, center=base.mean(), scale=base.std().clamp_min(.05).reciprocal()))
    opt = torch.optim.Adam([theta, bias], lr=.02, foreach=False)
    curve = []
    for _ in range(EPOCHS):
        running = 0.
        for batch in torch.randperm(len(x)).split(BATCH):
            y = labels[batch]
            field = _metric_predict(x[batch], model)
            det = F.binary_cross_entropy_with_logits(_summarize(field.flatten(1)), (y >= 0).float())
            loc = F.cross_entropy(field.amax(2), y, ignore_index=-1, reduction="sum") / len(y)
            loss = det + loc + .1*theta.square().mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_([theta, bias], 2., error_if_nonfinite=True)
            opt.step()
            running += float(loss.detach()) * len(y)
        curve.append(running / len(x))
    model["params"] = {k: v.detach() for k, v in model["params"].items()}
    return model, curve


def _stability(models):
    from itertools import combinations
    weights = [_weights(m["params"]["theta"]).double().numpy() for m in models]
    def profile(w):
        d = w - 1
        return dict(effective=float(w.sum()**2/(w@w)), effective_delta=float((d@d)**2/(d**4).sum()),
                    minimum=float(w.min()), maximum=float(w.max()), std=float(w.std()),
                    high=w.argsort()[-8:][::-1].tolist(), low=w.argsort()[:8].tolist())
    pairs = []
    for i, j in combinations(range(4), 2):
        a, b = weights[i], weights[j]
        high = len(set(a.argsort()[-128:]) & set(b.argsort()[-128:]))
        low = len(set(a.argsort()[:128]) & set(b.argsort()[:128]))
        pairs.append(dict(folds=[i, j], pearson=float(np.corrcoef(a, b)[0, 1]),
                          spearman=float(np.corrcoef(a.argsort().argsort(), b.argsort().argsort())[0, 1]),
                          high=high, low=low, sign=float(((a-1)*(b-1) > 0).mean())))
    return dict(pairs=pairs, folds=[profile(w) for w in weights[:4]], final=profile(weights[4]))


def _run_metric(out, source):
    from .routes_map_extract import panel, SHA
    from .routes_map_score import folds
    rows = panel()
    block = torch.from_numpy(folds(rows))
    labels = torch.tensor([LOC.index(r["loc"]) if r["visibility"] == "visible" else -1 for r in rows])
    assert (source/"cache.jsonl").read_bytes() == (source.parent/"cache.jsonl").read_bytes()
    def chunks():
        for i in range(24):
            part = torch.load(source/f"channels-{i:02d}.pt", map_location="cpu", weights_only=True)
            assert part["train_sha256"] == SHA and part["features"].shape == (32, 256, 1281)
            yield part["features"]

    selected = torch.cat([_candidates(x) for x in chunks()])
    baseline = torch.load(source.parent/"features.pt", map_location="cpu", weights_only=True)
    assert baseline["ids"] == [r["group_id"] for r in rows]
    wide = baseline["features"][..., 0].clone()
    assert torch.equal(_candidates(wide.unsqueeze(-1))[..., 0], selected[..., 0])
    models, results = [], []
    field, cuts = {"wide": wide, "metric": torch.zeros_like(wide)}, {"wide": [], "metric": []}
    for f in range(5):
        train = block != f
        model, losses = _fit_metric(selected[train], labels[train])
        # All cells are scored for threshold calibration and inference.
        pred = torch.cat([_metric_predict(x, model) for x in chunks()])
        assert torch.isfinite(pred).all()
        neg = train & (labels < 0)
        model["cut"] = float(np.quantile(_summarize(pred[neg]).numpy(), .9, method="higher"))
        if f < 4:
            field["metric"][~train] = pred[~train]
            cuts["metric"].append(model["cut"])
            cuts["wide"].append(float(np.quantile(_summarize(wide[neg]).numpy(), .9, method="higher")))
        path = out/("metric.pt" if f == 4 else f"metric-{f}.pt")
        digest = _save_model(path, model)
        models.append(load_scorer(path, digest))
        results.append(dict(fold=f if f < 4 else None, sha256=digest, loss=losses, cut=model["cut"]))
        print(f, losses[0], losses[-1], digest, flush=True)
    with (out/"fit.json").open("x") as file:
        json.dump(dict(seed=SEED, epochs=EPOCHS, batch=BATCH, train=SHA, models=results,
                       stability=_stability(models)), file, indent=2, allow_nan=False)
    _save_model(out/"oof.pt", dict(cuts=cuts, folds=block, ids=baseline["ids"], field=field))


def _audit(out, root):
    """Assess disjoint refits, identity replay and left-tail ROC. Diagnostic only."""
    from itertools import combinations
    from .routes import Routes
    from .routes_map_extract import panel, load
    from .routes_map_score import folds, auc
    rows = panel()
    block = torch.from_numpy(folds(rows))
    labels = torch.tensor([LOC.index(r["loc"]) if r["visibility"] == "visible" else -1 for r in rows])
    selected = []
    for file in sorted((root/"channels").glob("channels-*.pt")):
        chunk = torch.load(file, map_location="cpu", weights_only=True)["features"]
        selected.append(_candidates(chunk))
    selected = torch.cat(selected)
    checks = {}
    disjoint = []
    # Every split here contains 12 products, including all their supports.
    for a in combinations(range(4), 2):
        if 0 not in a:
            continue
        g = (block == a[0]) | (block == a[1])
        weights = []
        for side, keep in enumerate((g, ~g)):
            fit, curve = _fit_metric(selected[keep], labels[keep])
            w = _weights(fit["params"]["theta"]).numpy()
            weights.append(w)
            checks[f"{a[1]}-{side}"] = dict(objective=curve, weights=w.tolist())
        x, y = weights
        disjoint.append(dict(positive_half=a, pearson=float(np.corrcoef(x,y)[0, 1]),
            spearman=float(np.corrcoef(x.argsort().argsort(), y.argsort().argsort())[0, 1]),
            high=len(set(x.argsort()[-128:]) & set(y.argsort()[-128:])),
            low=len(set(x.argsort()[:128]) & set(y.argsort()[:128]))))
    report = dict(disjoint=disjoint, weights=checks, roc={}, replay=[])
    for folder, modes in (("fit", ("wide", "context", "point", "query")), ("metric-v2", ("metric",))):
        path = root / folder
        oof = torch.load(path/"oof.pt", map_location="cpu", weights_only=True)
        ledger = json.loads((path/"fit.json").read_bytes())
        for mode in modes:
            score = _summarize(oof["field"][mode]).numpy()
            scores = []
            for f in range(4):
                ids = np.flatnonzero(block.numpy() == f)
                y = labels[ids].numpy()
                p = score[ids][y >= 0]
                n = score[ids][y < 0]
                # At most 10 false positives out of 96. A partial AUC normalized
                # by this width is the probability of beating a tail negative.
                hard = np.sort(n)[-10:]
                visible_ids = [i for i in ids if labels[i] >= 0 and rows[i]["mask_pixels"] <= 1048]
                scores.append(dict(auc=auc(p,n), hard=auc(p,hard), tiny_auc=auc(score[visible_ids],n),
                                   tiny_hard=auc(score[visible_ids],hard)))
                if mode == "wide":
                    continue
                sha = (ledger["models"][f] if mode == "metric" else
                       next(m for m in ledger["folds"] if m["fold"] == f and m["mode"] == mode))["sha256"]
                m = load_scorer(path/f"{mode}-{f}.pt", sha)
                for i in ids[:2]:
                    r = rows[i]
                    pair = Routes(load(r["view_id"], r["image_sha256"])[0],
                                  [load(r["support_view_ids"][0], r["support_sha256s"][0])[0]])
                    pred, raw = learned_evidence(pair, m)
                    torch.testing.assert_close(raw, oof["field"][mode][i], atol=1e-5, rtol=1e-5)
                    torch.testing.assert_close(pred, torch.tensor(score[i]), atol=1e-5, rtol=1e-5)
                    report["replay"].append((mode, r["group_id"]))
            report["roc"][mode] = {k: float(np.mean([v[k] for v in scores])) for k in scores[0]}
    with (out/"audit.json").open("x") as f:
        json.dump(report, f, allow_nan=False, indent=2)
    print(disjoint, report["roc"], len(report["replay"]))


if __name__ == "__main__":
    _cli()
