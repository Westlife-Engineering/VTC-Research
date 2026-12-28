"""B3. Replay a frozen 1-shot wide Adapter at three query budgets on CPU."""
from __future__ import annotations

import argparse
from collections import Counter
import csv
from functools import lru_cache
import hashlib
import json
import os
from pathlib import Path
import sys

import numpy as np
import torch

from .score import tables
from .score_io import check, load_manifest, load_predictions, read_jsonl

K = (16, 64, 112)
FIELDS = ("vis", "type", "loc")
RIDGE = 0.1
SEED = 20261228
SIZES = {"route": 768, "dev1": 192, "dev2": 192}
LOCK = {
    "route": "0d34b6ea2ae1b87f2a7548a88be6148354255776f19f73f456517dc433c0e43a",
    "dev1": "688bb78b027d5c9e7b74ff832893d28f587949f1520cf456bf5bf69e3cac8fdc",
    "dev2": "b4ca7277a0595e98c3504deba7f00918db7f052e039119e5734786614c652eb6",
}
FEATURES = ("p50", "p75", "p90", "p95", "p99", "peak", "top2", "mad",
            "gap16_64", "gap64_112", "spread", "entropy",
            "sse2", "weighted_sse2", "sse4", "weighted_sse4")


@torch.no_grad()
def image_features(routes):
    """Read only the full query and first locked support. No question or candidate outputs."""
    check(routes.hw == (16, 16) and len(routes.refs) == 1, "expected 448 square, 1-shot")
    d = np.asarray(routes.wide, dtype=np.float64)
    check(d.shape == (256,) and np.isfinite(d).all(), "invalid wide map")
    quantiles = np.quantile(d, [.5, .75, .9, .95, .99])
    order = np.sort(d)[::-1]
    w = np.maximum(d - quantiles[0], 0)
    w = w / w.sum() if w.sum() else np.full(256, 1/256)
    xy = np.indices(routes.hw).reshape(2, -1) / 15
    spread = (w * (xy - (xy @ w)[:, None])**2).sum()
    entropy = -(w * np.log(np.maximum(w, 1e-16))).sum() / np.log(len(w))
    values = [*quantiles, order[0], order[:2].mean(), np.median(np.abs(d - quantiles[0])),
              order[:16].mean()-order[16:64].mean(), order[16:64].mean()-order[64:112].mean(),
              spread, entropy]
    z = routes.z.float()
    energy = z.square().sum(1).mean().clamp_min(1e-12)
    for side in (2, 4):
        blocks = z.reshape(16//side, side, 16//side, side, -1)
        residual = blocks - blocks.mean((1, 3), keepdim=True)
        error = (residual.square().sum(-1).reshape(-1) / energy).cpu().numpy()
        values.extend([error.mean(), w @ error])
    return _matrix([values], len(FEATURES))[0]


def _matrix(x, width):
    x = np.asarray(x, dtype=np.float64)
    check(x.ndim == 2 and len(x) and x.shape[1] == width and np.isfinite(x).all(), "invalid matrix")
    return x


def exact_budget(gain, total=None):
    """Maximize total predicted gain at fixed total (default 64*N). A DP state counts 48-token increments."""
    u = _matrix(gain, 3)
    n = len(u)
    total = 64*n if total is None else total
    check(isinstance(total, (int, np.integer)) and 16*n <= total <= 112*n and (total-16*n)%48 == 0,
          "infeasible total")
    target = (total-16*n)//48
    prev = np.full(target+1, -np.inf)
    prev[0] = 0
    choice = np.zeros((n, target+1), dtype=np.uint8)
    for i, row in enumerate(u):
        best = np.full_like(prev, -np.inf)
        for j in (1, 0, 2):  # In a tie for this state, prefer 64, then 16, then 112.
            if j <= target:
                candidate = prev[:target+1-j] + row[j]
                better = candidate > best[j:]
                choice[i, j:][better] = j
                best[j:][better] = candidate[better]
        prev = best
    picks = np.empty(n, dtype=int)
    for i in reversed(range(n)):
        j = int(choice[i, target])
        picks[i] = K[j]
        target -= j
    check(target == 0 and picks.sum() == total, "infeasible replay")
    return picks


def _prices(gain):
    """Thresholds for leaving 16 and reaching 112. The 64 option may be dominated."""
    a, b, c = _matrix(gain, 3).T
    skip = (c-a) / 96.
    return np.column_stack([np.maximum((b-a)/48., skip), np.minimum((c-b)/48., skip)])


def calibrate(gain):
    # At most N increments above 16 for N training items. Exact ties choose cheaper.
    prices = _prices(gain)
    n = len(prices)
    return max(0., float(np.partition(prices.ravel(), n-1)[n-1]))


def online_budget(gain, eta):
    """No batch statistics. Equivalent to argmax(gain - eta*K), breaking ties to cheap."""
    check(np.isfinite(eta) and eta >= 0, "invalid cost")
    return 16 + 48 * (_prices(gain) > eta).sum(1)


def predict(model, features):
    """One output vector per input. Coefficients use the same frozen scaling for all panels."""
    x = _matrix(features, len(FEATURES))
    check(model["features"] == list(FEATURES) and model["k"] == list(K), "wrong B3 schema")
    x = (x - model["center"]) / model["scale"]
    y = (x[:, :, None] * np.asarray(model["coef"])[None]).sum(1) + model["intercept"]
    return _matrix(np.column_stack([np.zeros(len(y)), y]), 3)


def choose_one(model, routes):
    """Deployable single-image interface. Reuses Routes.wide without re-running the selector."""
    return int(online_budget(predict(model, [image_features(routes)]), model["eta"])[0])


def fit(features, loss, *, panel, manifest_sha256):
    """Training targets have shape (image, budget, field). Fits one image decision, not three."""
    check(panel == "route" and manifest_sha256 == LOCK["route"], "B3 training split only")
    x = _matrix(features, len(FEATURES))
    loss = np.asarray(loss, dtype=np.float64)
    check(loss.shape == (len(x), 3, 3) and np.isfinite(loss).all() and loss.min() >= 0, "bad CE")
    center, scale = x.mean(0), x.std(0)
    scale[scale < 1e-9] = 1.
    z = (x-center) / scale
    task = loss.mean(2)
    y = task[:, :1] - task[:, 1:]
    intercept = y.mean(0)
    coef = np.linalg.solve(z.T @ z + len(x)*RIDGE*np.eye(z.shape[1]), z.T @ (y-intercept))
    model = dict(features=list(FEATURES), k=list(K), center=center.tolist(), scale=scale.tolist(),
                 coef=coef.tolist(), intercept=intercept.tolist(), penalty=RIDGE,
                 field_k=exact_budget(-loss.mean(0).T).tolist(), train_sha256=manifest_sha256)
    gains = predict(model, x)
    model["eta"] = calibrate(gains)
    model["train_online_mean"] = float(online_budget(gains, model["eta"]).mean())
    return model


def policies(model, features):
    """Freeze all label-free policies before replaying any development counterfactuals."""
    x = _matrix(features, len(FEATURES))
    gains = predict(model, x)
    n = len(x)
    rng = np.random.default_rng(SEED)
    choices = {f"fixed{k}": np.full(n, k) for k in K}
    # For mean 64 the only nontrivial two-level mixture uses 16 and 112.
    ends = np.full(n, 64)
    ends[:n//2], ends[n-n//2:] = 16, 112
    choices["random_ends"] = rng.permutation(ends)
    choices["peak_prior"] = ends[np.argsort(np.argsort(x[:, FEATURES.index("top2")], kind="stable"))]
    choices["offline"] = exact_budget(gains)
    choices["online"] = online_budget(gains, model["eta"])
    for name in ("offline", "online"):
        choices[name+"_shuffle"] = rng.permutation(choices[name])
    # Retrospective control. Match the realized online spend by two adjacent fixed levels.
    increments = int((choices["online"].sum() - 16*n)//48)
    low, remainder = divmod(increments, n)
    adjacent = np.full(n, 16+48*low)
    adjacent[:remainder] += 48
    choices["online_adjacent"] = rng.permutation(adjacent)
    out = {name: np.repeat(ks[:, None], len(FIELDS), axis=1) for name, ks in choices.items()}
    out["field_only"] = np.tile(model["field_k"], (n, 1))
    return gains, out


def oracles(loss, hits, total=None):
    """Scoring diagnostics only. Each decision is shared by all three fields."""
    return {"oracle_"+name: np.repeat(exact_budget(score, total)[:, None], 3, axis=1)
            for name, score in (("ce", -loss.mean(2)), ("accuracy", hits.sum(2)))}


def _sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _write(path, data):
    with path.open("x") as stream:
        json.dump(data, stream, indent=2, allow_nan=False)
        stream.write("\n")


def _csv(path, data):
    with path.open("x", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(data[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(data)


def _read(path, files):
    raw = path.read_bytes()
    files.append(dict(path=str(path.resolve()), sha256=hashlib.sha256(raw).hexdigest()))
    return json.loads(raw)


def _inputs(runs, root, files):
    """Require one complete, unsharded three-panel worker per K and an identical host."""
    total = sum(SIZES.values())
    by_k = {}
    identities = []
    expected = {str(root/"manifests"/(panel+".jsonl")): sha for panel, sha in LOCK.items()}
    for d in runs:
        c = _read(d/"config.json", files)
        result = _read(d/"result.json", files)
        status = _read(d/"exit.json", files)
        k = c["k"]
        check(status["status"] == "passed" and result["complete"] and result["processed"] == total
              and result["predictions"] == 3*total, "incomplete worker")
        check(c["action"] == "eval" and c["panels"] == list(LOCK) and c["manifests"] == expected
              and c["routes"] == ["wide"] and c["fields"] == list(FIELDS)
              and c.get("micro_eval", len(FIELDS)) == 3 and c["side"] == 448 and c["taps"] == [16]
              and c["slots"] == [0] and c["ref_k"] == [16] and c["start"] == 0
              and c["stop"] is None and c["stride"] == 1, "unexpected B3 protocol")
        check(k in K and k not in by_k, "missing or duplicate budget")
        check(c["adapter"] in ("m512", "e1_map") and c["arch"] == "m512"
              and c.get("feature") == (None if c["adapter"] == "m512" else "map")
              and c.get("control", "aligned") == "aligned", "unexpected Adapter")
        identity = {name: c[name] for name in ("adapter", "init_sha256", "model_revision",
                    "dataset_revision", "precision", "attention", "source_hash", "env_hash", "seed")}
        identity.update(weights=result["weights"], math_lm=c.get("math_lm", False))
        identities.append(identity)
        by_k[k] = d
    check(set(by_k) == set(K) and all(v == identities[0] for v in identities), "mixed runs or weights")
    return [by_k[k] for k in K], identities[0]


def _features(path, files, out):
    """Retain only locked cache keys for joins. Names and metadata never enter the regressor."""
    from .routes import Routes
    from .routes_map_extract import load
    ref = lru_cache(maxsize=120)(load)
    images = [(r["view_id"], r["image_sha256"], r["support_view_ids"][0], r["support_sha256s"][0])
              for r in read_jsonl(path, files)]
    check(files[-1]["sha256"] == LOCK[path.stem], "changed panel")
    data = []
    with (out/f"{path.stem}.features.jsonl").open("x") as stream:
        for qid, qsha, rid, rsha in images:
            q, qkey, qhash = load(qid, qsha)
            r, rkey, rhash = ref(rid, rsha)
            f = image_features(Routes(q, [r]))
            data.append(f)
            stream.write(json.dumps(dict(query=qkey, support=rkey, query_sha256=qhash,
                                         support_sha256=rhash, x=f.tolist()), allow_nan=False) + "\n")
    ref.cache_clear()
    return [v[0] for v in images], np.stack(data)


def _panel(path, runs, adapter, ids, files, out):
    """Label-aware replay stage. Never called from predict(), policies() or choose_one()."""
    rows, questions, meta = load_manifest(path, FIELDS, files, shot=1)
    panel = path.stem
    n = SIZES[panel]
    check(files[-1]["sha256"] == LOCK[panel] and len(rows) == meta["groups"] == n
          and meta["role"] == ("train" if panel == "route" else "design")
          and len(questions) == 3*n and [r["view_id"] for r in rows] == ids, "misaligned B3 panel")
    qids = [r["questions"][f]["question_id"] for r in rows for f in FIELDS]
    loss = np.empty((n, 3, 3))
    hits = np.empty_like(loss, dtype=bool)
    base_lengths = {}
    raw, audits = {}, []
    with (out/f"{panel}.curve.jsonl").open("x") as stream:
        for j, (k, run) in enumerate(zip(K, runs, strict=True)):
            pred = run/f"panel-{panel}.jsonl"
            arms = load_predictions([pred], questions, files)
            if (run/"evidence.json").exists():
                evidence = json.loads((run/"evidence.json").read_bytes())
                check(files[-1]["sha256"] == evidence[pred.name]["sha256"], "changed predictions")
            check(list(arms) == [(adapter, "wide")], "unexpected prediction arm")
            arm = raw[k] = arms[adapter, "wide"]
            check(list(arm) == qids, "unexpected question order")
            conflicts = 0
            for i, qid in enumerate(qids):
                row, f, q = questions[qid]
                p = arm[qid]
                check(p["run_id"] == run.name and p["object_id"] == row["object_id"]
                      and p["kq"] == k and p["kr"] == [16] and p["kextra"] == 0
                      and p["option_order"] == list(q["option_ids"].values())
                      and p["length"] > k+16 and p["length"]-k == base_lengths.setdefault(qid, p["length"]-k),
                      f"prediction metadata mismatch {qid}")
                letters = q["letters"]
                v = np.asarray(p["logits"], dtype=np.float64)
                diff = v - v.max()
                ce = float(np.log(np.exp(diff).sum()) - diff[q["target"]])
                if p["pred"] in letters and v[letters.index(p["pred"])] < v.max():
                    conflicts += 1
                loss[i//3, j, i%3] = ce
                hits[i//3, j, i%3] = p["pred"] == q["answer"]
                stream.write(json.dumps(dict(question_id=qid, field=f, kq=k, kr=16, length=p["length"],
                                             pred=p["pred"], ce=ce), allow_nan=False) + "\n")
            audits.append(dict(panel=panel, adapter=adapter, route="wide", kq=k, ordered=True,
                               run_id=run.name, greedy_conflicts=conflicts))
    check(not any(a["greedy_conflicts"] for a in audits), "greedy conflicts in raw predictions")
    return rows, questions, qids, raw, loss, hits, audits


def _take(values, selections):
    idx = np.searchsorted(K, selections)
    check(np.isin(selections, K).all(), "invalid budget")
    return values[np.arange(len(idx))[:, None], idx, np.arange(3)]


def _summary(panel, name, picked, loss, hits):
    counts = Counter(map(int, picked.ravel()))
    ce = _take(loss, picked)
    correct = _take(hits, picked)
    return dict(panel=panel, policy=name, kq_mean=float(picked.mean()), kr=16,
                **{f"requests{k}": counts[k] for k in K},
                ce=float(ce.mean()), first=float(correct.mean()), joint=float(correct.all(1).mean()),
                **{f"ce_{field}": float(ce[:, f].mean()) for f, field in enumerate(FIELDS)},
                **{field: float(correct[:, f].mean()) for f, field in enumerate(FIELDS)})


def _permutations(panel, name, selected, loss, hits, draws=1000):
    """Same image-level histogram, shuffled across groups without consulting their labels."""
    rng = np.random.default_rng(SEED)
    idx = np.searchsorted(K, selected[:, 0])
    perm = np.stack([rng.permutation(idx) for _ in range(draws)])
    i = np.arange(len(idx))
    results = []
    for metric, x in (("ce", loss.mean(2)), ("first", hits.mean(2))):
        value = float(x[i, idx].mean())
        null = x[i, perm].mean(1)
        lo, hi = np.percentile(null, [2.5, 97.5])
        results.append(dict(panel=panel, policy=name, metric=metric, observed=value,
                            shuffled_mean=null.mean(), shuffled_lo=lo, shuffled_hi=hi, draws=draws))
    return results


def _evaluate(panel, batch, adapter, chosen, out):
    rows, questions, qids, raw, loss, hits, audits = batch
    replay = {}
    curves, null = [], []
    target = int(chosen["online"][:, 0].sum())
    online_bounds = {"online_"+k: v for k, v in oracles(loss, hits, target).items()}
    for name, picked in {**chosen, **oracles(loss, hits), **online_bounds}.items():
        replay[adapter, name] = {qid: raw[k][qid] for qid, k in zip(qids, picked.flat, strict=True)}
        curves.append(_summary(panel, name, picked, loss, hits))
        if name in ("offline", "online"):
            null.extend(_permutations(panel, name, picked, loss, hits))
    reports, info = tables(rows, questions, replay, adapter, "fixed64", 2000, SEED)
    for name, records in reports.items():
        if records:
            _csv(out/f"{panel}.{name}.csv", records)
    for arm in info["arms"]:
        audits.append(dict(panel=panel, **arm))
    return curves, null


def run(runs, out):
    from .locks import ROOT
    check(os.environ.get("CUDA_VISIBLE_DEVICES") == "", "CPU-only scorer")
    files = []
    ordered, identity = _inputs(runs, ROOT, files)
    out.mkdir(parents=True, exist_ok=False)
    adapter = identity["adapter"]
    seen = set()
    train = ROOT/"manifests/route.jsonl"
    ids, x = _features(train, files, out)
    batch = _panel(train, ordered, adapter, ids, files, out)
    seen.update(r["group_id"] for r in batch[0])
    loss, hits, audits = batch[-3:]
    model = fit(x, loss, panel="route", manifest_sha256=LOCK["route"])
    _write(out/"model.json", dict(**model, identity=identity))
    # No development candidate outputs, targets or slice labels enter the decision phase.
    frozen = {}
    for panel in ("dev1", "dev2"):
        ids, x = _features(ROOT/"manifests"/f"{panel}.jsonl", files, out)
        gains, chosen = policies(model, x)
        frozen[panel] = ids, chosen
        _write(out/f"{panel}.decisions.json", dict(model_sha256=_sha(out/"model.json"),
               features_sha256=_sha(out/f"{panel}.features.jsonl"), gains=gains.tolist(),
               choices={name: k.tolist() for name, k in chosen.items()}))
    # Only the labels of training items can generate targets for fit().
    curves = [_summary("route", name, k, loss, hits) for name, k in
              {**{f"fixed{k}": np.full((len(loss), 3), k) for k in K}, **oracles(loss, hits)}.items()]
    null = []
    for panel, (ids, chosen) in frozen.items():
        batch = _panel(ROOT/"manifests"/f"{panel}.jsonl", ordered, adapter, ids, files, out)
        seen.update(r["group_id"] for r in batch[0])
        c, p = _evaluate(panel, batch, adapter, chosen, out)
        curves.extend(c)
        null.extend(p)
        audits.extend(batch[-1])
    check(len(seen) == sum(SIZES.values()), "cross-panel group overlap")
    _csv(out/"policy.csv", curves)
    _csv(out/"permutations.csv", null)
    outputs = {p.name: _sha(p) for p in sorted(out.iterdir())}
    meta = dict(panel=dict(groups=len(seen), train=SIZES["route"], design=len(seen)-SIZES["route"]), arms=audits,
                outputs=outputs, files=files, identity=identity, seed=SEED, bootstrap=2000,
                command=[sys.executable, "-m", "lt.budget_curve", "--runs", *map(str, ordered),
                         "--out", str(out)])
    _write(out/"summary.json", meta)
    print(json.dumps(dict(adapter=adapter, groups=len(seen), eta=model["eta"],
                          train_online_mean=model["train_online_mean"], out=str(out))), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--runs", type=Path, nargs=3, required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    run(args.runs, args.out)
