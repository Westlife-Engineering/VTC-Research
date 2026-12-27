"""G06 two-action gates. One decision rule for verified CPU replay and online selection."""
from collections import defaultdict
from functools import cache
from weakref import WeakKeyDictionary
import hashlib
from itertools import groupby
import json
import os
from pathlib import Path
import sys

import numpy as np

import gate_replay as g
from gate_replay import old
import paired
from paired import check


PARENTS = {**g.PARENTS, "h": "r_no24", "s": "r_16"}
KEY = {"p": "all", "m": "m", "h": "no24", "s": "16"}
KEEP = {a: (0, 1, 2, 3) if a == "p" else g.LAYERS[k] for a, k in KEY.items()}
SPECS = {f"b6_{bg}_{mode}": (bg, mode) for bg in PARENTS
         for mode in ("orig", "l", "u", "bin")}
SPECS["b6_p_swap"] = ("p", "swap")
ONLINE_ARMS = tuple(SPECS)
ALIASES = {f"b6_{b}_orig": parent for b, parent in PARENTS.items()}
ALIASES.update(b6_p_l="p_lf", b6_m_l="m_lf")
ARMS = tuple(a for a in SPECS if a not in ALIASES)
USE_MS = ("orig", "u")
USE_CP = ("orig", "l")


def needs(arm):
    bg, mode = SPECS[arm]
    taps = tuple(8 * j for j in KEEP[bg][1:])
    keys = ("merger", *(f"layer{n}" for n in taps))
    return taps, keys + (("window3",) if mode in USE_CP else ())


def _risk(field):
    # Exact operand order of the pinned pooled_risk. Defer MS until actually requested.
    ordered = np.sort(field, axis=1)
    two = ordered[:, -2:].mean(1)
    one = ordered[:, -1:].mean(1)
    mean = field.mean(1)
    return 1.375 * two + (-0.375) * one - (-0.0625) * mean, two, mean


def classify(arm, maps, fit, k=192):
    """Maps contain only the requested layers in merger-first order."""
    bg, mode = SPECS[arm]
    check(k in (72, 192) and maps.shape == (len(KEEP[bg]), 576)
          and fit["layers"][0].shape == (1, len(maps), 1), "gate input mismatch")
    z = old.standardize(np.asarray(maps, float)[None], fit["layers"])
    raw, top, mean = _risk(z.mean(1))
    risk = float((old.standardize(raw, fit["PKB0131"]) / old.MAD_TO_SD)[0])
    signals = dict(PKB0131=risk)
    if risk < old.RISK_THRESHOLD:
        if mode not in USE_MS:
            return "L", old.UP_BASE if mode == "swap" else old.LOW_FIXED, signals
        low = float((old.standardize(top - (-0.5) * mean, fit["MS0297"]) / old.MAD_TO_SD)[0])
        signals["MS0297"] = low
        return "L", old.LOW_FIXED if low >= old.LOW_SWITCH else old.LOW_LINEAR, signals
    if mode not in USE_CP:
        return "H", old.LOW_FIXED if mode == "swap" else old.UP_BASE, signals
    focus = z[:, 1:].mean(1) if len(maps) > 1 else z[:, 0]
    mass = np.cumsum(np.sort(np.maximum(focus, 0), axis=1)[:, ::-1], axis=1, dtype=float)[0]
    cp = float(mass[old.carried(48, k) - 1] / mass[k - 1]) if mass[k - 1] > 0 else 0.0
    signals["CP31"] = cp
    return ("U", None, signals) if cp >= old.CONCENTRATION_THRESHOLD else ("B", old.SIDE, signals)


def _annotate(info, arm, gate, maps, inspect):
    bg, mode = SPECS[arm]
    branch, action, signals = gate
    dual = action is None
    check(dual == (info["x"] is not None) == (len(info["tracks"]) == 2), "track mismatch")
    check(info["steps"] == sum(info["tracks"].values()), "step mismatch")
    info.update(base=PARENTS[bg], mode=mode, branch=branch, signals=signals, dual=dual,
                local_used=action == old.SIDE, residual_used=action not in (old.SIDE, old.UP_BASE))
    if inspect:
        info["maps_sha"] = g.sha_array(maps)
    return info


def replay(record, rows, cached, fitted, arms, out, groups):
    maps, pos, qpos, signature = cached
    g.verify_image(record, rows, pos, qpos, signature)
    parents, x = g.verify_parents(rows, maps, fitted)
    inputs, references = {}, {}
    for bg, key in KEY.items():
        data = np.take(maps, KEEP[bg], axis=0)
        fit = fitted[key]
        inputs[bg] = data, fit
        original = classify(f"b6_{bg}_orig", data, fit)
        expected = parents[bg] if bg in parents else g.classify(maps, fit, KEEP[bg], False)
        check(original == expected, f"original gate drift {bg}")
        references[bg] = g.resolve(original, x)
        if bg in parents:
            low = classify(f"b6_{bg}_l", data, fit)
            check(g.resolve(low, x) == g.resolve(expected, x, "lf"), "G02 alias mismatch")
    group = (record["dataset"], record["role"], record["product"], record["group_id"])
    for arm in arms:
        bg, mode = SPECS[arm]
        data, fit = inputs[bg]
        gate = classify(arm, data, fit)
        branch, action, value = g.resolve(gate, x)
        previous, before, _ = references[bg]
        expected_branch = "H" if previous in ("U", "B") and mode not in USE_CP else previous
        check(branch == expected_branch, "PKB gate drift")
        if mode in ("bin", "swap"):
            fixed = (previous == "L") != (mode == "swap")
            check(action == (old.LOW_FIXED if fixed else old.UP_BASE), "wrong action direction")
        truth, source = rows[before], rows[action]
        tracks = {action: 192}
        if value is not None:
            tracks[old.UP_BASE if action == old.UP_RANK else old.UP_RANK] = 178
        info = _annotate(dict(action=action, x=value, steps=sum(tracks.values()), tracks=tracks),
                         arm, gate, data, True)
        if value is not None:
            info.update(prefix=178, disagreement_cutoff=4)
        result = dict(id=record["id"], role=record["role"], sha256=record["sha256"], arm=arm,
                      k=192, readout_arm=source["readout_arm"], **info, **signature,
                      **{key: source[key] for key in (*g.READOUT, "order")})
        out.write(json.dumps(result, ensure_ascii=False, allow_nan=False, separators=(",", ":"))+"\n")
        groups[group][arm, PARENTS[bg]].append((
            record["id"], paired.label(record), previous, before, branch, action,
            truth["selected"] != source["selected"], truth["score"] != source["score"]))


def main(file, api=None):
    """Study entry. Injection of the registry interface allows isolated synthetic tests."""
    check(os.environ.get("CUDA_VISIBLE_DEVICES") == "", "CPU-only entry")
    if api is None:
        import study as api
    get, sha, R = api.get, api.sha, api.R
    state = get(file)
    cfg = state["config"]
    check(cfg["kind"] == "replay" and cfg["pred"] == cfg["parents"] == ["R01"]
          and sorted(cfg["samples"]) == ["A", "calibration"], "wrong sources")
    arms = cfg.get("arms", ARMS)
    check(len(arms) == len(ARMS) and set(arms) == set(ARMS), "wrong G06 arms")
    root, frozen, status, paths = api.info("R01")
    source = frozen["config"]
    check(state["parents"] == [root.name] and state["receipts"] == {"R01": status["receipt"]}
          and source["model"] == g.MODEL and source["k"] == 192 and source["write_cache"]
          and source["size"] == 672 and not source["cache_run"] and source["backend"] == "sdpa"
          and source["dtype"] == "BF16" and not source["tf32"]
          and source["readout"] == "all; FP32 log_softmax Yes 9454 - No 2753"
          and len(source["arms"]) == len(set(source["arms"]))
          and set((*g.PARENTS.values(), *g.ACTIONS)) <= set(source["arms"])
          and frozen["samples"] == state["samples"] == {k: sha(api.manifest(k)) for k in cfg["samples"]},
          "wrong R01 protocol")
    ids = paired.manifests(api.manifest("A"), api.manifest("calibration"))
    index_file = root/"cache_index.json"
    check(sha(index_file) == get(root/"review.json")["details"]["cache_index"], "cache index drift")
    index = get(index_file)
    check(set(index) == set(ids), "cache ID drift")
    cert = R/"bank/certified.json"
    check(sha(cert) == frozen["assets"][str(cert)], "LOO receipt drift")
    expected = get(cert)["products"]
    fitted, banks = {}, {}
    for key in sorted({"/".join(paired.product(r)) for r in ids.values()}):
        directory = R/"bank"/key
        check(sha(directory/"normal.npy") == expected[key], f"support drift {key}")
        fitted[key] = g.prepare(np.load(directory/"normal.npy", allow_pickle=False))
        bank = get(directory/"verified.json")
        check(bank["product"] == key and bank["revision"] == g.MODEL, f"bank identity {key}")
        banks[key] = bank["files"]["bank.safetensors"]["sha"]
    out = Path(file).parent/"out"
    out.mkdir(exist_ok=False)
    seen, groups = set(), defaultdict(lambda: defaultdict(list))
    with (out/"predictions.jsonl").open("x") as f:
        for path in paths:
            check(Path(path).name == "predictions.jsonl", "unexpected R01 file")
            for sid, block in groupby(paired.records([path]), key=lambda r: r["id"]):
                check(sid in ids and sid not in seen, f"duplicate or unknown {sid}")
                seen.add(sid)
                items = list(block)
                check([r["arm"] for r in items] == source["arms"], f"missing R01 arms {sid}")
                record = ids[sid]
                name = "/".join(paired.product(record))
                key = hashlib.sha256(sid.encode()).hexdigest()
                cache = R/"cache/prompts"/key[:2]/(key+".safetensors")
                cached = g.read_cache(cache, record, index[sid], banks[name])
                replay(record, {r["arm"]: r for r in items}, cached, fitted[name], arms, f, groups)
                if len(seen) % 500 == 0:
                    print("checked", len(seen), "of", len(ids), flush=True)
    check(set(ids) == seen, "missing R01 predictions")
    with (out/"groups.jsonl").open("x") as gf, (out/"actions.jsonl").open("x") as af:
        changes = g.summarize(groups, gf, af)
    check(sum(r["groups"] for r in changes) == len(groups)*len(arms)
          and sum(r["images"] for r in changes) == len(ids)*len(arms), "incomplete replay")
    paired.write(out/"summary.json", dict(images=len(ids), arms=arms, changes=changes,
                 parent_matches={a: len(ids) for a in g.PARENTS.values()},
                 recovered_gates={a: len(ids) for a in PARENTS.values()}, aliases=ALIASES))
    paired.write(out/"audit.json", dict(parent=root.name, receipt=status["receipt"],
        cache_index=paired.digest(index_file), support=paired.digest(cert), banks=banks, expected=expected,
        policy=paired.digest(g.POLICY), numpy=np.__version__, python=sys.version,
        predictions=[paired.digest(p) for p in paths],
        outputs=[paired.digest(out/p) for p in ("predictions.jsonl", "summary.json", "groups.jsonl", "actions.jsonl")]))
    print("verified", len(ids), "images, four gates and", len(arms), "replayed arms")


def _fit(product, bg, use_ms):
    if bg in g.PARENTS:
        fit = product.stats[PARENTS[bg]]
        return {name: values for name, values in fit.items() if use_ms or name != "MS0297"}
    if use_ms:
        return g.stats(product.normal, KEEP[bg])
    # Normal LOO calibration for PKB only. Never retain a view of the full maps.
    x = np.asarray(np.take(product.normal, KEEP[bg], axis=1), float)
    layers = old.location_scale(x, (0, 2))
    risk, _, _ = _risk(old.standardize(x, layers).mean(1))
    return dict(layers=layers, PKB0131=old.location_scale(risk))


@cache
def _online_fields():
    """Keep the standalone CPU replay independent of the model and native selector."""
    import torch
    from bank.router import MERGER_BLOCK
    from frontend import Fields

    class Deferred(Fields):
        # Every route needs the maximum merger similarity. Keep its raw blocks until
        # the gate decides whether distances and ten-neighbor sorting are needed.
        @property
        def a(self):
            if "a" not in self.saved:
                query = self.query
                best = query.new_full((len(query),), -torch.inf)
                self._sim_parts = []
                for ref in self.normal.split(MERGER_BLOCK):
                    part = query @ ref.T
                    best = torch.maximum(best, part.amax(1))
                    self._sim_parts.append(part)
                self.saved["a"] = 1.0 - best.clamp(-1, 1)
            return self.saved["a"]

        @property
        def indices(self):
            if "nn" not in self.saved:
                _ = self.a
                assert self._sim_parts
                for i, part in enumerate(self._sim_parts):
                    self._sim_parts[i] = 1.0 - part.clamp_(-1, 1)
            return super().indices

    return Deferred


def _pick(f, arm, fit, k, *, inspect):
    import torch
    from frontend import FULL_GRID, native

    check(f.p.shape == FULL_GRID and k in (72, 192), "bad gate grid or budget")
    taps = needs(arm)[0]
    maps = (torch.stack([f.a] + [f.layer(n) for n in taps]).cpu().numpy() if taps
            else f.a.cpu().numpy()[None, :])
    gate = classify(arm, maps, fit, k)
    action = gate[1]
    if action in (old.UP_BASE, old.SIDE):
        if not inspect:
            f._sim_parts = None
        residual = None
    else:
        residual = f.residual
    order, info = native.select(action, FULL_GRID, k, f.gram,
                                f.local if action == old.SIDE else maps[0], residual, trace=False)
    return order, _annotate(info, arm, gate, maps, inspect)


# A quality worker holds a single current product. Cache only fits, never keep a
# discarded product (and its large pinned tensors) alive or share query outputs here.
_QUALITY_STATS = WeakKeyDictionary()


def pick(f, arm, k=192):
    """Quality extension. Reuse only the worker's per-image Fields and support fits."""
    bg, mode = SPECS[arm]
    key = bg, mode in USE_MS
    fits = _QUALITY_STATS.setdefault(f.bank, {})
    if key not in fits:
        fits[key] = _fit(f.bank, *key)
    return _pick(f, arm, fits[key], k, inspect=True)


class _Host:
    def __init__(self, product, arm):
        bg, mode = SPECS[arm]
        self.arm = arm
        self.raw = {key: product.raw[key] for key in needs(arm)[1]}
        self.fit = _fit(product, bg, mode in USE_MS)
        self.fields = _online_fields()
        tensors = {key: t.nbytes for key, t in self.raw.items()}
        auxiliary = sum(x.nbytes for pair in self.fit.values() for x in pair)
        self.new_statistic_bytes = 0 if bg in g.PARENTS else auxiliary
        self.resident_bytes = sum(tensors.values()) + auxiliary
        self.metadata = dict(base=PARENTS[bg], mode=mode, tensors=tensors,
                             tensor_bytes=sum(tensors.values()), statistic_bytes=auxiliary,
                             resident_bytes=self.resident_bytes, source=product.source_sha,
                             normal=product.normal_sha, references=product.n,
                             pinned=all(t.is_pinned() for t in self.raw.values()))

    def pick(self, p, k=192):
        f = self.fields(p, self)
        order, info = _pick(f, self.arm, self.fit, k, inspect=False)
        required = set(self.raw)
        if not info["local_used"]:
            required.discard("window3")
        assert f.loaded == required and f.transferred == sum(self.raw[key].nbytes for key in required)
        assert info["residual_used"] == ("nn" in f.saved) == (f._residual is not None)
        assert info["local_used"] == (f._local is not None) and f._sim_parts is None
        info["bank_bytes"] = f.transferred
        return order, info


def bind(shared, arm):
    host = _Host(shared, arm)
    assert host.metadata["pinned"]
    return host


def preload(name, arm, *, pin=True):
    from frontend import Product
    host = _Host(Product(name, needs(arm)[1], pin=pin), arm)
    assert not pin or host.metadata["pinned"]
    return host


if __name__ == "__main__":
    main(sys.argv[1])
