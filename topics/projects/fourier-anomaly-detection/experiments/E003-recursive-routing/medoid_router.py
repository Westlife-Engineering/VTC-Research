"""R39. D22 typical reference rows in host memory, with G22 support-only fits."""

from __future__ import annotations

import numpy as np
import torch
from safetensors import safe_open

from frontend import DIM, FULL_GRID, TAP, Product, _patches, native, patch_scores
import binary_gate as bg
from control import digest, get, sha
import joint
import live_cuts as lc
from route_arms import row_signature
import row_memory as mem
from runio import sha_tensor
from study import path_for

ARMS = ["r39_typical_pkb", "r39_typical_no_mean", "r39_typical_j"]
GATES = ["r22_typical_pkb", "r22_typical_no_mean", "r22_typical_no_mean"]
RULE = dict(zip(ARMS, ("pkb", "no_mean", "no_mean"), strict=True))
WIDTH = mem.WIDTH


def needs(arm):
    if arm not in RULE:
        raise KeyError(arm)
    # Product should not allocate a full middle bank for any R39 variant.
    return TAP, ("merger",)


def bank_signature(desc):
    return digest(dict(source=desc["bank"], normal=desc["normal"], ids=desc["ids"],
                       local=desc["local_sha"],
                       typical=[desc["fields"][f]["methods"]["typical"] for f in mem.FIELDS]))


def fit_signature(report, arm):
    fit = report["fits"][RULE[arm]]
    return digest(dict(normal=report["normal_sha"], layers=report["layers"],
                       gate=GATES[ARMS.index(arm)], mad=[fit["location"], fit["spread"]]))


def _description(product):
    book = get(path_for("D22", "out/summary.json"))
    assert book["fields"] == list(mem.FIELDS) and book["methods"] == list(mem.POLICIES)
    assert book["bf16"] is True
    desc = book["products"][product.name]
    assert product.n in (12, 32) and desc["n"] == product.n == len(set(product.ids))
    assert desc["ids"] == digest(product.ids)
    assert desc["bank"] == product.source_sha and desc["normal"] == product.normal_sha
    assert product.receipt["product"] == product.name
    return desc


def _compact(product, desc):
    n = product.n
    path = path_for("D22", f"out/{product.name}.npy")
    assert sha(path) == desc["sha256"]
    local = torch.from_numpy(np.load(path, allow_pickle=False))
    assert local.dtype == torch.uint8 and local.shape == (len(TAP), len(mem.METHODS), n, mem.CELLS)
    assert local.nbytes == desc["storage"] and sha_tensor(local) == desc["local_sha"]
    merged = product.raw["merger"]
    assert merged.shape == (n * mem.CELLS, DIM) and merged.dtype == torch.bfloat16
    assert merged.is_contiguous() and merged.device.type == "cpu"
    raw = {"merger": merged}
    # Use a CPU mapping only while gathering. No view of that mapping survives startup.
    with safe_open(product.folder / "bank.safetensors", framework="pt", device="cpu") as source:
        for field, layers in zip(mem.FIELDS, local, strict=True):
            index = mem.indices(n, desc["whole"], "typical", layers[mem.METHODS.index("typical")])
            entry = desc["fields"][field]
            selected = entry["methods"]["typical"]
            assert sha_tensor(index) == selected["positions"] and len(index) == selected["count"]
            assert torch.bincount(index % 4, minlength=4).tolist() == selected["quadrants"]
            mapped = source.get_tensor(field)
            assert mapped.shape == (n * mem.LENGTH, WIDTH) and mapped.dtype == torch.bfloat16
            assert product.receipt["fields"][field] == dict(
                sha=entry["source"], shape=list(mapped.shape), bytes=mapped.nbytes, dtype=str(mapped.dtype))
            short = torch.empty((len(index), WIDTH), dtype=mapped.dtype, device="cpu",
                                pin_memory=product.pinned)
            torch.index_select(mapped, 0, index, out=short)
            assert short.nbytes == short.untyped_storage().nbytes() == selected["bytes"]
            assert short.nbytes * 4 == mapped.nbytes and sha_tensor(short) == selected["raw"]
            raw[field] = short
            del mapped
    return raw


def _report(product, whole):
    entry = get(path_for("G22", "out/fits.json"))[product.name]
    assert entry["n"] == product.n and entry["ids"] == digest(product.ids) and entry["whole"] == whole
    report = entry["models"]["typical"]
    assert report["examples"] == product.n and len(bytes.fromhex(report["normal_sha"])) == 32
    return report


def _pair(values, shape):
    loc, scale = (np.asarray(x, dtype=np.float64) for x in values)
    assert loc.shape == scale.shape == shape and np.isfinite(loc).all()
    assert np.isfinite(scale).all() and (scale > 0).all()
    loc.flags.writeable = scale.flags.writeable = False
    return loc, scale


def _support(product, arm):
    """Bind once per product and gate. Keep only the fitted constants needed by requested arms."""
    rule = RULE[arm]
    added = 0
    if not hasattr(product, "_r39_support"):
        desc = _description(product)
        raw = _compact(product, desc)
        product._r39_support = dict(raw=raw, signature=bank_signature(desc),
                                    whole=desc["whole"], fits={})
        added = sum(raw[f].nbytes for f in mem.FIELDS)
    state = product._r39_support
    if rule not in state["fits"]:
        report = _report(product, state["whole"])
        layers = _pair(report["layers"], (1, 4, 1))
        if "layers" not in state:
            state.update(layers=layers, normal=report["normal_sha"])
            added += sum(x.nbytes for x in layers)
        else:
            assert report["normal_sha"] == state["normal"]
            assert all(np.array_equal(x, y) for x, y in zip(layers, state["layers"], strict=True))
        info = report["fits"][rule]
        assert info["n"] == product.n and info["rule"] == "mad" and 0 <= info["high"] <= product.n
        stats = _pair(([info["location"]], [info["spread"]]), (1,))
        added += sum(x.nbytes for x in stats)
        key = "PKB0131" if rule == "pkb" else "mad"
        state["fits"][rule] = ({"layers": state["layers"], key: stats}, fit_signature(report, arm))
    return state, added


def _classify(arm, maps, fit, k):
    if RULE[arm] == "pkb":
        return bg.classify(lc.ORIGINAL, maps, fit, k)
    return lc.classify("c18_p_j" if arm == ARMS[2] else lc.NO_MEAN, maps, fit, k)


def _maps(f):
    maps = [f.a]
    for t, key in zip(TAP, mem.FIELDS, strict=True):
        query = _patches(f.p.blocks[t], mem.CELLS, f.device, f.p.inverse)
        # Match row_probe.measure: pass raw compact BF16 rows, normalise inside each chunk.
        maps.append(patch_scores(query, f.upload(key), mem.CELLS)[0])
    return torch.stack(maps).cpu().numpy()


class _Host:
    def __init__(self, product, arm):
        self.arm = arm
        state, self.new_statistic_bytes = _support(product, arm)
        self.raw = state["raw"]
        self.fit, fit_sha = state["fits"][RULE[arm]]
        self.fields = bg._online_fields()
        high = lc.JOINT if arm == ARMS[2] else bg.old.UP_BASE
        if high == lc.JOINT:
            joint.native()
        sizes = {key: t.nbytes for key, t in self.raw.items()}
        auxiliary = sum(x.nbytes for pair in self.fit.values() for x in pair)
        assert auxiliary == 80
        rows = product.n * mem.CELLS
        self.resident_bytes = sum(sizes.values()) + auxiliary
        self.metadata = dict(gate_arm=GATES[ARMS.index(arm)], high_action=high, references=product.n,
                             tensors=sizes, tensor_bytes=sum(sizes.values()), statistic_bytes=auxiliary,
                             resident_bytes=self.resident_bytes, source=product.source_sha,
                             normal=state["normal"], bank_signature=state["signature"], fit_sha=fit_sha,
                             middle_rows=rows, pair_count=len(TAP) * mem.LENGTH * rows,
                             merger_bytes=sizes["merger"], middle_bytes=sum(sizes[f] for f in mem.FIELDS),
                             pinned=all(t.is_pinned() for t in self.raw.values()))

    def pick(self, p, k=192, *, inspect=False):
        if p.shape != FULL_GRID or k not in (72, 192):
            raise ValueError("bad R39 grid or budget")
        f = self.fields(p, self)
        maps = _maps(f)
        branch, action, signals = _classify(self.arm, maps, self.fit, k)
        assert all(np.isfinite(v) for v in signals.values())
        if branch == "L":
            residual = f.residual
        else:
            f._sim_parts = None
            residual = None
        gram = f.gram
        if action == lc.JOINT:
            order, _ = joint.select(maps[0], gram, k, "joint")
            info = dict(action=action, x=None, steps=k, tracks={action: k})
        else:
            order, info = native.select(action, FULL_GRID, k, gram, maps[0], residual, trace=False)
        assert f.loaded == set(self.raw) and f.transferred == self.metadata["tensor_bytes"]
        assert (branch == "L") == ("nn" in f.saved) == (f._residual is not None)
        assert f._sim_parts is None and f._local is None
        info.update(branch=branch, signals=signals, dual=False, residual_used=branch == "L",
                    local_used=False, bank_bytes=f.transferred)
        for key in ("gate_arm", "bank_signature", "fit_sha", "references", "middle_rows",
                    "pair_count", "merger_bytes", "middle_bytes", "resident_bytes", "statistic_bytes"):
            info[key] = self.metadata[key]
        if inspect:
            info.update(maps_sha=row_signature(maps), merger_sha=row_signature(maps[0]),
                        gram_sha=row_signature(gram))
        return order, info


def bind(shared, arm):
    host = _Host(shared, arm)
    assert host.metadata["pinned"]
    return host


def preload(name, arm, *, pin=True):
    host = _Host(Product(name, needs(arm)[1], pin=pin), arm)
    assert not pin or host.metadata["pinned"]
    return host


def pick(f, arm, k=192):
    needs(arm)
    if not hasattr(f.bank, "_r39_hosts"):
        f.bank._r39_hosts = {}
    hosts = f.bank._r39_hosts
    if arm not in hosts:
        hosts[arm] = _Host(f.bank, arm)
    return hosts[arm].pick(f.p, k, inspect=True)


def audit(root, frozen):
    from medoid_verify import audit as check
    return check(root, frozen)
