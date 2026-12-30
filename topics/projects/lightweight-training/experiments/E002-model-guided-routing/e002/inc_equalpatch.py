"""M3. Matched rotations and linear displacements of M2 merger rows.

The recipient, reference, physical cells, all positions and AD comparison
rows (N) stay fixed. This uses the opposite query and a mask. No accuracy
label is assigned to a hybrid input. Each diagnostic is within one model.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from .config import digest, hkey, run_dir
from .images import load
from .inc_graft import transplant
from .inc_subcell import CMP, RAW, OTHER, SubInputs
from .main_table import answer_record, grid
from .records import Store
from .runlog import Ledger, stage, tensor_digest
from .scoring import binary_reading

REAL = ("base", "target", "sibling")
ANGLE = ("angle_target", "angle_sibling", "angle_random")
LINEAR = ("linear_target", "linear_sibling")
ARMS = (*REAL, *ANGLE, *LINEAR)
WIDTH = 3584
# The two accepted mech07 audits bind their raw input files and the P manifest.
M2 = {
    "ad": ("ad7066915358cd6b34ca00a7035595c8c85d07cfb734fa76eb3d22b2ab719df4",
           "34a46d989a65207beb036a71c80330eb6244732371a1b2a7acf100ce3c368b1e"),
    "qwen": ("834807b8198a0941a3d7b7e814c4ad38219a83e1c0b724267d6ae1d58adbfdb0",
             "0af98f946d39cbd22d43a035c736c76f53f53f2cc960677e64a5dbfd14b9a75f"),
}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def arms(info):
    return ARMS if info["cells"] else ("base",)


def endpoint_path(folder, pid, side):
    return folder / "answers" / "endpoints" / f"{pid}-{side}.bf16"


def norm(x):
    return torch.linalg.vector_norm(x, dim=-1, keepdim=True)


def unit(x):
    length = norm(x)
    return x / torch.where(length > 0, length, 1.)


def design(endpoints, pid, side, cells):
    """Return FP64 designs on CPU. A missing direction jointly suppresses that rotation.

    Endpoints are stacked (base, target, sibling) over eligible cells only.
    A normalized Gaussian projected onto the tangent plane gives one random
    direction per recipient and cell, independent of ordering and sharding.
    """
    require(endpoints.ndim == 3 and endpoints.shape[:2] == (3, len(cells)) and cells
            and cells == sorted(set(cells)) and side in OTHER and endpoints.device.type == "cpu"
            and endpoints.dtype == torch.bfloat16 and torch.isfinite(endpoints).all(), "bad M2 endpoints")
    x, t, s = endpoints.double()
    u = unit(x)
    noise = []
    for cell in cells:
        seed = int.from_bytes(hkey(42, "M3/random", [pid, side, str(cell)])[:8], "big")
        noise.append(torch.randn(x.shape[1], generator=torch.Generator().manual_seed(seed), dtype=x.dtype))
    y = unit(torch.stack([t, s, torch.stack(noise)]))
    dot = (y * u).sum(-1, keepdim=True)
    tangents = y - dot * u
    # Reproject to avoid radial leakage when the angle is very small.
    tangents -= (tangents * u).sum(-1, keepdim=True) * u
    sine = norm(tangents)
    valid = (norm(x) > 0) & (sine > 1e-10).all(0)
    theta = torch.atan2(sine[:2], dot[:2]).amin(0)
    theta = torch.where(valid, theta, 0.)
    rotated = x * theta.cos() + norm(x) * theta.sin() * unit(tangents)
    rotated = torch.where(valid, rotated, x)
    change = torch.stack([t, s]) - x
    length = norm(change)
    dose = length.amin(0)
    linear = torch.where(length == dose, torch.stack([t, s]), x + dose * unit(change))
    linear = torch.where(dose > 0, linear, x)
    return dict(zip(ANGLE, rotated)) | dict(zip(LINEAR, linear)), theta.flatten(), dose.flatten()


def rounded(x, ideal):
    """Keep the exact base bytes where an intended edit rounds to a no-op."""
    result = ideal.to(torch.bfloat16)
    require(torch.isfinite(result).all(), "nonfinite BF16 edit")
    return torch.where((x == result).all(-1, keepdim=True), x, result)


def read_m2(ctx, folder):
    """Require identical physical plans in both hosts, checked against pinned M2 shards."""
    requested = {p["pair_id"] for p in ctx.pairs}
    records, plans, fingerprints = {}, {}, {}
    for model, sha in M2.items():
        summary, table = [folder / f"subcell-{model}{suffix}.json" for suffix in ("", "-pairs")]
        require((digest(summary), digest(table)) == sha, "M2 audit fingerprint")
        audit, pairs = json.loads(summary.read_bytes()), json.loads(table.read_bytes())
        require(audit["source"] == ctx.provenance and audit["model"] == model
                and audit["pairs"] == len(pairs) == 180, "wrong M2 parent")
        fingerprints[model] = dict(summary=sha[0], pairs=sha[1])
        index = {p["pair_id"]: p for p in pairs}
        require(len(index) == 180 and requested <= index.keys(), "unregistered pair")
        if model == ctx.model:
            ctx.m2_pairs = index
        seen = set()
        for file, expected in audit["files"].items():
            require(digest(file) == expected, "M2 shard changed")
            with Path(file).open() as stream:
                for line in stream:
                    row = json.loads(line)
                    name, host, pid, side, arm = k = tuple(row["key"])
                    require(k not in seen and host == model and name == "subcell" and row["status"] == "passed"
                            and row["provenance"] == ctx.provenance, "unexpected M2 row")
                    seen.add(k)
                    if pid not in requested or arm not in REAL:
                        continue
                    info = row["pair_info"]
                    require(plans.setdefault(pid, info) == info, "M2 physical cells disagree")
                    require(row["margin"] == index[pid]["margins"][side][arm]
                            and binary_reading(row["answer"], "first-token") == index[pid]["first"][side][arm],
                            "M2 score/answer mismatch")
                    if model == ctx.model:
                        records[pid, side, arm] = row
        require(len(seen) == audit["rows"] == 1936
                and all(("subcell", model, p, s, a) in seen for p in requested for s in OTHER
                        for a in arms(plans[p]) if a in REAL), "missing M2 rows")
    ctx.provenance = dict(ctx.provenance, m2=str(folder), audits=fingerprints,
                          equalpatch=digest(__file__), seed=42)
    ctx.old, ctx.plans = records, plans


@torch.no_grad()
def recover(ctx, pair, host, info, pixels, ledger):
    """Replay the two real H32 exchanges with the exact M2 raster/window permutation."""
    ref_px, thw = load(ctx.sample.support_image(info["R1"]), host.device)
    if ctx.model == "ad":
        src = {s: host.pair(ref_px, px.to(host.device), taps=(32,)) for s, px in pixels.items()}
        refs = {s: torch.cat((v["ref"]["z"], v["cmp_ref"])) for s, v in src.items()}
        require(torch.equal(refs["N"], refs["V"]), "reference depends on donor")
        ref, cmp = refs["N"], src["N"]["cmp_qry"]
        feats = {s: v["qry"] for s, v in src.items()}
        ledger.add(vision_passes=4, comparison_encodes=2, comparison_aggregates=2)
    else:
        ref = host.features(ref_px, thw, taps=())["z"]
        cmp = ref[:0]
        feats = {s: host.features(px.to(host.device), thw, taps=(32,)) for s, px in pixels.items()}
        ledger.add(vision_passes=3)
    h = {s: f["h32"].flatten(0, 1) for s, f in feats.items()}
    z = {s: f["z"] for s, f in feats.items()}
    order = torch.argsort(host.inverse)
    real = {}
    for side, other in OTHER.items():
        for a in REAL if info["cells"] else ("base",):
            old = ctx.old[pair["pair_id"], side, a]["selection"]
            indices = info["plans"][a]
            mixed, moved = transplant(h[side], h[other], indices)
            ordered = mixed.reshape(RAW, 4, -1)[order].flatten(0, 1)
            if ctx.model == "ad":
                if a == "base":
                    require(torch.equal(ordered, src[side]["qry"]["pre"]), "AD subpatch order")
                ordered = torch.cat((src[side]["ref"]["pre"], ordered))
            output = host.vi.merger(ordered)
            ledger.add(merger_replays=1)
            if ctx.model == "ad":
                require(torch.equal(output[:RAW][host.inverse], ref[:RAW]), "AD reference changed")
            raw = output[-RAW:][host.inverse]
            changed = (raw != z[side]).any(-1).nonzero().flatten().tolist()
            require(old["indices"] == indices and moved == old["changed_subpatch"]
                    and changed == old["changed"] and set(changed) <= {i // 4 for i in indices}
                    and tensor_digest(raw) == old["raw_sha"]
                    and (a != "base" or torch.equal(raw, z[side])), "M2 exchange did not replay")
            real[side, a] = raw
    hashes = dict(ref=tensor_digest(ref), cmp=tensor_digest(cmp),
                  z={s: tensor_digest(v) for s, v in z.items()}, h={s: tensor_digest(v) for s, v in h.items()})
    return ref, cmp, real, hashes


def save_endpoints(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists():
        tmp = path.with_suffix(".part")
        tmp.write_bytes(data.contiguous().view(torch.uint8).numpy().tobytes())
        tmp.replace(path)
    sha = tensor_digest(data)
    require(digest(path) == sha, "endpoint archive changed")
    return sha


def copy_record(row):
    omit = {"key", "status", "reused_from", "pair_info"}
    return {k: v for k, v in row.items() if k not in omit} | dict(reused_from=row["key"], seconds=0.)


@torch.no_grad()
def run_pair(ctx, pair, host, store, previous, ledger, witness):
    pid = pair["pair_id"]
    qs, info, pixels = ctx.prepare(pair)
    require(ctx.plans[pid] == info, "M2 pixels/selection changed")
    cells = info["cells"]
    ref, cmp, real, hashes = recover(ctx, pair, host, info, pixels, ledger)
    body, lm = qs["N"]["body"], host.lm
    n = RAW + (CMP if ctx.model == "ad" else 0)
    ids = lm.ids_for(lm.template(body), [n, n])
    pos = lm.positions(ids, grid(host.device))
    hashes.update(ids=tensor_digest(ids), pos=tensor_digest(pos))
    for side in OTHER:
        base = real[side, "base"]
        archive = None
        if cells:
            data = torch.stack([real[side, a][cells] for a in REAL]).cpu()
            archive = save_endpoints(endpoint_path(ledger.run, pid, side), data)
            ideal, _, _ = design(data, pid, side, cells)
        reused = {}
        for a in arms(info):
            key = ("equalpatch", ctx.model, pid, side, a)
            old = ctx.old[pid, side, a if a in REAL else "base"]
            require(hashes == old["selection"]["hashes"], "M2 input drift")
            if a in REAL:
                raw = real[side, a]
            else:
                raw = base.clone()
                raw[cells] = rounded(data[0], ideal[a]).to(host.device)
            changed = (raw != base).any(-1).nonzero().flatten().tolist()
            query = torch.cat((raw, cmp))
            pack = lm.assemble(ids, pos, [ref, query], prompt=body)
            require(len(ref) == len(query) == n and set(changed) <= set(cells)
                    and torch.equal(pack.embeds[0, pack.ref_rows], ref)
                    and torch.equal(pack.embeds[0, pack.query_rows], query)
                    and torch.equal(pack.pos, pos.to(host.device)), "leaked edit or template")
            sig = tensor_digest(raw)
            selected = raw[cells].cpu()
            sel = dict(side=side, arm=a, cells=cells, changed=changed, hashes=hashes, raw_sha=sig,
                       replay_sha=archive, cell_sha=[tensor_digest(v) for v in selected],
                       clamp="N" if ctx.model == "ad" else "none")
            if key in previous:
                row = previous[key]
                require(row["selection"] == sel, "stale partial replay")
            else:
                if a in REAL and not witness:
                    row = copy_record(old)
                elif a not in REAL and sig in reused:
                    row = copy_record(reused[sig])
                else:
                    row = answer_record(lm, pack, qs[side], sel, "base", "R1")
                    for k in ("truth_letter", "truth_semantic"):
                        del row[k]
                    # LM returns top-k as a tuple; persisted M2 stores its JSON list.
                    row["answer"]["top"] = list(row["answer"]["top"])
                    if a in REAL:
                        require(all(row[k] == old[k] for k in ("scores", "margin", "answer")), "M2 answer drift")
                        ledger.add(witnesses=1)
                    ledger.add(generations=1, generated_tokens=len(row["answer"]["ids"]),
                               prefill_tokens=row["input"]["length"])
                row.update(selection=sel, test="equalpatch", model=ctx.model, provenance=ctx.provenance)
                store.put(key, row)
                row = dict(row, key=list(key))
                ledger.add(rows=1, reused=int("reused_from" in row))
            reused.setdefault(sig, row)
    ledger.add(pairs=1)


def execute(ctx, output):
    ledger = Ledger("inc-equalpatch:" + ctx.model, run=output)
    with stage(ledger):
        store = Store(output / "answers/equalpatch.jsonl")
        previous = {tuple(r["key"]): r for r in store.all()}
        expected = {("equalpatch", ctx.model, p, s, a) for p, info in ctx.plans.items()
                    for s in OTHER for a in arms(info)}
        require(previous.keys() <= expected and all(r["provenance"] == ctx.provenance
                and r["status"] == "passed" for r in previous.values()), "wrong shard")
        witness = next((p["pair_id"] for p in ctx.pairs if ctx.plans[p["pair_id"]]["cells"]), None)
        host = None
        for pair in ctx.pairs:
            pid = pair["pair_id"]
            if all(store.has("equalpatch", ctx.model, pid, s, a) for s in OTHER for a in arms(ctx.plans[pid])):
                continue
            if host is None:
                if ctx.model == "ad":
                    from .adcopilot import ADHost
                    host = ADHost()
                else:
                    from .qwen import QwenHost
                    host = QwenHost()
            run_pair(ctx, pair, host, store, previous, ledger, witness == pid)
        ledger.notes(provenance=ctx.provenance, prior=len(previous), witness=witness)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for k in ("source", "pairs", "m2"):
        parser.add_argument("--" + k, type=Path, required=True)
    parser.add_argument("--model", choices=tuple(M2), required=True)
    parser.add_argument("--audit", action="store_true")
    parser.add_argument("--shards", type=Path, nargs="+")
    args = parser.parse_args()
    output, source, m2 = run_dir(), args.source.resolve(), args.m2.resolve()
    for path in (output, output / "answers", output / "summary", output / "logs"):
        require(not any(path.resolve().is_relative_to(p) for p in (source, m2.parent)), "read-only parent")
    ctx = SubInputs(source, args.pairs, args.model)
    read_m2(ctx, m2)
    if args.audit:
        from e002.inc_equalpatch_check import audit
        audit(ctx, args.shards or [output], output)
    elif args.shards:
        parser.error("--shards requires --audit")
    else:
        require(args.pairs.resolve() == output / "pairs.json", "wrong dispatch shard")
        execute(ctx, output)


if __name__ == "__main__":
    main()
