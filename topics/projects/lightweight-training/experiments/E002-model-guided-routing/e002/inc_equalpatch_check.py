"""CPU acceptance for M3. Recover physical cell choices and BF16 edits without a model."""
from collections import Counter, defaultdict
from hashlib import sha256
import json
import math
from statistics import mean, median

import torch

from .config import NO, YES, digest
from .inc_equalpatch import (ANGLE, ARMS, CMP, LINEAR, OTHER, RAW, REAL, WIDTH,
                            arms, design, endpoint_path, norm, require, rounded)
from .inc_order_check import validate_answer
from .runlog import tensor_digest, write_json
from .scoring import READINGS, binary_reading

COMPARISONS = {
    "main": ("target", "sibling"),
    "angle": ("angle_target", "angle_sibling"),
    "linear": ("linear_target", "linear_sibling"),
    "target_random": ("angle_target", "angle_random"),
    "sibling_random": ("angle_sibling", "angle_random"),
}


def positions(model):
    """The binary template advances by 24 (Qwen) or by the 100 diagonal AD rows."""
    c = torch.arange(RAW)
    block = torch.stack((torch.zeros_like(c), c // 24, c % 24))
    if model == "ad":
        j = torch.arange(CMP)
        block = torch.cat((block, torch.stack((torch.zeros_like(j), j, j))), dim=1)
    span = int(block.max()) + 1
    def text(start, n):
        return torch.arange(start, start+n).repeat(3, 1)
    return torch.cat((text(0, 15), block+15, text(15+span, 2),
                      block+17+span, text(17+2*span, 39)), dim=1)[:, None, :]


def radians(x, y):
    """Independent half-angle formula. Zero vectors receive no angular dose."""
    a, b = norm(x), norm(y)
    u, v = x / a.clamp_min(1e-100), y / b.clamp_min(1e-100)
    theta = 2 * torch.atan2(norm(u-v), norm(u+v))
    return torch.where((a > 0) & (b > 0), theta, 0.).flatten()


def geometry(data, pid, side, cells):
    """Check the design and bound per-cell BF16 error before measuring the residual."""
    ideal, theta, dose = design(data, pid, side, cells)
    x, t, s = data.double()
    radius = norm(x).flatten()
    actual = dict(zip(REAL, data))
    true_angles = torch.stack((radians(x, t), radians(x, s)))
    valid = (true_angles.sin() > 1e-10).all(0)
    require(torch.allclose(theta, true_angles.amin(0) * valid, atol=1e-10, rtol=1e-10),
            "angle is not the smaller rotation")
    require(torch.equal(dose, torch.minimum(norm(t-x), norm(s-x)).flatten()), "wrong linear dose")
    for arm, y in ideal.items():
        if arm in ANGLE:
            require(torch.allclose(norm(y).flatten(), radius, rtol=1e-10, atol=1e-12)
                    and torch.allclose(radians(x, y), theta, rtol=1e-10, atol=1e-10), "rotation mismatch")
            if arm != "angle_random":
                j = ANGLE.index(arm)
                residual = radians(y, (t, s)[j]) + theta - true_angles[j]
                require((residual.abs() < 1e-9).all(), "wrong tangent")
        else:
            end = (t, s)[LINEAR.index(arm)]
            require(torch.allclose(norm(y-x).flatten(), dose, rtol=1e-10, atol=1e-12)
                    and torch.allclose(norm(y-x) + norm(y-end), norm(x-end), rtol=1e-10, atol=1e-12),
                    "linear arm is not a contraction")
        actual[arm] = rounded(data[0], y)
        # Round-to-nearest BF16 has at most 2^-8 relative error for normal values.
        require((norm(actual[arm].double()-y) <= .003907 * norm(y) + 1e-35).all(), "BF16 rounding")
    width = math.sqrt(x.shape[1])
    metrics = {}
    for arm, v in actual.items():
        y = v.double()
        metrics[arm] = dict(angle_rad=radians(x, y).tolist(), norm_l2=norm(y).flatten().tolist(),
                            delta_rms=(norm(y-x).flatten()/width).tolist())
    return actual, dict(theta_rad=theta.tolist(), linear_rms=(dose/width).tolist(), arms=metrics)


def compare_dose(dose, m2):
    # The legacy M2 "rms" stores mean squared difference without a square root.
    require(len(dose["delta_rms"]) == len(m2["rms"]) and all(
        math.isclose(value**2, mse, rel_tol=1e-5, abs_tol=1e-12)
        for value, mse in zip(dose["delta_rms"], m2["rms"])), "M2 merger MSE mismatch")


def check_answer(row, q, old, model):
    validate_answer(row, q)
    ans = row["answer"]
    tie = ans["bf16_tie"]
    first = YES if row["margin"] >= 0 else NO
    require(row["model"] == model and row["test"] == "equalpatch" and row["variant"] == "base"
            and row["support"] == "R1" and row["asked_id"] == q["question_id"]
            and all(row[k] == q[k] for k in ("question_id", "pair_id", "kind", "view_id", "role",
                    "product", "camera", "defect_code", "area_bin", "small_batch"))
            and row["body_sha256"] == sha256(q["body"].encode()).hexdigest()
            and row["input"] == old["input"] and row["kind"] == "binary"
            and not ({"truth_letter", "truth_semantic"} & row.keys())
            and (not tie or ans["first_token"] == first)
            and ans["first_in_candidates"] == (ans["first_token"] in (YES, NO))
            and ans["decode_first"] == ((256 if model == "ad" else 104) if ans["steps"] > 1 else None),
            "question, BF16 tie or decode drift")


def check_side(ctx, folder, pid, side, info, q, table, witness, files):
    model, cells = ctx.model, info["cells"]
    old = ctx.old[pid, side, "base"]
    hashes = old["selection"]["hashes"]
    require(hashes["pos"] == tensor_digest(positions(model)), "wrong M-RoPE")
    archive, dose = None, {}
    if cells:
        path = endpoint_path(folder, pid, side)
        archive = files[str(path)] = digest(path)
        data = torch.frombuffer(bytearray(path.read_bytes()), dtype=torch.bfloat16).reshape(3, len(cells), WIDTH)
        actual, dose = geometry(data, pid, side, cells)
        for a in ("target", "sibling"):
            compare_dose(dose["arms"][a], ctx.old[pid, side, a]["selection"]["merger_dose"])
    replay = {}
    for a in arms(info):
        row = table[a]
        sel = row["selection"]
        sig = sel["raw_sha"]
        check_answer(row, q, old, model)
        changed, shas = [], []
        if cells:
            shas = [tensor_digest(v) for v in actual[a]]
            changed = [c for c, diff in zip(cells, (actual[a] != actual["base"]).any(-1)) if diff]
        require(sel == dict(side=side, arm=a, cells=cells, changed=changed, hashes=hashes,
                            replay_sha=archive, raw_sha=sig, cell_sha=shas, clamp="N" if model == "ad" else "none")
                and len(bytes.fromhex(sig)) == 32 and (sig != hashes["z"][side]) == bool(changed),
                "edited rows, identities or hashes disagree")
        if a in REAL:
            parent = ctx.old[pid, side, a]
            prior = parent["selection"]
            require(sig == prior["raw_sha"] and prior["hashes"] == hashes and prior["changed"] == changed
                    and row.get("reused_from") == (None if witness else parent["key"])
                    and all(row[k] == parent[k] for k in ("scores", "margin", "answer")), "M2 endpoint drift")
            if prior["parent_identity"]:
                ctx.verify_identity(row)
        elif sig in replay:
            source = replay[sig]
            require(row.get("reused_from") == source["key"] and shas == source["selection"]["cell_sha"]
                    and all(row[k] == source[k] for k in ("scores", "margin", "answer")), "wrong reuse")
        else:
            require("reused_from" not in row, "unknown donor")
        replay.setdefault(sig, row)
    return dose


def effects(m):
    if "target" not in m["N"]:
        return {}
    def contrast(t, c):
        insert = m["N"][t] - m["N"][c]
        remove = m["V"][c] - m["V"][t]
        return dict(insert=insert, remove=remove, local=(insert+remove)/2)
    return {a: contrast(a, "base") for a in ARMS[1:]} | {
        name: contrast(t, c) for name, (t, c) in COMPARISONS.items()}


def check_pair(ctx, pair, folder, rows, witness, files):
    pid = pair["pair_id"]
    qs, info, _ = ctx.prepare(pair)
    require(info == ctx.plans[pid], "physical cells or pixels changed")
    table = {s: {a: rows["equalpatch", ctx.model, pid, s, a] for a in arms(info)} for s in OTHER}
    doses = {s: check_side(ctx, folder, pid, s, info, qs[s], table[s], witness, files) for s in OTHER}
    def values(f):
        return {s: {a: f(row) for a, row in local.items()} for s, local in table.items()}
    m = values(lambda r: r["margin"])
    first = values(lambda r: binary_reading(r["answer"], "first-token"))
    old = ctx.m2_pairs[pid]
    result = {k: old[k] for k in ("pair_id", "product", "camera", "tag", "area", "deep", "near",
                                   "high", "defect", "coverage", "eligible", "matched_subpatches")}
    result.update(cells=info["cells"], margins=m, first=first, effects=effects(m), doses=doses,
                  changed=values(lambda r: len(r["selection"]["changed"])),
                  ties=values(lambda r: r["answer"]["bf16_tie"]),
                  library=values(lambda r: {YES:"Yes", NO:"No"}.get(r["answer"]["library_token"])))
    if info["cells"]:
        require(all(abs(result["effects"]["main"][k] - v) < 1e-10
                    for k, v in old["effects"]["main"].items()), "M2 effect mismatch")
    return result


def desc(x):
    if not x:
        return {"n": 0}
    return dict(n=len(x), mean=mean(x), median=median(x), positive=sum(v > 0 for v in x),
                zero=sum(v == 0 for v in x), max_abs=max(map(abs, x)))


def summarize(items):
    data = [r for r in items if r["eligible"]]
    result = dict(n=len(items), eligible=len(data))
    for name, (t, c) in ({a: (a, "base") for a in ARMS[1:]} | COMPARISONS).items():
        vals = [r["effects"][name] for r in data]
        stats = {k: desc([v[k] for v in vals]) for k in ("insert", "remove", "local")}
        stats["both_positive"] = sum(min(v["insert"], v["remove"]) > 0 for v in vals)
        for s in OTHER:
            stats[s] = dict(Counter(f"{r['first'][s][c] or 'invalid'}->{r['first'][s][t] or 'invalid'}"
                                    for r in data))
        result[name] = stats
    return result


def dose_summary(rows):
    data = [r["doses"][s] for r in rows if r["eligible"] for s in OTHER]
    def collect(a, k):
        return [v for d in data for v in d["arms"][a][k]]
    def gap(x, y):
        return desc([abs(a-b) for a, b in zip(x, y, strict=True)])
    theta = [v for d in data for v in d["theta_rad"]]
    linear = [v for d in data for v in d["linear_rms"]]
    out = dict(theta_rad=desc(theta), linear_rms=desc(linear), changed={
        a: sum(r["changed"][s][a] for r in rows if r["eligible"] for s in OTHER) for a in ARMS})
    fields = ("angle_rad", "delta_rms", "norm_l2")
    out["realized"] = {a: {k: desc(collect(a, k)) for k in fields} for a in ARMS}
    out["absolute_errors"] = {
        a: dict(angle_rad=gap(theta, collect(a, "angle_rad")),
                norm_l2=gap(collect("base", "norm_l2"), collect(a, "norm_l2"))) for a in ANGLE}
    for a in LINEAR:
        out["absolute_errors"][a] = dict(delta_rms=gap(linear, collect(a, "delta_rms")))
    out["signed_gaps"] = {}
    for name, (t, c) in COMPARISONS.items():
        out[name] = {k: gap(collect(t, k), collect(c, k)) for k in fields}
        out["signed_gaps"][name] = {
            k: desc([x-y for x, y in zip(collect(t, k), collect(c, k), strict=True)]) for k in fields}
    return out


def audit(ctx, shards, output):
    files, lines, rows, seen = {}, [], {}, set()
    lookup = {p["pair_id"]: p for p in ctx.pairs}
    for folder in (x.resolve() for x in shards):
        path = folder / "answers/equalpatch.jsonl"
        ids = json.loads((folder / "pairs.json").read_bytes())
        require(ids and len(set(ids)) == len(ids) and set(ids) <= lookup.keys() - seen, "pair shard overlap")
        seen.update(ids)
        files[str(path)] = digest(path)
        files[str(folder / "pairs.json")] = digest(folder / "pairs.json")
        expected = {("equalpatch", ctx.model, p, s, a) for p in ids for s in OTHER for a in arms(ctx.plans[p])}
        with path.open() as stream:
            for line in stream:
                row = json.loads(line)
                key = tuple(row["key"])
                require(key in expected and row["status"] == "passed"
                        and row["provenance"] == ctx.provenance, "failed, stale or duplicate")
                expected.remove(key)
                rows[key] = row
        require(not expected, "missing results")
        witness = next((p for p in ids if ctx.plans[p]["cells"]), None)
        for p in ids:
            lines.append(check_pair(ctx, lookup[p], folder, rows, witness == p, files))
    require(seen == lookup.keys(), "incomplete audit")
    lines.sort(key=lambda x: x["pair_id"])
    groups = defaultdict(list)
    for r in lines:
        tags = ["all", r["tag"], r["area"], "near" if r["near"] else "far", "product_" + r["product"]]
        if r["deep"]:
            tags.append("deep")
        if r["coverage"].get("target", 0.) >= .5:
            tags.append("target50")
        if r["eligible"] and all(r["changed"][s][a] == r["eligible"] for s in OTHER for a in ANGLE):
            tags.append("all_rotations_active")
            # A sensitivity subset only. Keep low-dose and rounded no-ops in the main contrast.
            if all(math.isclose(t, c, rel_tol=.01) for s in OTHER for k in ("angle_rad", "delta_rms", "norm_l2")
                   for t, c in zip(*(r["doses"][s]["arms"][a][k] for a in ANGLE[:2]), strict=True)):
                tags.append("angle_pair_within_1pct")
        if r["eligible"] and not any(r["ties"][s][a] for s in OTHER for a in ANGLE):
            tags.append("angles_without_ties")
        for name in tags:
            groups[name].append(r)
    answers = [r["answer"] for r in rows.values()]
    summary = dict(model=ctx.model, pairs=len(lines), rows=len(rows), files=files, source=ctx.provenance,
                   verified_endpoints=sum(r["selection"]["arm"] in REAL for r in rows.values()),
                   fresh_endpoints=sum(r["selection"]["arm"] in REAL and "reused_from" not in r
                                       for r in rows.values()),
                   audit_sha256=digest(__file__), reused=sum("reused_from" in r for r in rows.values()),
                   bf16_ties=sum(a["bf16_tie"] for a in answers),
                   library_changes=sum(a["first_token"] != a["library_token"] for a in answers),
                   invalid={k: sum(binary_reading(a, k) is None for a in answers) for k in READINGS},
                   groups={g: summarize(v) for g, v in groups.items()}, dose=dose_summary(lines))
    target = output / "summary" / f"equalpatch-{ctx.model}-pairs.json"
    write_json(target, lines)
    summary["pairs_sha256"] = digest(target)
    write_json(output / "summary" / f"equalpatch-{ctx.model}.json", summary)
    print(ctx.model, "verified", len(lines), "pairs", len(rows), "rows")
