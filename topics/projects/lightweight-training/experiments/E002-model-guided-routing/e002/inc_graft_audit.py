"""CPU-only shard verification and signed within-pair effects for inc_graft."""
from __future__ import annotations

from collections import defaultdict
from hashlib import sha256
import json
import math
from statistics import mean, median

from .config import digest, NO, YES
from .inc_graft import CLAMPS, REGIONS, SIDES, RAW, CMP, design, transplant
from .runlog import tensor_digest, write_json
from .scoring import binary_reading, READINGS


def contrasts(m):
    """Removal is signed as the margin lost by replacing the local visible rows."""
    nn, vn, nv, vv = (m[s] for s in ("NN", "VN", "NV", "VV"))
    insert, remove = vn - nn, vv - nv
    return dict(insert=insert, remove=remove, local=(insert + remove) / 2,
                outside=((nv - nn) + (vv - vn)) / 2, interaction=remove - insert,
                D=vv - nn, C=(vv + nn) / 2)


def check_pair(ctx, pair, rows):
    """Rebuild the physical controls, recompute native tensor hashes and check AD endpoint logs."""
    model, pid = ctx.model, pair["pair_id"]
    qs, regions, expected, z = ctx.plan(pair)
    initial = rows[next(design(model, pid))]
    hashes, info = initial["selection"]["hashes"], initial["pair_info"]
    if any(info.get(k) != v for k, v in expected.items()):
        raise ValueError(f"control plan changed {pid}")
    difference = info["differing_raw"]
    if (not difference or difference != sorted(set(difference)) or min(difference) < 0 or max(difference) >= RAW
            or not 0 <= info["differing_cmp"] <= (CMP if model == "ad" else 0)
            or model == "ad" and (hashes["cmp"]["N"] != hashes["cmp"]["V"]) != bool(info["differing_cmp"])):
        raise ValueError("invalid endpoint change counts")
    if model == "qwen" and difference != (z["V"] != z["N"]).any(-1).nonzero().flatten().tolist():
        raise ValueError("native endpoint change count mismatch")
    by_state = {}
    for key in design(model, pid):
        row = rows[key]
        _, _, _, clamp, region, state = key
        donor, receiver = state
        sel, ans = row["selection"], row["answer"]
        identity = region == "end" and clamp in (receiver, "none")
        cells = regions.get(region, [])
        q = qs[receiver]
        fields = ("pair_id", "product", "camera", "question_id", "view_id", "role", "kind")
        if (row["provenance"] != ctx.provenance or row["pair_info"] != info
                or row["test"] != "graft" or row["model"] != model or row["support"] != "R1" or row["variant"] != "base"
                or any(row[k] != q[k] for k in fields) or row["body_sha256"] != sha256(q["body"].encode()).hexdigest()
                or row["input"] != ctx.base[q["question_id"]]["input"] or sel["hashes"] != hashes
                or (sel["state"], sel["region"], sel["clamp"]) != (state, region, clamp)
                or sel["cells"] != cells or sel["changed"] != sorted(set(cells) & set(difference))
                or sel["identity"] != identity or sel["zero_and_full_exact"] != (region == "end")):
            raise ValueError(f"wrong prompt, dimensions, selection or scope {key}")
        if (sel["mixed"] != by_state.setdefault((region, state), sel["mixed"])
                or region == "end" and sel["mixed"] != hashes["raw"][receiver]
                or bool(sel["changed"]) != (sel["mixed"] != hashes["raw"][receiver])):
            raise ValueError(f"inconsistent transplant hashes {key}")
        if model == "qwen" and clamp == "none":
            mixed, _ = transplant(z[receiver], z[donor], cells)
            if tensor_digest(mixed) != sel["mixed"]:
                raise ValueError(f"native tensor mismatch {key}")
        if identity:
            ctx.verify_identity(row)
        if (ans["ids"][0] != ans["first_token"] or len(ans["ids"]) != ans["steps"]
                or not 1 <= ans["steps"] <= q["max_new_tokens"] or not ans["decode_ok"]
                or not ans["bf16_tie"] and ans["first_token"] != ans["library_token"]
                or not math.isfinite(row["margin"]) or row["margin"] != row["scores"]["Yes"] - row["scores"]["No"]):
            raise ValueError(f"generation or score mismatch {key}")
        if "reused_from" in row:
            old = rows[tuple(row["reused_from"])]
            if (old["selection"]["mixed"] != sel["mixed"] or old["pair_info"] != info
                    or hashes["cmp"][old["selection"]["clamp"]] != hashes["cmp"][clamp]
                    or old["scores"] != row["scores"] or old["answer"] != ans):
                raise ValueError(f"bad answer reuse {key}")
    return info, regions


def pair_effects(ctx, pair, rows):
    info, regions = check_pair(ctx, pair, rows)
    model, pid = ctx.model, pair["pair_id"]
    qc = info["direct_N_to_V"]
    near = max(map(abs, qc["shift_cells"])) <= 1
    small_r1 = all(max(map(abs, part["shift_cells"])) <= 1 for part in info["from_R1"].values())
    dist = info["host_distance"]
    for clamp in CLAMPS[model]:
        key = ("graft", model, pid, clamp)
        effects = {}
        for region in REGIONS:
            group = {s: rows[key + ("end" if s[0] == s[1] else region, s)] for s in ("NN", "VN", "NV", "VV")}
            m = {s: row["margin"] for s, row in group.items()}
            effects[region] = dict(contrasts(m), margins=m,
                                   first={s: binary_reading(r["answer"], "first-token") for s, r in group.items()},
                                   library={s: {YES: "Yes", NO: "No"}.get(r["answer"]["library_token"]) for s, r in group.items()},
                                   ties=[s for s, r in group.items() if r["answer"]["bf16_tie"]])
        assignment = info["matching"]["assignment"]
        matched_dist = dict(zip(regions["matched"], dist["matched"]))
        mae = mean(abs(matched_dist[j] - x) for j, x in zip(assignment, dist["mask"]))
        yield dict(pair_id=pid, product=pair["product"], camera=pair["camera"], area=info["area"],
                   defect=info["defect"], clamp=clamp, mask_size=info["mask_size"], direct_N_to_V=qc,
                   near_direct=near, near_R1=small_r1, match_mae=info["matching"]["mae"],
                   host_cos_mae=mae, effects=effects)


def summarize(lines):
    out = {}
    for control in ("zero", "random", "matched"):
        stats = {}
        for metric in ("insert", "remove", "local", "outside", "interaction", "D", "C"):
            if control != "zero" and metric in ("D", "C", "outside"):
                continue
            values = [r["effects"]["mask"][metric] -
                      (0 if control == "zero" else r["effects"][control][metric]) for r in lines]
            stats[metric] = dict(median=median(values), mean=mean(values), positive=sum(x > 0 for x in values))
        out[control] = stats
    flips = {}
    for region in REGIONS:
        flips[region] = {}
        for a, b in (("NN", "VN"), ("NV", "VV")):
            events = defaultdict(int)
            for r in lines:
                f = r["effects"][region]["first"]
                events[f"{f[a] or 'invalid'}->{f[b] or 'invalid'}"] += 1
            flips[region][a + "-" + b] = dict(events)
    return dict(pairs=len(lines), mask_minus=out, first_token=flips,
                median_match_mae={k: median(r["match_mae"][k] for r in lines) for k in lines[0]["match_mae"]},
                median_host_cos_mae=median(r["host_cos_mae"] for r in lines))


def audit(ctx, shards, output):
    rows, files = {}, {}
    model = ctx.model
    for shard in shards:
        path = shard.resolve() / "answers/graft.jsonl"
        files[str(path)] = digest(path)
        with path.open() as stream:
            for line in stream:
                r = json.loads(line)
                k = tuple(r["key"])
                if r["status"] != "passed" or k in rows:
                    raise ValueError(f"failed or duplicate {k}")
                rows[k] = r
    wanted = {key for pair in ctx.pairs for key in design(model, pair["pair_id"])}
    if wanted != rows.keys():
        raise ValueError(f"missing={len(wanted-rows.keys())} extra={len(rows.keys()-wanted)}")
    lines = [r for pair in ctx.pairs for r in pair_effects(ctx, pair, rows)]
    groups = defaultdict(list)
    for row in lines:
        for label in ("all", "direct<=1" if row["near_direct"] else "direct>1",
                      "R1both<=1" if row["near_R1"] else "R1either>1", row["area"], row["product"]):
            groups[row["clamp"] + "/" + label].append(row)
    answers = [r["answer"] for r in rows.values()]
    summary = dict(model=model, pairs=len(ctx.pairs), rows=len(rows), source=ctx.provenance, files=files,
                   audit_sha256=digest(__file__), bf16_ties=sum(a["bf16_tie"] for a in answers),
                   library_changes=sum(a["library_token"] != a["first_token"] for a in answers),
                   invalid={tag: sum(binary_reading(a, tag) is None for a in answers) for tag in READINGS},
                   groups={k: summarize(v) for k, v in groups.items()})
    root = output / "summary"
    write_json(root / f"graft-{model}-pairs.json", lines)
    write_json(root / f"graft-{model}.json", summary)
    print(f"graft-{model} verified {len(rows)} rows, {len(ctx.pairs)} pairs")
