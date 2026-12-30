"""CPU validation and paired, oriented pixel-transplant effects."""
from collections import Counter, defaultdict
from hashlib import sha256
import json
import math
from statistics import mean, median

from .config import digest, YES, NO
from .inc_pixel import REGIONS, RAW, calc_pixel, design
from .runlog import tensor_digest, write_json
from .scoring import READINGS, binary_reading

STATES = ("XX", "PX", "XP", "PP")


def effects(m, side):
    """Positive = insertion raises Yes or removal lowers Yes, in recipient order."""
    xx, px, xp, pp = [m[k] for k in STATES]
    sign = {"N": 1, "V": -1}[side]
    inside, outside, total = sign*(px-xx), sign*(xp-xx), sign*(pp-xx)
    interaction = total - inside - outside
    return dict(total=total, inside_only=inside, outside_only=outside, interaction=interaction,
                inside=inside + interaction/2, outside=outside + interaction/2)


def check_pair(ctx, pair, rows, prior):
    pid, model = pair["pair_id"], ctx.model
    questions, groups, info, native, px = ctx.prepare(pair)
    hashes = rows[next(design(model, pid))]["selection"]["hashes"]
    if model == "qwen" and hashes["raw"] != {s: tensor_digest(x) for s, x in native.items()}:
        raise ValueError("native merger input fingerprint mismatch")
    plans, changes = {}, {}
    for key in design(model, pid):
        _, _, _, side, region, state = key
        row, q = rows[key], questions[side]
        a, sel = row["answer"], row["selection"]
        original = state == "XX" and (model == "qwen" or side == "N")
        cells = groups.get(region, [])
        if (side, region) not in plans:
            plans[side, region] = calc_pixel(px, side, cells)[1]
        if (row["provenance"] != ctx.provenance or row["pair_info"] != info or row["test"] != "pixel"
                or row["model"] != model or row["support"] != "R1" or row["variant"] != "base"
                or any(row[k] != q[k] for k in ("question_id", "kind", "pair_id", "view_id", "product", "camera", "role"))
                or row["input"] != ctx.base[q["question_id"]]["input"] or sel["hashes"] != hashes
                or row["body_sha256"] != sha256(q["body"].encode()).hexdigest()
                or (sel["side"], sel["region"], sel["state"]) != (side, region, state)
                or sel["clamp"] != ("N" if model == "ad" else "none") or not sel["zero_full_pixels"]
                or sel["parent_identity"] != original or any(sel[k] != v for k, v in plans[side, region].items())):
            raise ValueError(f"bad stimulus or identity {key}")
        shift = sel["merger_changes"]
        inside, outside = shift["inside"], shift["outside"]
        if (shift != changes.setdefault((side, region), shift)
                or inside != sorted(set(inside) & set(cells))
                or outside != sorted(set(outside) & (set(range(RAW)) - set(cells)))
                or state == "XX" and (inside or outside)
                or ((state[0] == "P" and bool(inside)) or (state[1] == "P" and bool(outside)))
                != (sel["raw_sha256"] != hashes["raw"][side])):
            raise ValueError(f"bad merger response scope {key}")
        if original:
            ctx.verify_identity(row)
        if state == "XX" and pid in prior:
            expected = prior[pid]["effects"]["mask"]
            if (expected["margins"][side*2] != row["margin"]
                    or expected["first"][side*2] != binary_reading(a, "first-token")):
                raise ValueError(f"graft endpoint disagrees {key}")
        if (a["ids"][0] != a["first_token"] or not 1 <= a["steps"] <= q["max_new_tokens"]
                or len(a["ids"]) != a["steps"] or not a["decode_ok"]
                or not a["bf16_tie"] and a["library_token"] != a["first_token"]
                or not math.isfinite(row["margin"]) or row["scores"]["Yes"] - row["scores"]["No"] != row["margin"]):
            raise ValueError(f"invalid answer record {key}")
        if "reused_from" in row:
            old = rows[tuple(row["reused_from"])]
            if (old["selection"]["raw_sha256"] != sel["raw_sha256"] or old["selection"]["hashes"] != hashes
                    or old["question_id"] != row["question_id"] or old["scores"] != row["scores"] or old["answer"] != a):
                raise ValueError(f"bad answer reuse {key}")
    return info, changes


def pair_result(ctx, pair, rows, prior):
    info, changes = check_pair(ctx, pair, rows, prior)
    pid, model = pair["pair_id"], ctx.model
    qc = info["direct_N_to_V"]
    areas = {}
    for region in REGIONS:
        area = {}
        for side in ("N", "V"):
            selection = {s: rows[("pixel", model, pid, side, "end" if s == "XX" else region, s)] for s in STATES}
            margins = {s: row["margin"] for s, row in selection.items()}
            answers = {s: row["answer"] for s, row in selection.items()}
            area[side] = dict(margins=margins, effects=effects(margins, side),
                              first={s: binary_reading(a, "first-token") for s, a in answers.items()},
                              library={s: {YES: "Yes", NO: "No"}.get(a["library_token"]) for s, a in answers.items()},
                              ties=[s for s, a in answers.items() if a["bf16_tie"]],
                              changed={k: len(v) for k, v in changes[side, region].items()})
        area["both"] = dict(effects={k: mean(area[s]["effects"][k] for s in ("N", "V")) for k in area["N"]["effects"]})
        areas[region] = area
    cohorts = ctx.sample.manifest.get("cohorts", {})
    batch = next((name for name in ("deep_1", "deep_2") if pid in cohorts.get(name, [])), "other")
    return dict(pair_id=pid, product=pair["product"], camera=pair["camera"], area=info["area"], batch=batch,
                direct_N_to_V=qc, near_direct=max(map(abs, qc["shift_cells"])) <= 1, regions=areas,
                mask_size=info["mask_size"], translation=info["translation"], defect=info["defect"],
                mean_rms={k: mean(v) for k, v in info["rms"].items()})


def summarize(lines):
    contrasts = {}
    for control in ("zero", "matched", "translated"):
        for side in ("N", "V", "both"):
            stats = {}
            for metric in lines[0]["regions"]["mask"][side]["effects"]:
                value = [r["regions"]["mask"][side]["effects"][metric] - (
                    0 if control == "zero" else r["regions"][control][side]["effects"][metric]) for r in lines]
                stats[metric] = dict(median=median(value), mean=mean(value), positive=sum(v > 0 for v in value))
            contrasts[side + "/" + control] = stats
    flips = {}
    for region in REGIONS:
        for side in ("N", "V"):
            items = [r["regions"][region][side]["first"] for r in lines]
            for state in STATES[1:]:
                flips[f"{region}/{side}/{state}"] = dict(Counter(
                    f"{item['XX'] or 'invalid'}->{item[state] or 'invalid'}" for item in items))
    return dict(pairs=len(lines), mask_minus=contrasts, transitions_from_XX=flips,
                med_abs_diff_rms={c: median(abs(r["mean_rms"]["mask"] - r["mean_rms"][c]) for r in lines)
                                  for c in REGIONS[1:]})


def audit(ctx, shards, output, graft=None):
    rows, files, prior = {}, {}, {}
    if graft:
        for line in json.loads(graft.read_text()):
            if line["clamp"] == ("N" if ctx.model == "ad" else "none"):
                if line["pair_id"] in prior:
                    raise ValueError("duplicate graft endpoint")
                prior[line["pair_id"]] = line
        if not any(p["pair_id"] in prior for p in ctx.pairs):
            raise ValueError("no comparable graft endpoints")
    for shard in shards:
        path = shard.resolve() / "answers/pixel.jsonl"
        files[str(path)] = digest(path)
        with path.open() as stream:
            for line in stream:
                r = json.loads(line)
                k = tuple(r["key"])
                if r["status"] != "passed" or k in rows:
                    raise ValueError(f"failed or duplicate {k}")
                rows[k] = r
    wanted = {k for p in ctx.pairs for k in design(ctx.model, p["pair_id"])}
    if wanted != rows.keys():
        raise ValueError(f"missing={len(wanted-rows.keys())} extra={len(rows.keys()-wanted)}")
    lines = [pair_result(ctx, pair, rows, prior) for pair in ctx.pairs]
    groups = defaultdict(list)
    for r in lines:
        for label in ("all", "direct<=1" if r["near_direct"] else "direct>1", r["area"], r["batch"]):
            groups[label].append(r)
    answers = [r["answer"] for r in rows.values()]
    summary = dict(model=ctx.model, pairs=len(lines), rows=len(rows), source=ctx.provenance, files=files,
                   audit_sha256=digest(__file__), graft_sha256=digest(graft) if graft else None,
                   verified_graft_pairs=sum(r["pair_id"] in prior for r in lines),
                   bf16_ties=sum(a["bf16_tie"] for a in answers),
                   library_changes=sum(a["library_token"] != a["first_token"] for a in answers),
                   invalid={tag: sum(binary_reading(a, tag) is None for a in answers) for tag in READINGS},
                   groups={k: summarize(v) for k, v in groups.items()})
    root = output / "summary"
    write_json(root / f"pixel-{ctx.model}-pairs.json", lines)
    write_json(root / f"pixel-{ctx.model}.json", summary)
    print(f"pixel-{ctx.model} verified {len(rows)} rows, {len(lines)} pairs")
