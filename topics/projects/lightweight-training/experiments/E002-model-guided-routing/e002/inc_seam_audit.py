"""CPU-only reconstruction of seam controls and crossed core/ring contrasts."""
from collections import Counter, defaultdict
from hashlib import sha256
import json
import math
from statistics import mean, median

from .config import digest, YES, NO
from .inc_seam import RAW, REGIONS, STATES, READS, compose, design
from .runlog import tensor_digest, write_json
from .scoring import READINGS, binary_reading


def effects(m):
    """Positive core_H/core_V means changing H to V raised Yes at the named fixed ring."""
    hh, vh, hv, vv = (m[k] for k in STATES)
    return dict(core_H=vh-hh, core_V=vv-hv, core=(vh-hh+vv-hv)/2, ring=(hv-hh+vv-vh)/2,
                interaction=vv-vh-hv+hh, cross_excess=(vh+hv-vv-hh)/2,
                donor_total=vv-hh, HH_minus_N=hh-m["NN"], VV_minus_N=vv-m["NN"])


def check_pair(ctx, pair, rows):
    pid, model = pair["pair_id"], ctx.model
    question, info, px, native = ctx.prepare(pair)
    hashes = rows[next(design(model, pid))]["selection"]["hashes"]
    if model == "qwen" and hashes["base"] != tensor_digest(native):
        raise ValueError("native endpoint mismatch")
    for key in design(model, pid):
        _, _, _, region, state, read = key
        row = rows[key]
        sel, a = row["selection"], row["answer"]
        if read == "XX":
            plan = dict(pixel_sha256=info["original_px"]["N"], changed_core=[], changed_ring=[])
            ctx.verify_identity(row)
        elif read == "PP":
            reg = info["regions"][region]
            _, plan = compose(px, reg, state)
            whole_changes = sel["changed"]
        elif sel["changed"] != sorted(set(whole_changes) - set(reg["merger"])):
            raise ValueError(f"exterior response leaked {key}")
        if (row["provenance"] != ctx.provenance or row["pair_info"] != info or row["test"] != "seam"
                or row["model"] != model or row["support"] != "R1" or row["variant"] != "base"
                or any(row[k] != question[k] for k in ("question_id", "kind", "pair_id", "view_id", "product", "camera", "role"))
                or row["body_sha256"] != sha256(question["body"].encode()).hexdigest()
                or row["input"] != ctx.base[question["question_id"]]["input"] or sel["hashes"] != hashes
                or (sel["region"], sel["state"], sel["read"]) != (region, state, read)
                or sel["clamp"] != ("N" if model == "ad" else "none") or any(sel[k] != v for k, v in plan.items())
                or sel["changed"] != sorted(set(sel["changed"]) & set(range(RAW)))
                or read == "XX" and sel["changed"]
                or bool(sel["changed"]) != (sel["raw_sha256"] != hashes["base"])):
            raise ValueError(f"wrong prompt, seam inputs or scope {key}")
        if (a["ids"][0] != a["first_token"] or not 1 <= a["steps"] <= question["max_new_tokens"]
                or len(a["ids"]) != a["steps"] or not a["decode_ok"]
                or not a["bf16_tie"] and a["library_token"] != a["first_token"]
                or not math.isfinite(row["margin"]) or row["scores"]["Yes"] - row["scores"]["No"] != row["margin"]):
            raise ValueError(f"invalid answer record {key}")
        if "reused_from" in row:
            old = rows[tuple(row["reused_from"])]
            if (old["selection"]["raw_sha256"] != sel["raw_sha256"] or old["selection"]["hashes"] != hashes
                    or old["question_id"] != row["question_id"] or old["scores"] != row["scores"] or old["answer"] != a):
                raise ValueError(f"bad answer reuse {key}")
    return info


def pair_result(ctx, pair, rows):
    info = check_pair(ctx, pair, rows)
    pid, model = pair["pair_id"], ctx.model
    base = rows[next(design(model, pid))]
    panels = {}
    for read in READS:
        table = {}
        for region in REGIONS:
            group = {s: rows["seam", model, pid, region, s, read] for s in STATES}
            group["NN"] = base
            m = {s: r["margin"] for s, r in group.items()}
            a = {s: r["answer"] for s, r in group.items()}
            table[region] = dict(margins=m, effects=effects(m),
                                 first={s: binary_reading(v, "first-token") for s, v in a.items()},
                                 library={s: {YES: "Yes", NO: "No"}.get(v["library_token"]) for s, v in a.items()},
                                 ties=[s for s, v in a.items() if v["bf16_tie"]])
        table["diff"] = {k: x-table["translated"]["effects"][k] for k, x in table["target"]["effects"].items()}
        panels[read] = table
    cohorts = ctx.sample.manifest.get("cohorts", {})
    batch = next((name for name in ("deep_1", "deep_2") if pid in cohorts.get(name, [])), "other")
    return dict(pair_id=pid, product=pair["product"], camera=pair["camera"], batch=batch, panels=panels,
                near_VN=max(map(abs, info["shifts"]["VN"]["shift_cells"])) <= 1,
                near_HN=max(map(abs, info["shifts"]["HN"]["shift_cells"])) <= 1,
                unclipped=all(not x["clipped_outer_edges"] for x in info["measurements"].values()),
                **{k: info[k] for k in ("area", "defect", "donor_pair", "shifts", "match", "measurements")})


def summarize(lines):
    groups = {(r["product"], r["camera"]) for r in lines}
    results = dict(n=len(lines), cameras=len(groups))
    for read in READS:
        table = [r["panels"][read] for r in lines]
        summed = {}
        for region in (*REGIONS, "diff"):
            es = [t[region] if region == "diff" else t[region]["effects"] for t in table]
            stats = {}
            for k in es[0]:
                v = [e[k] for e in es]
                by_cam = defaultdict(list)
                for row, x in zip(lines, v):
                    by_cam[row["product"], row["camera"]].append(x)
                stats[k] = dict(mean=mean(v), median=median(v), positive=sum(x>0 for x in v),
                                camera_median=median(mean(g) for g in by_cam.values()))
            stats["both_core_positive"] = sum(e["core_H"]>0 and e["core_V"]>0 for e in es)
            if region != "diff":
                for a, b in (("HH", "VH"), ("HV", "VV"), ("NN", "HH"), ("NN", "VV")):
                    stats[a + "-" + b] = dict(Counter(
                        f"{item[a] or 'invalid'}->{item[b] or 'invalid'}" for item in (t[region]["first"] for t in table)))
            summed[region] = stats
        results[read] = summed
    results["median_abs_match_residual"] = {k: median(abs(r["match"]["residual"][k]) for r in lines)
                                            for k in lines[0]["match"]["residual"]}
    return results


def audit(ctx, shards, output):
    rows, files = {}, {}
    for shard in shards:
        path = shard.resolve() / "answers/seam.jsonl"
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
    lines = [pair_result(ctx, pair, rows) for pair in ctx.pairs]
    groups = defaultdict(list)
    for r in lines:
        for label in ("all", "VN<=1" if r["near_VN"] else "VN>1", "both<=1" if r["near_VN"] and r["near_HN"] else "either>1",
                      "unclipped" if r["unclipped"] else "clipped", r["area"], r["batch"]):
            groups[label].append(r)
    answers = [r["answer"] for r in rows.values()]
    summary = dict(model=ctx.model, pairs=len(lines), rows=len(rows), source=ctx.provenance, files=files,
                   audit_sha256=digest(__file__), bf16_ties=sum(a["bf16_tie"] for a in answers),
                   library_changes=sum(a["library_token"] != a["first_token"] for a in answers),
                   invalid={tag: sum(binary_reading(a, tag) is None for a in answers) for tag in READINGS},
                   groups={k: summarize(v) for k, v in groups.items()})
    root = output / "summary"
    write_json(root / f"seam-{ctx.model}-pairs.json", lines)
    write_json(root / f"seam-{ctx.model}.json", summary)
    print(f"seam-{ctx.model} verified {len(rows)} rows, {len(lines)} pairs")
