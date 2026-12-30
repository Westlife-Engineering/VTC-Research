"""CPU acceptance of M4. Verify complete factorials, archived doses and absolute positions."""
from collections import Counter, defaultdict
from hashlib import sha256
import json

import torch

from .config import YES, NO, digest
from .inc_equalpatch_check import desc, positions, require
from .inc_order_check import validate_answer
from .inc_transport import CLAMP, CROSS, EDITS, SCORES, SIDES, keys, layouts, same
from .runlog import tensor_digest, write_json
from .scoring import READINGS, binary_reading


def specification(model, layout, selected):
    """Original slot offsets survive truncation, including AD's reserved 100 positions."""
    n = 676 if model == "ad" else 576
    r, q = map(int,layout.split("-")[0].split("x"))
    ri = [i for i in range(576) if i//24%3 == i%24%3 == 0] if r == 64 else list(range(r))
    qi = selected if q == 24 else list(range(q))
    offset = n+17
    keep = [*range(15), *(15+i for i in ri), n+15,n+16, *(offset+i for i in qi),
            *range(offset+n,offset+n+39)]
    pos = positions(model)[:,:,keep]
    spec = dict(rows_ref=r, rows_query=q, length=56+r+q, text_tokens=56, stem_tokens=16,
                option_tokens=0, query_index="all" if q>=576 else [offset+i for i in qi])
    return ri,qi,pos,spec


def check_row(ctx, key, row, data, witness):
    _,model,pid,s,layout,arm = key
    qs,info,edits = data
    q = qs[s]
    a,sel = row["answer"],row["selection"]
    require(row["status"] == "passed" and row["test"] == "transport" and row["model"] == model
            and row["provenance"] == ctx.provenance and row["witness"] is witness
            and row["support"] == "R1" and row["variant"] == "base"
            and row["body_sha256"] == sha256(q["body"].encode()).hexdigest()
            and row["asked_id"] == q["question_id"] and row["kind"] == "binary"
            and not ({"truth_letter","truth_semantic"} & row.keys()) and all(row[k]==q[k] for k in
                ("question_id","pair_id","view_id","area_bin","role","product","camera","defect_code","small_batch")),
            "receiver, prompt or provenance drift")
    validate_answer(row,q)
    ri,qi,pos,spec = specification(model,layout,info["h24"])
    require(row["input"] == spec and sel["ref_idx"] == ri and sel["query_idx"] == qi
            and sel["pos"] == tensor_digest(pos) and sel["side"] == s and sel["arm"] == arm
            and sel["layout"] == layout and sel["info"] == info, "physical layout, endpoints or dose changed")
    require(a["first_in_candidates"] == (a["first_token"] in (YES,NO))
            and (not a["bf16_tie"] or a["first_token"] == (YES if row["margin"]>=0 else NO))
            and a["decode_first"] == (int(pos.max())+1 if a["steps"]>1 else None), "binary reading")
    require((witness and layout == "576x576" and arm == "base") == ("m3_witness" in row),
            "missing or unexpected M3 witness")
    if "m3_witness" in row:
        require(row["m3_witness"] == {k:ctx.prior[pid,s,"base"][k] for k in SCORES}, "M3 witness drift")
    common = info["common"]
    changed, hashes = [], []
    if common:
        actual = edits[s][arm]
        changed = [c for c,d in zip(common,(actual != edits[s]["base"]).any(1),strict=True) if d]
        hashes = [tensor_digest(v) for v in actual]
    require(sel["cell_sha"] == hashes and sel["changed"] == changed
            and set(common) <= set(qi) and all(len(bytes.fromhex(x))==32 for x in (*sel["row_hashes"],sel["embeds"]))
            and len(sel["row_hashes"]) == 4 and sel["row_hashes"][1::2] ==
            [tensor_digest(torch.tensor(t)) for t in (ri,qi)], "physical edits, row SHA or indices")
    if layout == CLAMP:
        require(model == "ad" and len(bytes.fromhex(sel["cmp"]))==32 and sel["cmp"] != info["m3_hashes"]["cmp"]
                and sel["row_hashes"][0] == info["m3_hashes"]["ref"], "wrong reference comparison")
    else:
        require(sel["cmp"] is None, "unexpected comparison")
    parent = ctx.donor(pid,info,s,layout,arm)
    reuse = parent is not None and not witness
    require(row.get("reused_from") == (parent["key"] if reuse else None)
            and (not reuse or row["seconds"] == 0.), "wrong replay")
    if parent:
        require(same(row,parent), "native baseline differs")
        if layout.endswith("x24"):
            require(sel["row_hashes"] == parent["selection"]["row_hashes"], "short baseline drift")
        else:
            require(sel["row_hashes"][2] == parent["selection"]["raw_sha"], "full baseline drift")


def effects(m):
    out = {}
    for tag,prefix in (("natural",""), ("angle","angle_")):
        t,c = prefix+"target",prefix+"sibling"
        put = m["N"][t]-m["N"][c]
        take = m["V"][c]-m["V"][t]
        out[tag] = dict(insert=put,remove=take,local=(put+take)/2,common=(put-take)/2)
    return out


def cross(values):
    """Changes on deleting query periphery at each reference length, and adding full R."""
    ss,sf,fs,ff = (values[k] for k in CROSS)
    out = dict(short_Q_at64=ss-sf,short_Q_at576=fs-ff,full_R_at24=fs-ss,full_R_at576=ff-sf,
               interaction=(fs-ff)-(ss-sf),short_both=ss-ff)
    if CLAMP in values:
        out["add_comparison"] = values[CLAMP]-ff
    return out


def check_pair(ctx,pid,table,witness):
    data = ctx.prepare(pid)
    _,info,_ = data
    require(set(table)==keys(ctx.model,pid,info["common"]), "incomplete M4 factorial")
    r_hash,q_hash = {},{}
    n = info["common"]
    lines = {}
    for layout in layouts(ctx.model):
        block = {s:{a:table["transport",ctx.model,pid,s,layout,a] for a in (EDITS if n else ("base",))}
                 for s in SIDES}
        for s,arms in block.items():
            base = arms["base"]["selection"]
            for arm,row in arms.items():
                check_row(ctx,tuple(row["key"]),row,data,witness)
                sel = row["selection"]
                r,_,q,_ = sel["row_hashes"]
                i,j = layout.split("x")
                require(r_hash.setdefault(i,r)==r and q_hash.setdefault((j,s,arm),q)==q
                        and r_hash.setdefault("cmp-"+i,sel["cmp"]) == sel["cmp"]
                        and (base["embeds"] != sel["embeds"]) == bool(sel["changed"])
                        and (base["row_hashes"][2] != q) == bool(sel["changed"]), "factorial row leakage")
                prior = ctx.prior[pid,s,arm]["selection"] if arm == "base" or info["cells"] == n else None
                if prior and j=="576":
                    require(q == prior["raw_sha"], "full query M3 mismatch")
                if i=="576" and ctx.model=="qwen":
                    require(r == info["m3_hashes"]["ref"], "full R mismatch")
        def values(fn):
            return {s:{a:fn(v) for a,v in d.items()} for s,d in block.items()}
        m = values(lambda x:x["margin"])
        u,v = m["N"]["base"],m["V"]["base"]
        lines[layout] = dict(margins=m,D=v-u,C=(v+u)/2, effects=effects(m) if n else {},
                             first=values(lambda x:binary_reading(x["answer"],"first-token")),
                             library=values(lambda x:{YES:"Yes",NO:"No"}.get(x["answer"]["library_token"])),
                             ties=values(lambda x:x["answer"]["bf16_tie"]))
    result = dict(pair_id=pid, **info, layouts=lines,
                  baseline={k:cross({l:v[k] for l,v in lines.items()}) for k in ("D","C")})
    if n:
        result["contrasts"] = {name:{k:cross({l:v["effects"][name][k] for l,v in lines.items()})
                               for k in ("insert","remove","local","common")} for name in ("natural","angle")}
    return result


def flips(rows, side, c, t):
    return dict(Counter(f"{v['first'][side][c] or 'invalid'}->{v['first'][side][t] or 'invalid'}" for v in rows))


def summarize(items, model):
    active = [r for r in items if r["common"]]
    out = dict(n=len(items),eligible=len(active),no_intersection=len(items)-len(active),
               no_m3=sum(not r["cells"] for r in items),intersecting_cells=sum(len(r["common"]) for r in active),
               layouts={},contrasts={})
    def agg(data, get):
        return {k:desc([get(v)[k] for v in data]) for k in get(data[0])} if data else {}
    out["baseline"] = {k:agg(items,lambda r:r["baseline"][k]) for k in ("D","C")}
    out["baseline_active"] = {k:agg(active,lambda r:r["baseline"][k]) for k in ("D","C")}
    for layout in layouts(model):
        rows = [r["layouts"][layout] for r in active]
        block = out["layouts"][layout] = {}
        for name,prefix in (("natural",""),("angle","angle_")):
            t,c = prefix+"target",prefix+"sibling"
            block[name] = agg(rows,lambda r:r["effects"][name])
            block[name]["both_positive"] = sum(min(r["effects"][name][k] for k in ("insert","remove"))>0
                                                for r in rows)
            for s in SIDES:
                block[name][s] = dict(sibling_target=flips(rows,s,c,t),base_target=flips(rows,s,"base",t),
                                      base_sibling=flips(rows,s,"base",c),
                                      distance_to_zero=desc([abs(r["margins"][s]["base"]) for r in rows]))
    for name in ("natural","angle"):
        out["contrasts"][name] = {k:agg(active,lambda r:r["contrasts"][name][k]) for k in
                                  ("insert","remove","local","common")}
    out["angle_abs_gap"] = {k:desc([abs(t-c) for r in active for d in r["doses"].values() for t,c in
                              zip(d["angle_target"][k],d["angle_sibling"][k],strict=True)])
                             for k in ("angle_rad","norm_l2","delta_rms")}
    return out


def audit(ctx,shards,output):
    files, groups, lines, seen = {},defaultdict(list),[],set()
    n = reused = ties = changes = 0
    invalid = Counter({k:0 for k in READINGS})
    for folder in map(lambda p:p.resolve(),shards):
        path = folder/"answers/transport.jsonl"
        split = folder/"pairs.json"
        ids = json.loads(split.read_bytes())
        require(ids and len(set(ids)) == len(ids) and set(ids) <= set(ctx.ids)-seen, "shard overlap")
        seen.update(ids)
        table = {p:{} for p in ids}
        files[str(path)],files[str(split)] = digest(path),digest(split)
        with path.open() as f:
            for line in f:
                row = json.loads(line)
                key = tuple(row["key"])
                require(key[2] in table and key not in table[key[2]], "duplicate or foreign row")
                table[key[2]][key] = row
                n += 1
                reused += "reused_from" in row
                a = row["answer"]
                ties += a["bf16_tie"]
                changes += a["first_token"] != a["library_token"]
                for k in READINGS:
                    invalid[k] += binary_reading(a,k) is None
        for pid in ids:
            item = check_pair(ctx,pid,table[pid],pid == ids[0])
            lines.append(item)
            for k in ("all",item["batch"],item["area"],item["tag"]):
                groups[k].append(item)
    require(seen == set(ctx.ids), "incomplete cohort")
    target = output/"summary"/f"transport-{ctx.model}-pairs.json"
    write_json(target,sorted(lines,key=lambda r:r["pair_id"]))
    write_json(output/"summary"/f"transport-{ctx.model}.json",dict(
        model=ctx.model,pairs=len(lines),rows=n,reused=reused,bf16_ties=ties,library_changes=changes,
        invalid=dict(invalid),source=ctx.provenance,files=files,audit_sha256=digest(__file__),
        pairs_sha256=digest(target),witness_pairs=len(shards),groups={k:summarize(v,ctx.model) for k,v in groups.items()}))
    print(ctx.model,"verified",len(lines),"pairs",n,"rows")
