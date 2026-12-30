"""M4, within-model binary transport. Both carriers use V's physical H24 cells.

The diagnostic uses a mask and the other item. Never score a mixture as an
original image. Positions always refer to the uncompressed model template.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from .cohort import view_key
from .config import EXP, digest, run_dir
from .images import load
from .inc_equalpatch import WIDTH, REAL, require
from .inc_equalpatch_check import geometry
from .inc_native import assemble, identity
from .main_table import answer_record, grid
from .records import Store
from .runlog import Ledger, stage, tensor_digest
from .signals import pool_reference, topk_stable

M3 = {"ad": "09a6391309ab527f2c1687f95a3f3ed0922af348daa9a9c4a9741748df9ff49d",
      "qwen": "25cf0ba73deba314c0b46b5eb8c6aca782f9883f7120b3af8043df3f59874bb3"}
A2 = "0c5b881bb85ff1b489f4169245b9618b0dadcdbafef5b93343545db88f43eed9"
R8 = "d323b89052e28cef58ddf12050742cd16fe2aa8882ff3b40fb0c1c1f0c7e3fcf"
SIDES = {"N": "normal", "V": "visible"}
EDITS = (*REAL, "angle_target", "angle_sibling")
CROSS = ("64x24", "64x576", "576x24", "576x576")
CLAMP = "676x676-R1"
SCORES = ("scores", "answer", "margin")


def read(path, sha):
    require(digest(path) == sha, f"parent hash mismatch {path}")
    return json.loads(path.read_bytes())


def records(path, sha):
    require(digest(path) == sha, f"shard hash mismatch {path}")
    with Path(path).open() as f:
        for line in f:
            yield json.loads(line)


def intersection(cells, selected):
    for arr in (cells, selected):
        require(arr == sorted(set(arr)) and all(type(i) is int and 0 <= i < 576 for i in arr),
                "wrong physical grid")
    require(len(selected) == 24, "wrong H24 length")
    return sorted(set(cells) & set(selected))


def layouts(model):
    return (*CROSS, CLAMP) if model == "ad" else CROSS


def keys(model, pid, common):
    return {("transport", model, pid, side, layout, arm) for side in SIDES for layout in layouts(model)
            for arm in (EDITS if common else ("base",))}


def restrict(data, pid, side, cells, common, parent):
    """Rebuild the audited M3 rotations before slicing, including BF16 rounding."""
    require(common == sorted(set(common)) and set(common) <= set(cells), "foreign intersection")
    actual, dose = geometry(data, pid, side, cells)
    take = [cells.index(c) for c in common]
    edits, measured = {}, {}
    for arm in EDITS:
        require([tensor_digest(v) for v in actual[arm]] == parent[arm]["selection"]["cell_sha"],
                "M3 endpoint or rounding differs")
        edits[arm] = actual[arm][take]
        measured[arm] = {k: [v[i] for i in take] for k, v in dose["arms"][arm].items()}
    return edits, measured


class Inputs:
    def __init__(self, source, m3, model, pairs):
        self.source, self.model = source, model
        self.ids = json.loads(pairs.read_bytes())
        require(isinstance(self.ids, list) and self.ids and len(set(self.ids)) == len(self.ids), "pair IDs")
        root = m3.parents[1]
        audit = read(m3/f"equalpatch-{model}.json", M3[model])
        meta = audit["source"]
        require(audit["model"] == model and meta["source"] == str(source) and audit["pairs"] == 180,
                "wrong discovery pool or model")
        old = read(m3/f"equalpatch-{model}-pairs.json", audit["pairs_sha256"])
        self.past = {r["pair_id"]:r for r in old}
        self.data = source/"data"
        manifest = self.data/"MANIFEST.sha256"
        require(digest(manifest) == meta["manifest"], "wrong P manifest")
        self.sha = dict(line.split("  ", 1)[::-1] for line in manifest.read_text().splitlines())
        self.groups = read(self.data/"manifest.json", self.sha["manifest.json"])["cohorts"]
        self.pairs = {p["pair_id"]:p for p in records(self.data/"pairs.jsonl", self.sha["pairs.jsonl"])}
        for file in ("items.jsonl", "supports.jsonl"):
            self.sha.update({r["image"]: r["image_sha256"] for r in records(self.data/file, self.sha[file])})
        self.questions = {q["view_id"]:q for q in records(self.data/"questions.jsonl", self.sha["questions.jsonl"])
                          if q["kind"] == "binary"}
        require(len(self.pairs) == len(self.past) == 180 and self.past.keys() == self.pairs.keys()
                and set(self.ids) <= self.pairs.keys() and len(self.questions) == 360, "P identities")
        self.prior, self.endpoints, self.baselines = {}, {}, {}
        for name, sha in audit["files"].items():
            path = Path(name)
            if path.name == "equalpatch.jsonl":
                for r in records(path, sha):
                    _, host, pid, s, arm = r["key"]
                    if pid in self.ids and arm in EDITS:
                        require(host == model and r["status"] == "passed" and r["pair_id"] == pid
                                and r["provenance"] == meta and (pid,s,arm) not in self.prior, "foreign M3")
                        self.prior[pid,s,arm] = r
            elif path.suffix == ".bf16":
                require(path.stem not in self.endpoints, "duplicate endpoint")
                self.endpoints[path.stem] = (path, sha)
        for layout, name, sha, arm in (("64x24","a2full",A2,"late24.avg64"), ("576x24","prefix",R8,"F")):
            review = read(root/"summary"/name/"audit.json", sha)
            for loc, entry in review["shards"].items():
                if name == "a2full" and "/native03/a2-" not in loc:
                    continue
                path = Path(loc) if name == "a2full" else Path(loc)/"answers/prefix.jsonl"
                for r in records(path, entry["sha256" if name=="a2full" else "answers"]):
                    if r["arm"] == arm and r["kind"] == "binary" and r["pair_id"] in self.ids:
                        k = (r["pair_id"], layout, r["view_id"])
                        require(k not in self.baselines and r["support"]=="R1" and r["status"]=="passed",
                                "wrong native baseline")
                        self.baselines[k] = r
        self.provenance = dict(schema="M4.1", source=str(source), manifest=meta["manifest"], support="R1",
                               m3=str(m3), audit=M3[model], a2=A2, r8=R8, model=model,
                               files={f: digest(EXP/f) for f in ("pilot.json", "e002/lm.py", "e002/inc_native.py",
                                     "e002/inc_equalpatch.py", "e002/inc_equalpatch_check.py", "e002/signals.py",
                                     "e002/main_table.py")}, driver=digest(__file__))

    def prepare(self, pid):
        pair, past = self.pairs[pid], self.past[pid]
        views = {s: pair[k]["view_id"] for s,k in SIDES.items()}
        qs = {s:self.questions[v] for s,v in views.items()}
        require(qs["N"]["body"] == qs["V"]["body"] and all(q["pair_id"] == pid and q["role"] == SIDES[s]
                for s,q in qs.items()), "receiver prompt")
        support = pair["support"]["R1"]
        cache = self.baselines[pid,"64x24",views["V"]]["selection"]
        path = self.source/"features/qwen"/(view_key(views["V"])+".pt")
        require(str(path) == cache["source"] and digest(path) == cache["source_hash"], "V cache SHA")
        f = torch.load(path, map_location="cpu", weights_only=True)
        dev = f["dev"][list(f["taps"]).index(24)]
        h24 = sorted(topk_stable(dev, 24))
        require(dev.shape == (576,) and torch.isfinite(dev).all() and f["view_id"] == views["V"]
                and f["support_view_id"] == support and f["support"] == "R1"
                and h24 == cache["query_cells"] == self.baselines[pid,"576x24",views["V"]]["selection"]["query_cells"],
                "H24 must be V's real raster positions")
        cells = past["cells"]
        common = intersection(cells, h24)
        batch = next((b for b in ("deep_1","deep_2","pilot") if pid in self.groups[b]), "remaining")
        require(past["deep"] == batch.startswith("deep"), "wrong batch")
        info = dict(views=views, support=support, h24=h24, cache=cache["source_hash"], cells=cells,
                    common=common, batch=batch, area=past["area"], product=past["product"], tag=past["tag"],
                    m3_hashes=self.prior[pid,"N","base"]["selection"]["hashes"], archives={}, doses={})
        edits = {}
        for s in SIDES:
            prior = {a:self.prior[pid,s,a] for a in (EDITS if cells else ("base",))}
            require(all(r["selection"]["hashes"] == info["m3_hashes"] and r["selection"]["cells"] == cells
                        and r["question_id"] == qs[s]["question_id"] for r in prior.values()), "M3 recipient")
            if cells:
                ep, sha = self.endpoints[pid+"-"+s]
                require(digest(ep) == sha and all(r["selection"]["replay_sha"] == sha for r in prior.values()),
                        "M3 BF16 archive mismatch")
                data = torch.frombuffer(bytearray(ep.read_bytes()),dtype=torch.bfloat16).reshape(3,len(cells),WIDTH)
                edits[s], info["doses"][s] = restrict(data,pid,s,cells,common,prior)
                info["archives"][s] = sha
        return qs, info, edits

    def donor(self, pid, info, s, layout, arm):
        if self.model == "qwen":
            if layout == "576x576" and (arm == "base" or info["common"] == info["cells"]):
                return self.prior[pid,s,arm]
            if layout in ("64x24","576x24") and arm == "base" and s == "V":
                return self.baselines[pid,layout,info["views"][s]]
        return None


def rows(ref, z, cmp, h24, layout):
    """Anchor pooling at 3x3 bin origins. R1 self-comparison goes in both AD slots."""
    assert layout in (*CROSS, CLAMP)
    full = torch.arange(576, device=z.device)
    if layout == CLAMP:
        require(len(cmp) == 100, "missing R1 comparison")
        c = torch.arange(676, device=z.device)
        return torch.cat((ref,cmp)), c, torch.cat((z,cmp)), c, {}
    r, ri = pool_reference(ref,(24,24),8,8) if layout.startswith("64x") else (ref,full)
    qi = torch.tensor(h24,device=z.device) if layout.endswith("x24") else full
    return r,ri,z[qi],qi,{}


def edit(base, common, values, arm):
    if not common:
        require(arm == "base", "empty intersection cannot be edited")
        return base, []
    require(torch.equal(base[common].cpu(), values["base"]), "wrong physical receiver")
    x = base.clone()
    x[common] = values[arm].to(x.device)
    changed = (x != base).any(-1).nonzero().flatten().tolist()
    require(set(changed) <= set(common), "edit leaked")
    return x, changed


def result(lm, pack, q, ledger):
    r = answer_record(lm,pack,q,{},"base","R1")
    ledger.add(generations=1, generated_tokens=r["answer"]["steps"], prefill_tokens=r["input"]["length"])
    r["answer"]["top"] = list(r["answer"]["top"])
    return r


def same(r, parent):
    return all(r[k] == parent[k] for k in (*SCORES,"input","body_sha256","question_id"))


@torch.no_grad()
def run_pair(ctx, pid, host, data, ledger, store, prior, witness):
    qs, info, edits = data
    lm, device, hashes = host.lm, host.device, info["m3_hashes"]
    def pixels(v):
        path = "originals/"+v
        require(digest(ctx.data/path) == ctx.sha[path], "image SHA")
        return load(ctx.data/path, device)
    px, thw = pixels(info["support"])
    if ctx.model == "ad":
        feats = {s: host.pair(px,pixels(v)[0],taps=(32,)) for s,v in info["views"].items()}
        r = {s:torch.cat((v["ref"]["z"],v["cmp_ref"])) for s,v in feats.items()}
        fullref, cmp, oldcmp = r["N"], feats["N"]["cmp_ref"], feats["N"]["cmp_qry"]
        require(torch.equal(fullref,r["V"]) and not torch.equal(cmp,oldcmp), "AD comparison")
        z = {s:v["qry"]["z"] for s,v in feats.items()}
        ledger.add(vision_passes=4,comparison_encodes=2,comparison_aggregates=2)
    else:
        fullref = host.features(px,thw,taps=())["z"]
        cmp = oldcmp = fullref[:0]
        z = {s:host.features(*pixels(v),taps=(32,))["z"] for s,v in info["views"].items()}
        ledger.add(vision_passes=3)
    n = len(fullref)
    ids = lm.ids_for(lm.template(qs["N"]["body"]),[n,n])
    pos = lm.positions(ids,grid(device))
    require(all(tensor_digest(v) == hashes[k] for k,v in (("ref",fullref),("cmp",oldcmp),("ids",ids),("pos",pos)))
            and all(tensor_digest(z[s]) == hashes["z"][s] for s in SIDES), "M3 full baseline drift")
    proof = {}
    for s,q in qs.items():
        if witness and ctx.model == "ad":
            pack = lm.assemble(ids,pos,[fullref,torch.cat((z[s],oldcmp))],prompt=q["body"])
            replay = result(lm,pack,q,ledger)
            require(same(replay,ctx.prior[pid,s,"base"]), "AD M3 clamped witness")
            proof[s] = {k:replay[k] for k in SCORES}
            ledger.add(witnesses=1)
        for arm in EDITS if info["common"] else ("base",):
            x,changed = edit(z[s],info["common"],edits.get(s),arm)
            for layout in layouts(ctx.model):
                key = ("transport",ctx.model,pid,s,layout,arm)
                inp = rows(fullref[:576],x,cmp,info["h24"],layout)
                pack = assemble(host,q,ids,pos,inp)
                sel = dict(side=s, layout=layout, arm=arm, changed=changed, info=info,
                           ref_idx=inp[1].tolist(), query_idx=inp[3].tolist(), row_hashes=identity(inp),
                           pos=tensor_digest(pack.pos), embeds=tensor_digest(pack.embeds),
                           cell_sha=[tensor_digest(v) for v in x[info["common"]]],
                           cmp=tensor_digest(cmp) if layout == CLAMP else None)
                donor = ctx.donor(pid,info,s,layout,arm)
                if donor and layout.endswith("x24"):
                    a = donor["selection"]
                    require(a["row_hashes"] == sel["row_hashes"] and a["pos_sha256"] == sel["pos"]
                            and hashes["ids"] == a["template_sha256"], "Qwen H24 baseline drift")
                elif donor:
                    require(tensor_digest(x) == donor["selection"]["raw_sha"], "Qwen M3 raw drift")
                if key in prior:
                    require(prior[key]["selection"] == sel and prior[key]["witness"] == witness, "partial run changed")
                    continue
                if donor and not witness:
                    row = {k:v for k,v in donor.items() if k not in ("key","status","provenance","arm",
                           "selection","intervention","fingerprint","reused_from")}
                    row.update(seconds=0.,reused_from=donor["key"],variant="base")
                    ledger.add(reused=1)
                else:
                    row = result(lm,pack,q,ledger)
                    if witness and layout == "576x576" and arm == "base" and ctx.model == "qwen":
                        proof[s] = {k:row[k] for k in SCORES}
                    if donor:
                        require(same(row,donor), "Qwen baseline witness")
                        ledger.add(witnesses=1)
                for k in ("truth_letter","truth_semantic"):
                    row.pop(k,None)
                row.update(selection=sel,test="transport",model=ctx.model,provenance=ctx.provenance,witness=witness)
                if witness and layout == "576x576" and arm == "base":
                    row["m3_witness"] = proof[s]
                store.put(key,row)
                ledger.add(records=1)
    ledger.add(pairs=1)


def execute(ctx, output):
    ledger = Ledger("inc-transport:"+ctx.model,run=output)
    with stage(ledger):
        store = Store(output/"answers/transport.jsonl")
        prior = {tuple(r["key"]):r for r in store.all()}
        allowed = set().union(*(keys(ctx.model,p,[1]) for p in ctx.ids))
        require(prior.keys() <= allowed and all(r["provenance"] == ctx.provenance and r["status"] == "passed"
                for r in prior.values()), "foreign partial run")
        host = None
        for pid in ctx.ids:
            data = ctx.prepare(pid)
            needed = keys(ctx.model,pid,data[1]["common"])
            if needed <= store.keys:
                continue
            if host is None:
                if ctx.model == "ad":
                    from .adcopilot import ADHost
                    host = ADHost()
                else:
                    from .qwen import QwenHost
                    host = QwenHost()
            run_pair(ctx,pid,host,data,ledger,store,prior,pid == ctx.ids[0])
        ledger.notes(provenance=ctx.provenance,witness=ctx.ids[0],previous=len(prior))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("source","m3","pairs"):
        parser.add_argument("--"+name,type=Path,required=True)
    parser.add_argument("--model",choices=tuple(M3),required=True)
    parser.add_argument("--audit",action="store_true")
    parser.add_argument("--shards",type=Path,nargs="+")
    args = parser.parse_args()
    output,source,m3 = run_dir(),args.source.resolve(),args.m3.resolve()
    for p in (output,output/"summary",output/"answers/transport.jsonl",output/"logs/timing.jsonl"):
        require(not any(p.resolve().is_relative_to(base) for base in (source,m3.parent,m3.parents[1]/"work/equal01")),
                "read-only parent")
    ctx = Inputs(source,m3,args.model,args.pairs)
    if args.audit:
        from .inc_transport_check import audit
        audit(ctx,args.shards or [output],output)
    else:
        require(not args.shards and args.pairs.resolve() == output/"pairs.json", "wrong dispatch shard")
        execute(ctx,output)


if __name__ == "__main__":
    main()
