"""H2. Apply a fixed quadrant preference within each query attention slot.

A single support provides the accepted local/global top-four quadrant proposals.
Only the image's own proposals are used, including when it has no location question.
The original causal SDPA output receives an FP32 difference on post-image rows.
"""
import argparse
import csv
from contextlib import contextmanager
import json
from pathlib import Path

import torch

from . import inc_native as native, inc_routes, lm as engine
from .cohort import Sample, view_key
from .config import EXP, VISION_END, digest, hkey, run_dir
from .images import load
from .inc_cheapgeo import ORDER, plurality
from .inc_focus import LAYERS, require
from .inc_place import QUADS, quadrant
from .inc_relay import selected
from .main_table import answer_record, asked_questions, grid
from .records import Store
from .runlog import Ledger, progress, stage, tensor_digest, write_json
from .signals import topk_stable

ARMS = ("base", "vote", "top", "blind", "opposite", "shuffle")
BASE = "late24.avg64"
MANIFEST = "b6bcb14f8cca54be59ebecdb64ce914bf377cbe2de8ae68b2a25d7ad5f10283e"
LOCKS = {
    "x1": "7ade7f4147b03966901de63c6ae8f2ca598b74b3767ed350f416190d08e394c4",
    "x2": "4c5a1dffa9db1458ff039b1f27fb9a23d2e0d2cc246ace2d5a343c5c669cc2c6",
    "x3": "b42e0a4d6b60b814f8c32244dde647df84cbb092dd6b87366065b8dd8c44aa4b",
    "direct": "a10a15ef370b87634fb7773a8a0eea8fe63734122aaeb196b20d86698d1503a9",
    "direct2": "77d9dc6f4a2994d182ddc71a978a776fd817664e7d9abc79a5f952d8afe13ce1",
    "g7direct1": "0d05310a61d7a22961535eac045d4d82d7efefec93cdf68a32b4502919772b30",
    "g7direct2": "74b702cec7023cfa211d4ef091f5a4d73a8053558ef7626e729e0a128b81282f",
}
FILES = ["pilot.json"] + ["e002/"+name+".py" for name in (
    "inc_type_focus", "inc_native", "inc_routes", "inc_place", "inc_cheapgeo", "inc_focus",
    "inc_relay", "cohort", "config", "extract", "lm", "main_table", "qwen", "questions",
    "signals", "images", "records", "runlog")]


def arguments(check=False):
    p = argparse.ArgumentParser(description=__doc__)
    for field in ("source", "cache"):
        p.add_argument("--"+field, type=Path, required=True)
    p.add_argument("--support", choices=("R1","R2"), required=True)
    p.add_argument("--shift", action="store_true")
    if check:
        p.add_argument("--runs", type=Path, nargs="+", required=True)
        p.add_argument("--output", type=Path, required=True)
    else:
        p.add_argument("--pairs", type=Path, required=True)
    return p.parse_args()


def variant(args):
    return "shift" if args.shift else ("base" if args.support == "R1" else "r2")


def metadata(sample, args, pairfile):
    cache = args.cache.resolve(strict=True)
    require(sample.manifest_sha256 == MANIFEST and len(sample.pairs) == 360
            and cache == sample.run.parent/"cache", "expected X cohort and cache")
    return dict(schema="e002/type-focus-v1", source=str(sample.run), manifest=MANIFEST,
                cache=str(cache), pairs_sha=digest(pairfile), support=args.support, variant=variant(args),
                arms=list(ARMS), route=BASE, order=list(ORDER), layers=list(LAYERS), factor=4,
                files={k:digest(EXP/k) for k in FILES}, locks=LOCKS)


def audit(sample, name):
    path = sample.run.parent/"summary"/name/"audit.json"
    require(digest(path) == LOCKS[name], "unrecognized evidence "+name)
    a = json.loads(path.read_bytes())
    require(a["manifest"] == sample.manifest_sha256 == MANIFEST and a["source"] == str(sample.run),
            "evidence belongs to a different cohort")
    return a


def proposals(sample, support):
    """Recompute plurality from the four per-image decisions, never a location answer."""
    values = {i["view_id"]: {} for p in sample.pairs for _,i in sample.sides(p)}
    pairs = {p["pair_id"]:p for p in sample.pairs}
    names = ("direct","g7direct1") if support == "R1" else ("direct2","g7direct2")
    suffix = "" if support == "R1" else ".r2"
    arms = {"qwen."+s+".4"+suffix:s for s in ORDER}
    for name in names:
        a = audit(sample, name)
        path = sample.run.parent/"summary"/name/"cases.csv"
        require(a["support"] == support and digest(path) == a["tables"]["cases.csv"], "geometry hash")
        with path.open() as stream:
            for row in csv.DictReader(stream):
                signal = arms.get(row["arm"])
                if signal is None:
                    continue
                pair = pairs[row["pair_id"]]
                for side, field in (("normal","n_loc"),("visible","v_loc")):
                    g = values[pair[side]["view_id"]]
                    require(signal not in g and row[field] in QUADS, "duplicate or invalid proposal")
                    g[signal] = row[field]
    require(len(values)==720 and all(set(g)==set(ORDER) for g in values.values()), "incomplete proposals")
    return {view:[g[s] for s in ORDER] for view,g in values.items()}


def originals(sample, args, qids):
    # No R2 shifted-menu baseline was measured. Use R2 visual hashes and
    # actually generate all six arms in that combination.
    name = "x2" if args.support=="R2" else ("x3" if args.shift else "x1")
    tag = "r2" if name=="x2" else variant(args)
    found = {}
    for filename, info in audit(sample,name)["shards"].items():
        path = Path(filename)
        require(path.resolve() == path and path.parents[3] == sample.run.parent/"work"
                and digest(path)==info["sha256"], "parent shard changed")
        with path.open() as f:
            for line, raw in enumerate(f,1):
                row = json.loads(raw)
                qid = row["question_id"]
                if qid not in qids or row["key"] != [BASE,tag,qid]:
                    continue
                require(qid not in found and row["arm"]==BASE and row["variant"]==tag
                        and row["status"]=="passed" and row["support"]==args.support
                        and row["kind"]=="type" and row["answer"]["decode_ok"], "parent answer mismatch")
                found[qid] = row, dict(path=filename, line=line, sha256=info["sha256"],
                                       key=row["key"], fingerprint=row["fingerprint"])
    require(found.keys()==set(qids), "missing parent rows")
    return found


def plan(ranked, votes, seed):
    require(len(ranked)==len(set(ranked))==24 and min(ranked)>=0 and max(ranked)<576, "H24 rows")
    cells = sorted(ranked)
    winner = plurality(votes)
    vote = [i for i,c in enumerate(cells) if quadrant(c)==winner]
    opposite = [i for i,c in enumerate(cells) if quadrant(c)==QUADS[QUADS.index(winner)^3]]
    blind = sorted(cells,key=lambda c:hkey(42,"H2",[seed,str(c)]))[:len(vote)]
    indices = dict(base=[], vote=vote, opposite=opposite, shuffle=vote,
                   top=sorted(cells.index(c) for c in ranked[:len(vote)]),
                   blind=sorted(cells.index(c) for c in blind))
    return dict(votes=votes, quadrant=winner, ranked=ranked, indices=indices)


def weights(query, keys, scale, start):
    """Aligned suffix rows attend through their own index inclusive."""
    logits = torch.bmm(query[:,start:].float(),keys.float().transpose(1,2))*scale
    causal = torch.ones_like(logits[0],dtype=torch.bool).triu(start+1)
    prob = logits.masked_fill(causal, -torch.inf).softmax(-1)
    return prob[:,:,81:105], prob.masked_fill(~causal,0).amax()


def move(stock, indices, shuffle):
    if len(indices) in (0,24):
        return stock, stock
    proposal = stock.clone()
    proposal[...,indices] *= 4
    proposal *= stock.sum(-1,keepdim=True)/proposal.sum(-1,keepdim=True).clamp_min(1e-30)
    if not shuffle:
        return proposal, proposal
    order = stock.argsort(dim=-1,stable=True)
    donor = order.unflatten(-1,(6,4)).roll(1,-1).flatten(-2)
    return torch.empty_like(stock).scatter_(-1,order,proposal.gather(-1,donor)), proposal


def correction(query, keys, values, out, scale, layer, indices, shuffle):
    stock, leak = weights(query, keys, scale, 105)
    target, proposal = move(stock, indices, shuffle)
    delta = target-stock
    before = out[105:]
    diff = torch.bmm(delta,values[:,81:105].float()).transpose(0,1)
    after = (before.float()+diff).to(before.dtype)
    changed = (after!=before).any(-1)
    mass = stock.sum(-1)
    l1 = delta.abs().sum(-1)
    multiset = ((target.sort().values-proposal.sort().values).abs().amax()
                if shuffle else stock.new_zeros(()))
    # Retain all-row summary checks plus a rotating row/head witness per layer.
    h = (layer*5)%stock.size(0)
    t = (layer*11)%stock.size(1)
    stats = torch.stack((mass.mean(),(l1/mass.clamp_min(1e-30)).mean(),l1.mean()/2,
                         delta[...,indices].sum(-1).mean(),delta.sum(-1).abs().amax(),multiset,leak,
                         (after.float()-before.float()).abs().amax(),changed.float().sum(),
                         changed.any(1).float().sum(),changed[-1].float().sum())).tolist()
    log = dict(zip(("mass","conditional_l1","moved","selected_gain","mass_error","multiset_error",
                    "leak","gap","changed_heads_rows","changed_rows","changed_pred_heads"),stats))
    require(log["mass_error"]<1e-6 and log["multiset_error"]==log["leak"]==0
            and torch.isfinite(after).all(), "invalid attention intervention")
    log.update(layer=layer, rows=stock.size(1), witness=[h,t], stock=stock[h,t].tolist(),
               target=target[h,t].tolist(), initial=tensor_digest(stock) if layer==15 else None)
    return after, log


@contextmanager
def intervene(pack, arm, indices):
    require(pack.query_rows.tolist()==list(range(81,105)) and pack.pred_row==pack.embeds.size(1)-1
            and int(pack.input_ids[0,1169])==VISION_END, "unexpected packed layout")
    table, name = engine.ALL_ATTENTION_FUNCTIONS, engine.ATTENTION_NAME
    original = table[name]
    require(original is engine._attention and engine._REQUEST is None, "inherited hook")
    trace = []

    def attention(module, query, key, value, attention_mask=None, dropout=0., scaling=None, is_causal=None, **kwargs):
        out, extra = original(module,query,key,value,attention_mask,dropout,scaling,is_causal,**kwargs)
        layer = module.layer_idx+1
        if query.shape[2]==1 or layer not in LAYERS:
            return out, extra
        require(query.shape==(1,28,pack.pred_row+1,128) and key.shape==value.shape
                and key.size(2)==query.size(2) and attention_mask is None and is_causal is not False
                and not dropout and scaling is not None and layer==LAYERS[len(trace)]
                and query.dtype==key.dtype==value.dtype==out.dtype==torch.bfloat16, "prefill mismatch")
        keys,vals = [engine.repeat_kv(z,module.num_key_value_groups)[0] for z in (key,value)]
        after, proof = correction(query[0],keys,vals,out[0],scaling,layer,indices,arm=="shuffle")
        result = out.clone()
        result[0,105:] = after
        trace.append(proof)
        return result, extra

    table[name] = attention
    try:
        yield trace
        require([z["layer"] for z in trace]==list(LAYERS), "incomplete intervention")
    finally:
        table[name] = original


def feature(cache, support, item):
    name = "features" if support=="R1" else "features-r2"
    path = cache/name/"qwen"/(view_key(item["view_id"])+".pt")
    require(path.resolve(strict=True)==path and path.is_relative_to(cache), "read-only cache required")
    return path


def extra_macs(length):
    # Per post-image row: FP32 QK on the full prefix matrix and delta V on 24 cells.
    return len(LAYERS)*28*128*(length-105)*(length+24)


@torch.no_grad()
def run(args):
    from .qwen import QwenHost
    root = run_dir()
    sample = Sample(args.source.resolve(strict=True))
    require(root.parents[1]==sample.run.parent/"work" and args.pairs.resolve()==root/"pairs.json", "private shard")
    pairs = selected(sample,args.pairs)
    meta = metadata(sample,args,args.pairs)
    path = root/"provenance/type_focus.json"
    require(not path.exists() or json.loads(path.read_bytes())==meta, "metadata changed")
    write_json(path,meta)
    fp = digest(path)
    sup,tag = args.support,variant(args)
    qids = {q["question_id"] for pair in pairs for q in sample.by_pair[pair["pair_id"]] if q["kind"]=="type"}
    require(len(qids)==2*len(pairs), "type coverage")
    store = Store(root/"answers/type_focus.jsonl")
    expected = {(arm,tag,qid) for arm in ARMS for qid in qids}
    for row in store.all():
        require(row["status"]=="passed" and row["fingerprint"]==fp and tuple(row["key"]) in expected, "stale row")
    ledger = Ledger("inc-type-focus",run=root,extra=dict(fingerprint=fp))
    with stage(ledger,pairs=len(pairs),previous=len(store.keys)):
        votes = proposals(sample,sup)
        old = originals(sample,args,qids)
        host = QwenHost()
        lm = host.lm
        require(lm.n_layers==28 and not torch.backends.cuda.matmul.allow_tf32, "pinned Qwen and FP32 required")
        for i,pair in enumerate(pairs):
            rid = pair["support"][sup]
            ref = host.features(*load(sample.support_image(rid),host.device))
            ledger.add(ref_vision=1)
            for _,item in sample.sides(pair):
                q, = [z for z in asked_questions(sample,item,"shift" if args.shift else "base") if z["kind"]=="type"]
                qid = q["question_id"]
                prior,locator = old[qid]
                cachefile = feature(args.cache.resolve(),sup,item)
                require(str(cachefile)==prior["selection"]["source"]
                        and digest(cachefile)==prior["selection"]["source_hash"], "cache mismatch")
                x,actual = native.load_query(host,sample,item,sup,ref,rid,ledger,args.cache.resolve())
                require(actual==cachefile, "unexpected cache")
                inp = inc_routes.route(BASE,x,ref["z"],item["resized_sha256"])
                full = lm.ids_for(lm.template(q["body"]),[576,576])
                packed = native.assemble(host,q,full,lm.positions(full,grid(host.device)),inp)
                sel = dict(inp[-1],row_hashes=native.identity(inp),support=sup,support_view_id=rid,
                           source=str(actual),source_hash=digest(actual),template_sha256=tensor_digest(full),
                           pos_sha256=tensor_digest(packed.pos))
                matched = prior["variant"]==tag
                for k in ("query_cells","ref_anchors","support","support_view_id","row_hashes",
                          "source","source_hash","template_sha256","pos_sha256"):
                    if matched or k not in ("template_sha256","pos_sha256"):
                        require(sel[k]==prior["selection"][k], "baseline mismatch "+k)
                sel["endpoint"] = int(packed.pos.max())
                choice = plan(topk_stable(x["dev"][native.TAPS.index(24)],24),
                              votes[item["view_id"]],item["resized_sha256"])
                require(sorted(choice["ranked"])==sel["query_cells"],"unexpected query order")
                for arm in ARMS:
                    key = (arm,tag,qid)
                    if store.has(*key):
                        continue
                    reuse = arm=="base" and matched and i>0
                    replay = arm=="base" and matched and i==0
                    if reuse:
                        rec = {k:v for k,v in prior.items() if k not in ("key","status")}
                        rec.update(selection=sel,reused_from=BASE,seconds=0.)
                        trace = []
                        ledger.add(reused=1)
                    else:
                        with intervene(packed,arm,choice["indices"][arm]) as trace:
                            rec = answer_record(lm,packed,q,sel,tag,sup)
                        require(rec["answer"]["decode_ok"],"decode mismatch")
                        if replay:
                            require(native.same(rec,prior) and json.loads(json.dumps(rec["answer"]))==prior["answer"],
                                    "identity failed")
                        ledger.add(generations=1,generated_tokens=rec["answer"]["steps"],replays=int(replay))
                    rec.update(arm=arm, test="inc-type-focus", fingerprint=fp, parent=locator, replay=replay,
                               trace=trace, choice=choice, extra_macs=0 if reuse else extra_macs(rec["input"]["length"]))
                    store.put(key,rec)
            progress(f"{i+1}/{len(pairs)} {pair['pair_id']} {len(store.keys)}/{len(expected)}", run=root)
        require(store.keys==expected,"incomplete H2")
        ledger.notes(expected=len(expected),answers_sha=digest(store.path))


if __name__=="__main__":
    run(arguments())
