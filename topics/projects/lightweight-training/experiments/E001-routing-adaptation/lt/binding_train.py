"""J3. Train on unchanged requests plus controlled bidirectional VV edits."""
from collections import defaultdict
from pathlib import Path

import torch

from .binding_signal import BindingAdapter, VERSION, exchange
from .host import slot_info, tensor_hash
from .matched_objectives import LOCK
from .matched_train import grouped_pairs
from .objectives import NONE, ATTR, SINGLES
from .score_io import check
from .worker import dump, restore, task_ce

A2="d53e7877a51ce3116d6dcaab6c411813f9c10b0649734aa8e9e85f9f8c200ab3"
ARMS=(("native","repeat"),("off","repeat"))+tuple(
    (layout,task) for layout in ("peak","spread") for task in ("repeat","split","both"))


def validate(c):
    check(c["binding_signal"]==VERSION and (c["binding_layout"],c["binding_task"]) in ARMS
          and c["arch"]=="m512" and c["feature"]=="map" and c["require_cache"] and c["seed"]==42
          and c["side"]==448 and c["slots"]==[0] and c["ref_k"]==[16] and c["taps"]==[16]
          and c["deterministic"] and c["routes"]==["wide"] and c["k"] in (16,64)
          and (c["start"],c["stop"],c["stride"])==(0,None,1),"J3 input lock")
    check(not any(c.get(k) for k in ("contrast","control","pool","auxiliary","menu","train_mass",
              "pair_mode","w2","readout","mass_base","split_signal","route_k","budgets","project",
              "key_access","key_share","pixel_mirror","tile_views","tile_factor","context_transfer",
              "resolution","map_factor","vision_position","coordinate_edit","reference_factor",
              "rank_transport","prefix_distance","scan_order","spatial","distractors","bridge",
              "math_lm","content_control","type_control","quadrant_flip","context_control")),
          "J3 incompatible option")
    hashes={Path(p).stem:h for p,h in c["manifests"].items()}
    if c["action"]=="train":
        check(c["panels"]==["j2_matched_384"] and hashes=={"j2_matched_384":LOCK}
              and c["fields"]==SINGLES and c["objects_per_step"]==8 and c.get("epochs",1)==1
              and c["lr"]==0.001 and c["init_sha256"]==A2,"J3 train lock")
    else:
        check(c["action"]=="eval" and c["init"] and c["adapter"].startswith("j3_"),"J3 evaluation only")
        if c["panels"]==["dev1","dev2"]:
            from .exposure_audit import LOCKS
            check(c["fields"]==SINGLES+["binding"] and c["micro_eval"]==4
                  and hashes=={p:LOCKS[p] for p in c["panels"]},"J3 B4 lock")
        else:
            from .swap_score import PANELS, LOCK as O5
            check(tuple(c["panels"])==PANELS and c["micro_eval"]==1 and c["fields"]==SINGLES
                  and hashes==O5,"J3 fixed B1 swap lock")


def model(base,state,c,device):
    validate(c)
    if c["action"]=="train":
        restore(state,base)
    result=BindingAdapter(base,c["binding_layout"]).to(device)
    if c["action"]=="eval":
        restore(state,result)
    return result


def bind(rows,order,c):
    validate(c)
    check(c["action"]=="train" and len(order)==384,"J3 training stream only")
    by=defaultdict(list)
    for a,b in grouped_pairs(rows):
        if a["pair_kind"]=="VV":
            by[a["category"]].append(a["pair_id"])
    check(len(by)==24 and all(len(set(v))==2 for v in by.values()),"J3 split balance")
    # One real pair per product and component. Independent of labels and batch order.
    subset={p:component for v in by.values() for p,component in
            zip(sorted(v),("appearance","position"),strict=True)}
    for i,(it,r) in enumerate(zip(order,rows,strict=True)):
        check(it["i"]==i and it["view_id"]==r["view_id"] and it["k"]==c["k"],"J3 order")
        component=None
        if r["pair_kind"]=="VV":
            component=subset[r["pair_id"]] if c["binding_task"]=="split" else c["binding_task"]
        it.update(pair_id=r["pair_id"],pair_kind=r["pair_kind"],pair_side=r["pair_side"],
                  binding_layout=c["binding_layout"],binding_task=c["binding_task"],component=component,
                  binding_signal=VERSION)


def targets(front,other,mode):
    """Pick existing question records. The two VV images must share the complete prompt."""
    check(mode in ("repeat","appearance","position","both") and front["pair_kind"]=="VV"
          and front["pair_id"]==other["pair_id"] and front["pair_side"]!=other["pair_side"],
          "J3 unmatched exchange")
    result=[]
    for field,source in zip(ATTR,("appearance","position"),strict=True):
        a,b=(r["questions"][field] for r in (front,other))
        check(all(a[key]==b[key] for key in ("prompt","letters","option_ids","options"))
              and a["target"]!=b["target"] and NONE not in (a["semantic_answer"],b["semantic_answer"]),
              "J3 needs distinct nonnull matched alternatives")
        result.append(b if mode in (source,"both") else a)
    return result


def conditional(logits,examples):
    check(len(logits)==len(examples)>0,"J3 missing conditional logits")
    losses=[]
    for scores,(p,q) in zip(logits,examples,strict=True):
        ids=[q["option_ids"][l] for l in q["letters"]]
        j=q["target"]
        check(len(ids)==len(p[2]) and ids.count(NONE)==1 and ids[j]==q["semantic_answer"]!=NONE,
              "invalid J3 answer")
        v=scores[p[2]]
        keep=[k for k,s in enumerate(ids) if s!=NONE]
        losses.append(-v[keep].log_softmax(0)[keep.index(j)])
    return torch.stack(losses)


def receipt(view,requests,losses):
    return dict(lengths=[len(p[0]) for p,_ in requests],positions=[tensor_hash(p[1]) for p,_ in requests],
                slots=slot_info(view),ce=losses.detach().tolist())


def batch(host,m,rows,items,c,step,audit):
    """One batch of 24 original CE questions plus 4 equally weighted concrete-only questions."""
    from .learn import inputs
    check(len(items)==8 and sorted(it["pair_kind"] for it in items)==
          sorted(["VV","VN","VI","NI"]*2),"J3 training balance")
    losses=[]
    extras=[]
    for i in range(0,8,2):
        a,b=items[i:i+2]
        check(a["pair_side"]==0 and b["pair_side"]==1 and a["pair_id"]==b["pair_id"]
              and a["component"]==b["component"],"J3 order mismatch")
        mode=a["component"]
        pair=[rows[it["i"]] for it in (a,b)]
        views=[]
        original=[]
        for r in pair:
            check(r["pair_batch"]==step,"J3 step mismatch")
            routes=host.images(r,c["slots"],must_hit=True)
            s=inputs(routes,"wide",c["k"],c,m)
            views.append(s)
            for f in SINGLES:
                q=r["questions"][f]
                original.append((host.pack(s,q,m),q))
        base=task_ce(host.logits([p for p,_ in original]),original)
        (base.sum()/28).backward()
        losses.extend(base.detach().reshape(2,3).mean(1).tolist())
        extra=[None,None]
        if mode is not None:
            changed=[]
            requests=[]
            for j in (0,1):
                mixed=exchange(views[j],views[1-j],mode)
                changed.append(mixed)
                for q in targets(pair[j],pair[1-j],mode):
                    requests.append((host.pack(mixed,q,m),q))
            extra_ce=conditional(host.logits([p for p,_ in requests]),requests)
            (extra_ce.sum()/28).backward()
            extras=extra_ce.detach().tolist()
            for j in (0,1):
                part=slice(j*2,j*2+2)
                extra[j]=dict(**receipt(changed[j],requests[part],extra_ce[part]),
                              targets=[q["target"] for _,q in requests[part]],
                              qids=[q["question_id"] for _,q in requests[part]],
                              donor=pair[1-j]["view_id"])
            del extra_ce,requests,changed,mixed
        for j,it in enumerate((a,b)):
            part=slice(j*3,j*3+3)
            dump(audit,dict(**it,step=step,extra=extra[j],**receipt(views[j],original[part],base[part])))
        del base,original,views,s
    check(len(losses)==8 and len(extras)==4,"J3 objective accounting")
    return losses,sum(extras)/4
