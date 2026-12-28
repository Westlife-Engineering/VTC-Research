"""A5. Balance the marginal budgets of two passes, manipulate the within-image pairing."""
from collections import Counter
from hashlib import sha256

from .score_io import check

VERSION="budget-crossover-v1"
PANEL="a2_stratified_1536"
LOCK="d319160c528386da6b5e22552e5e4e5986cad53c44e1fc2f5ebf04de94405355"
SCHEDULES=("ll","hh","lh","hl","aa","bb","ab","ba")
SEED=20261228


def key(view):
    return sha256(f"a5/{SEED}/{view}".encode()).digest()


def half(rows):
    """One normal, one invisible and two visible in each half of each optimizer batch."""
    check(len(rows)==1536 and len({r["group_id"] for r in rows})==len({r["view_id"] for r in rows})==1536,
          "A5 unique training pieces")
    mask=[]
    for start in range(0,len(rows),8):
        batch=rows[start:start+8]
        check(all(r["role"]=="train" for r in batch) and
              Counter(r["visibility"] for r in batch)=={"visible":4,"normal":2,"invisible":2},
              "A5 fixed strata")
        low=set()
        for group,n in (("normal",1),("invisible",1),("visible",2)):
            candidates=[r["view_id"] for r in batch if r["visibility"]==group]
            low.update(sorted(candidates,key=key)[:n])
        mask.extend(r["view_id"] in low for r in batch)
    return mask


def config(policy):
    check(policy in SCHEDULES,"A5 policy")
    return dict(version=VERSION,policy=policy,seed=SEED,manifest=LOCK)


def assign(rows,order,c):
    spec=c["crossover"]
    policy=spec["policy"]
    check(spec==config(policy) and c["label"]=="A5-"+policy and c["action"]=="train"
          and c["arch"]=="m512" and c["routes"]==["wide"] and c["panels"]==[PANEL]
          and c["k"]==64 and c["ref_k"]==[16] and c["slots"]==[0] and c["taps"]==[16]
          and c["side"]==448 and c["start"]==0 and c["stride"]==1 and c["stop"] is None
          and c["epochs"]==2 and c["lr"]==1e-4 and c["objects_per_step"]==8 and c["seed"]==42
          and c["fields"]==["vis","type","loc"] and c["deterministic"] and c["require_cache"]
          and c["save_steps"]==[96,192,288,384] and set(c["manifests"].values())=={LOCK}
          and not any(c.get(t) for t in ("init","auxiliary","contrast","feature","conditioning",
                     "binding_signal","budgets","train_mass","menu","pool","core_context","receiver"))
          and len(order)==3072,"A5 fixed training protocol")
    low=half(rows)
    for j,item in enumerate(order):
        ep,i=divmod(j,1536)
        check(item["epoch"]==ep and item["i"]==i and item["view_id"]==rows[i]["view_id"]
              and item["k"]==64 and item["route"]=="wide" and len(item["qids"])==3,
              "A5 original stream")
        phase=policy[ep]
        use_low={"l":True,"h":False,"a":low[i],"b":not low[i]}[phase]
        item["k"]=16 if use_low else 64
