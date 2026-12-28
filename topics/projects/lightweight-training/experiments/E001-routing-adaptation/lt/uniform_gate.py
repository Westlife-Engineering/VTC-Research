"""W3 inference. Change only channel 8, the local W1 coefficient after the fixed map."""
from bisect import bisect_left,bisect_right
from functools import lru_cache
from hashlib import sha256
import json
import math
from pathlib import Path

import torch

from .score_io import check,unique_keys

STATS=Path(__file__).resolve().parents[1]/"configs/w3-stats.json"
SHA="325fed30c301282c5f03838c1e96ecff169711048c99ec94a0bc1e996b77b30a"
VERSION="w3-1"


@lru_cache(maxsize=2)
def calibrated(k):
    raw=STATS.read_bytes()
    check(k in (16,64) and sha256(raw).hexdigest()==SHA,"W3 calibration identity")
    stats=json.loads(raw,object_pairs_hook=unique_keys)
    v=stats["by_k"][str(k)]
    s=tuple(v["ordered"])
    check(stats["version"]==VERSION and len(s)==v["n"]==384 and s==tuple(sorted(s))
          and 0<=s[0]<=s[-1]<=1 and v["mean"]==math.fsum(s)/len(s),"W3 train distribution")
    return s,v["mean"],v["raw_sha256"]


def reverse_quantile(s,x):
    """Reflect the mid-distribution rank and interpolate between empirical order statistics."""
    check(0<=x<=1 and len(s)>0,"invalid gap")
    lo,hi=bisect_left(s,x),bisect_right(s,x)
    rank=max(0.,min(len(s)-1,len(s)-.5-(lo+hi)/2))
    a,b=math.floor(rank),math.ceil(rank)
    return float(s[a]) if a==b else (s[a]+s[b])*.5


@torch.no_grad()
def apply(slot,c):
    from .reliability_gate import config,validate
    k=len(slot["idx"])
    m=slot["meta"]
    validate(c,m["name"],k)
    check(c["action"]=="eval" and c["panels"]==["dev1","dev2"] and c["micro_eval"]==4
          and c["fields"]==["vis","type","loc","binding"] and c["w2"]==config("gap")
          and (c["start"],c["stop"],c["stride"])==(0,None,1)
          and c["arch"]=="m512" and c["deterministic"] and c["seed"]==42 and c["taps"]==[16],
          "W3 requires the locked B4 gap evaluation")
    spec=c["uniform_gate"]
    mode=spec["mode"]
    s,mean,train=calibrated(k)
    check(mode in ("mean","reverse") and spec==dict(k=k,version=VERSION,mode=mode,n=384,
          mean=mean,train_sha256=train,stats_sha256=SHA),"unknown W3 policy or calibration")
    raw=m["w2"]
    check("uniform_gate" not in m and raw["gap"]==raw["own"]==raw["applied"]
          and 0<=raw["gap"]<=1 and raw["donor"] is None and m["evidence"]==c["feature"]
          and m["quadrant_signal"]==c["readout"] and m["flip"] is None and m["control"]=="aligned"
          and slot["extra"].dtype==torch.float32 and slot["extra"].shape==(k,13),"W3 signal input")
    value=mean if mode=="mean" else reverse_quantile(s,raw["gap"])
    slot["extra"][:,8].fill_(value)
    raw["applied"]=value
    m["uniform_gate"]=dict(spec)
    return slot
