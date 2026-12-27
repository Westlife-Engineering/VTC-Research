"""Development diagnostics. Use fit normals when supplied, otherwise dev negatives."""
import math
import numpy as np


def summarize(records, expected, fit=None):
    if ([r["id"] for r in records] != [r["id"] for r in expected]
        or len({r["id"] for r in records}) != len(records)
        or any((a["label"], a["tiny"]) != (b["label"], b["tiny"])
               for a, b in zip(records, expected))):
        raise ValueError("evaluation ID/order or label mismatch")
    normal = np.array([not r["label"] for r in records])
    tiny = np.array([bool(r["tiny"]) for r in records])
    if not normal.any() or normal.all() or (tiny & normal).any():
        raise ValueError("invalid strata")
    groups = {"normal": normal, "all": ~normal, "tiny": tiny}
    def counts(mask):
        return {g: int((mask & m).sum()) for g,m in groups.items()}
    keys = tuple(records[0]["scores"])
    if any(set(r["scores"]) != set(keys) for r in records):
        raise ValueError("incomplete arms")
    scores = {k: np.array([r["scores"][k] for r in records]) for k in keys}
    if not np.isfinite(list(scores.values())).all():
        raise ValueError("invalid scores")
    thresholds = {k: float(np.sort(s[normal])[math.ceil(.95*normal.sum())-1])
                  for k,s in scores.items()}
    if fit is not None:
        if (not fit or any(r["label"] for r in fit) or
            len({r["id"] for r in fit+records})!=len(fit)+len(records)):
            raise ValueError("invalid fit normal set")
        thresholds = {k: float(np.sort([r["scores"][k] for r in fit])[math.ceil(.95*len(fit))-1])
                      for k in keys}
    alarm = {k: s > thresholds[k] for k,s in scores.items()}
    result = {}
    for key,s in scores.items():
        base = key.split("_")[0]+"_stop"
        def compare(a,b):
            return dict(added=counts(a & ~b), removed=counts(b & ~a))
        def auc(mask):
            d = s[mask,None]-s[normal]
            return float(np.mean((d>0)+.5*(d==0))) if d.size else None
        result[key] = dict(threshold=thresholds[key], alarm=counts(alarm[key]),
                           ties=counts(s==thresholds[key]), auc=auc(~normal), tiny_auc=auc(tiny),
                           mean_normal=float(s[normal].mean()), vs_stop=compare(alarm[key],alarm[base]),
                           fixed=compare(s>thresholds[base],alarm[base]))
    return dict(n=counts(np.ones(len(records),bool)), arms=result)
