"""NQ01. Exact inventory, constrained first-step estimates and sign diagnostics."""
from itertools import product
import numpy as np
from repairqa.design import PARTS,STANDARD,WORDS,LEVELS,ACTIONS,LETTERS,targets,resolve,parse

STATES=tuple(product(PARTS,(-1,1)))


def logits(raw,key):
    row=raw[key]["scores"]
    assert len(row)==len(WORDS) and np.isfinite(row).all()
    return dict(zip(WORDS,row,strict=True))


def shortlist(raw):
    # All conditionals are on separate prompts with a fixed first digit.
    # A sum of first-token logits differs from the sum of log probabilities
    # by a candidate-independent constant.
    scores=[]
    for name,n in zip(PARTS,STANDARD):
        z=logits(raw,name)
        scores.extend(z[str(n+k)]-z[str(n)] for k in (-1,1))
    return np.asarray(scores)


def unique(scores):
    indices=np.flatnonzero(scores==np.max(scores))
    return int(indices[0]) if len(indices)==1 else None


def signs(raw):
    def difference(k,words):
        z=logits(raw,k)
        return z[words[1]]-z[words[0]]
    return dict(level=difference("level",LEVELS),repair=difference("repair",ACTIONS),
                copy=-difference("copy",ACTIONS),job=difference("job",ACTIONS),
                total=difference("total","57"))


def decide(raw):
    out={k:parse(k,v["raw"]) for k,v in raw.items()}
    scores=shortlist(raw)
    winner=unique(scores)
    decoded=targets(*STATES[winner])["job"] if winner is not None else ""
    hard=resolve([out[k] for k in PARTS])
    assert all(t in LETTERS for t in out["part"])
    def combine(act):
        return act+" "+out["part"] if act and out["part"] else ""
    readout=dict(part=out["part"],level=out["level"],repair=out["repair"],copy=out["copy"],
                 job=out["job"],backwards=" ".join(out["backwards"].split()[::-1]),total=out["total"],
                 independent=combine(out["repair"]),
                 from_level=combine(ACTIONS[LEVELS.index(out["level"])]) if out["level"] else "",
                 from_total=combine(ACTIONS[int(out["total"]=="7")]) if out["total"] in ("5","7") else "",
                 hard=hard,constrained=decoded)
    return out,readout,signs(raw),scores


def ordering(missing,extra):
    delta=np.asarray(extra)[None,:]-np.asarray(missing)[:,None]
    return (delta>0).astype(float)+.5*(delta==0)


def success(out,answer,truth):
    # Only these keys retain their original grammar. Both orders of a work
    # order have already been normalized to ACTION PART in decide().
    singles=("part","level","repair","copy","total")
    hit={k:v==truth[k if k in singles else "job"] for k,v in answer.items()}
    for k in (*singles,"job","backwards"):
        assert hit[k]==(out[k]==truth[k])
    return hit
