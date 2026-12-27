"""RB01 secondary check. Select by order alone, independently of logits and labels."""
import numpy as np


def align(byarm):
    # Receiver order 0 sees donor 1. Donor letter j needs to point to j-1.
    # The other receiver has the opposite displacement. No new generation.
    for action,offsets in (("cancel",(-1,1)),("double",(1,-1))):
        for prefix in ("letter.k","base"):
            rows=[byarm[f"{prefix}.{s}"] for s in offsets]
            byarm[f"{prefix}.{action}"]=[
                {field:[rows[j][i][field][j] for j in range(2)] for field in ("top","scores","mass")}
                for i in range(2)]


def repair(model,x,cosine,project):
    ref=x["full"]
    def errors(a):
        return np.sqrt(np.mean((x[a]-ref)**2,axis=(1,2)))
    u=errors("letter.k.cancel")
    sample=np.random.default_rng(4100).integers(len(u),size=(4096,len(u)))
    for a in ("letter.k.cancel","letter.k.double","letter.k.0","content.k.0"):
        r=errors(a)
        diff=r-u
        lo,hi=np.quantile(diff[sample].mean(1),[.025,.975])
        yield dict(model=model,arm=a,pairs=len(u),cos_full=cosine(x[a],ref),scale_full=project(x[a],ref),
                   cos_content=cosine(x[a],x["content.k.0"]),rmse_full=r.mean(),cancel_adv=diff.mean(),
                   lo=lo,hi=hi,cancel_win=sum(diff>0),cancel_loss=sum(diff<0),ties=sum(diff==0))
