"""B5c. Keep both opened 2x2 regions, change only how remaining visual evidence is represented."""
import torch

from .routes import _top, _means
from .routes_action import action_features, GROUPS

MODES=("anchor","value","peak","sparse")
NAMES=tuple(f"rest_{action}_{m}" for action in ("near","second") for m in MODES)


@torch.no_grad()
def remainder_slot(routes,name,k):
    if name not in NAMES or k!=70 or len(routes.refs)!=1 or routes.hw!=(16,16):
        raise ValueError("B5c expects a single normal image and K=70 at 448")
    _,action,mode=name.split("_")
    d=routes.wide
    plan=action_features(routes,"wide")
    opened=[plan["cells"][a] for a in ("primary",action)]
    protected=set(j for a in opened for j in GROUPS[a])
    assert len(protected)==8
    layout=[(i,[i],d[i],i) for i in protected]
    if mode=="sparse":
        outside=[i for i in _top(d,len(d)) if i not in protected][:k-8]
        layout.extend((i,[i],d[i],i) for i in outside)
    else:
        for a,g in enumerate(GROUPS):
            if a in opened:
                continue
            p=max(g,key=d.__getitem__)
            idx=p if mode in ("anchor","peak") else g[0]
            source=list(g) if mode=="anchor" else [p]
            layout.append((idx,source,d[p],p))
    index,sources,score,peaks=zip(*sorted(layout),strict=True)
    assert len(set(index))==len(index)==k and len(set(peaks))==k
    assert protected<=set(index) and protected<=set(peaks)
    z=_means(routes.z,sources)
    meta=dict(name=name,k=k,hw=list(routes.hw),plan=plan,opened=opened,
              protected=sorted(protected),selected_wide=list(score),peaks=list(peaks),
              raw_common_wide=len(set(peaks)&set(_top(d,k))))
    return dict(idx=torch.tensor(index,device=z.device),sources=list(sources),z=z,meta=meta)
