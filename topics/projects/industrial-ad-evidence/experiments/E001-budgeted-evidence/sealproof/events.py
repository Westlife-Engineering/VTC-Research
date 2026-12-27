"""D65b. Deterministic private request lists and canonical public protocol."""
from collections import Counter
import numpy as np
from blind.guard import require,stable,digest
from common import cutoff

ARMS=("s672","s784","m392")
MODES=("probe","live","dense")
LIMIT=48


def sequence(panel,mode):
    """Return ordinal-aligned private expectations. The actor never gets this list."""
    require(mode in MODES,"plan key")
    records=[]
    for j,b in enumerate(panel):
        if mode=="probe" and j>0:
            break
        bid=b["batch"]
        def add(phase,arm,q):
            records.append((bid,phase,arm,q))
        for q in b["ref"]:
            add("support","all",q)
        n=len(b["donors"])
        require(27<=n<=32 and len(b["train"])==16,"development fit length")
        fit=b["train"]+b["donors"]+b["train"][:32-n]
        order=sorted(range(len(fit)),key=lambda i:digest(stable([bid,"setup",mode,i,fit[i]])))
        require(len(order)==LIMIT,"setup count")
        for i in order:
            add("sample","all",fit[i])
        queries=b["dev"][:10] if mode=="probe" else b["dev"]
        if mode=="dense":
            for k in reversed(ARMS):
                for q in sorted(queries,key=lambda u:digest(stable([bid,k,u]))):
                    add("dense",k,q)
        else:
            for phase in ("warm","forward","reverse"):
                reverse=phase=="reverse"
                which=range(10 if phase=="warm" else len(queries))
                for t in reversed(which) if reverse else which:
                    offset=(j+t)%3
                    keys=ARMS[offset:]+ARMS[:offset]
                    for k in reversed(keys) if reverse else keys:
                        add(phase,k,queries[t])
    return records


def plan(panel,mode):
    rows=sequence(panel,mode)
    cover=Counter(q for b,p,k,q in rows)
    batches=panel[:1] if mode=="probe" else panel
    for b in batches:
        for field in ("dev","donors","ref","train"):
            for i,q in enumerate(b[field]):
                count=1
                if field=="dev":
                    count=3 if mode=="dense" else 0 if mode=="probe" and i>=10 else 9 if i<10 else 6
                if field=="train":
                    count+=int(i<32-len(b["donors"]))
                require(cover[q]==count,"request multiplicity")
    return rows


def setting(batch,sample):
    require(set(sample)==set(batch["train"]+batch["donors"]),"missing training score")
    out={}
    for arm in ARMS:
        scale=np.array([sample[q][arm] for q in batch["train"]],float)
        donors=[sample[q][arm] for q in batch["donors"]]
        require(np.isfinite(scale).all() and np.isfinite(donors).all() and scale.std()>1.e-8,"scale")
        out[arm]=dict(mean=float(scale.mean()),sd=float(scale.std()),cut=cutoff(donors),strict=cutoff(donors,True))
    return out


def command(mode,run,contract,ordinal,item,rule=None):
    b,phase,k,q=item
    nonce=digest(stable([contract,run,mode,ordinal,b,phase,k,q]))
    if phase in ("support","sample"):
        return dict(op=phase,nonce=nonce)
    require(k in ARMS and rule is not None,"absent rule")
    return dict(op="query",nonce=nonce,arm=k,dense=mode=="dense",rule=rule)
