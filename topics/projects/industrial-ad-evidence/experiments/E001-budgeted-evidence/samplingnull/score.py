"""ALIAS2. Separate source support, local/global scores, and local/global alarm.

Each entry is a paired variant of one training normal. For rank diagnostics
only, compare to the other 15 clean bases of the same product. No propensity
or calibration is estimated. Resample bases as clusters, never variants.
"""
from collections import Counter
import csv
import numpy as np
from common import OUT, PRODUCTS, EXPAND, expired, parent_file, save, sha
from peakspace.peaks import select, Peak
from phasegrid.score import split
from scorecard import parents, read, table, metric, dump_metrics
from samplingnull.geometry import MODES, CAPS, LENGTH, HALF
from samplingnull.tower import HIGH, EDGE, TAP, VIEWS, DESIGN

P = PRODUCTS+EXPAND
N = HIGH//14
S = 4096


def areas(patches,kind):
    y,x,d = np.moveaxis(patches.astype(int),2,0)
    project = (lambda v:(v-EDGE)//14) if kind=="crop" else (lambda v:(2*v+1)*N//2048)
    ids = project(y)*N + project(x)
    assert ids.min()>=0 and ids.max()<N*N
    # A group of matched edits always has one common active support.
    mask = np.zeros((*y.shape[:2],N*N),bool)
    i,j,r,c = np.nonzero(d)
    mask[i,j,ids[i,j,r,c]] = True
    # For local score, fix a geometric window shared across all bases,
    # including inactive ones. Its column span is the planner's footprint.
    zone = np.zeros_like(mask)
    np.put_along_axis(zone,ids.reshape(*ids.shape[:2],-1),True,axis=-1)
    assert np.all(zone==zone[:1]) and np.all(~mask|zone)
    return mask,zone


def ranks(score):
    # Conditional probability for a draw of 14/15 other clean bases.
    clean = score[...,0]
    cross = score[:,:,None,:] > clean.T[None,:,:,None]
    cross[np.arange(16),:,np.arange(16)] = False
    beats = cross.sum(2)
    return np.where(beats==15,1.,np.where(beats==14,1./15,0.))


def spaced(z,span):
    """Distance in source pixels for a 56x56 grid covering span pixels."""
    assert span in (1024,HIGH) and z.shape[1]==N*N
    first = z.argmax(-1)
    yy,xx = np.divmod(np.arange(N*N),N)
    d2 = (yy-first[:,None]//N)**2+(xx-first[:,None]%N)**2
    second = np.where(d2*span**2>(32*N)**2,z,-np.inf).argmax(-1)
    ix = np.stack([first,second],axis=1)
    val = np.take_along_axis(z,ix,axis=1)
    return Peak(val.astype(float).mean(-1),ix,val[:,1],None,N*N)


def evaluate(maps,mask,zone,readout,modes=MODES):
    groups = mask.shape[1]
    z = maps.reshape(-1,N*N)
    sel = spaced(z,HIGH) if readout=="source32" else select(z,N,readout)
    if readout=="far32":
        assert np.array_equal(sel.positions,spaced(z,1024).positions)
    common = lambda a: np.concatenate([np.repeat(a[:,:1],groups,axis=1)[:,:,None],
                           a[:,1:].reshape(16,groups,len(modes),*a.shape[2:])],axis=2)
    value = common(sel.score.reshape(16,-1))
    where = common(sel.positions.reshape(16,-1,2))
    hit = np.take_along_axis(mask[:,:,None],where,axis=-1).any(-1)
    local = np.where(zone[:,:,None,:],common(maps),-np.inf).max(-1)
    assert np.isfinite(local).all()
    return dict(global_score=value,local_score=local,hit=hit,where=where,
                global_p=ranks(value),local_p=ranks(local))


def datasets(job,p):
    meta = read(job)
    assert meta["product"]==p and meta["tap"]==list(TAP) and meta["views"]==list(VIEWS)
    plan = meta["geometry"]
    cfg = read(plan)
    assert cfg["errors"]==0 and cfg["product"]==p
    logs = list(csv.DictReader(parent_file(job,"checks.csv").open()))
    z = np.load(parent_file(job,"maps.npy"),allow_pickle=False)
    assert list(z.shape)==meta["shape"]
    assert all(r["source"]==sha(a.tobytes()) and r["id"]==i for
               r,a,i in zip(logs,z,cfg["ids"],strict=True))
    patches = np.load(parent_file(plan,"plans.npy"),allow_pickle=False)
    records = list(csv.DictReader(parent_file(plan,"cases.csv").open()))
    assert len(records)==len(cfg["design"])*16*len(cfg["modes"])
    log = {(int(r["base"]),int(r["problem"]),r["mode"]):r for r in records}
    for i,k in np.ndindex(patches.shape[:2]):
        assert all(log[i,k,m]["plan"]==sha(patches[i,k].tobytes()) for m in cfg["modes"])
    return z,patches,log,cfg


def product_study(job,p):
    z,patches,log,cfg = datasets(job,p)
    cols = ["source_energy","high_energy","support","length","mean","changed","high_peak"]
    d = {k:np.array([[[float(log[i,j,m][k]) for m in MODES] for j in range(len(DESIGN))]
                     for i in range(16)]) for k in cols}
    assert np.all(d["source_energy"]==d["source_energy"][:,:,:1])
    # Record actual counts of distinct signed edits by template/strength.
    edits = []
    for k,(site,cap) in enumerate(DESIGN):
        ix = d["source_energy"][:,k,0]>0
        l = d["length"][:,k,0]
        a = d["high_energy"][:,k,:]
        changes = [[log[i,k,m]["image"] for m in MODES] for i in range(16)]
        edits.append(dict(product=p,template=site,cap=cap,n=16,active=ix.sum(),full=(l==LENGTH).sum(),
             distinct=sum(len(set(v))==3 for v in changes),rows=l.mean(),area=d["support"][:,k,0].mean(),
             center=d["mean"][:,k,0].mean(),source=d["source_energy"][:,k,0].sum(),
             line=a[:,0].sum(),blocks=a[:,1].sum(),phase=a[:,2].sum()))
    raw = dict(**d)
    for v,kind in enumerate(VIEWS):
        mask,zone = areas(patches,kind)
        for j,tap in enumerate(TAP):
            maps = split(z[:,:,v,j].reshape(-1,N*N//4,4),HIGH).reshape(16,-1,N*N)
            for op in ("far32","g2"):
                key = f"{kind}.b{tap}.{op}"
                result = evaluate(maps,mask,zone,op)
                for k,val in result.items():
                    raw[key+"."+k] = val
    np.savez_compressed(OUT/(p+".npz"),**raw)
    save(p+".json",dict(ids=cfg["ids"],source=job,geometry=read(job)["geometry"]))
    return raw,edits,cfg


def trial(series,mode):
    a = series[...,1]
    b = series[...,1+MODES.index(mode)]
    return a,b


def effects(data,key,mode):
    z = lambda k:data[key+"."+k]
    out = {}
    a,b = trial(z("hit"),mode)
    out.update(hit_line=a,hit_control=b)
    for prefix in ("local","global"):
        mat = z(prefix+"_score")
        line,nuisance = trial(mat, mode)
        clean = mat[...,0]
        u,v = trial(z(prefix+"_p"),mode)
        out.update({prefix+"_"+k:val for k,val in dict(
            win=(line>nuisance),tie=(line==nuisance),triple=(line>np.maximum(clean,nuisance)),
            margin=line-nuisance,above=line>clean,alarm_line=u,alarm_ctrl=v,
            alarm_clean=z(prefix+"_p")[...,0],gain=u-v).items()})
        if prefix=="global":
            out.update(joint_line=u*a,joint_control=v*b)
    return out


def summarize(data):
    rng = np.random.default_rng(60421)
    # Every draw gives equal weight to each base, regardless of edit activity.
    count = np.stack([rng.multinomial(16,np.full(16,1/16),size=S) for _ in P],axis=1)
    assert np.all(count.sum(2)==16)
    keys = [k[:-4] for k in data[0] if k.endswith(".hit")]
    masks = np.stack([a["source_energy"][...,0]>0 for a in data])
    macro = []
    by = []
    for key in keys:
        for mode in ("blocks","phase"):
            allstats = [effects(d,key,mode) for d in data]
            for strength in (*CAPS,0):
                valid = np.array([strength in (0,cap) for site,cap in DESIGN])
                meta = dict(arm=key+"."+mode+"."+str(strength),view=key,nuisance=mode,cap=strength)
                d = dict(**meta,n=int(valid.sum()*96),active=int(masks[:,:,valid].sum()))
                per = [dict(product=p,**meta,n=int(valid.sum()*16),active=int(mask[:,valid].sum()))
                       for p,mask in zip(P,masks,strict=True)]
                for f in allstats[0]:
                    value = np.stack([v[f][:,valid] for v in allstats])
                    avg = value.mean(2)
                    d[f] = avg.mean()
                    d[f+"_active"] = value[masks[:,:,valid]].mean()
                    for r,num in zip(per,avg.mean(1),strict=True):
                        r[f] = num
                    if f in ("global_triple","global_gain","local_triple","local_gain","global_margin"):
                        boot = np.einsum("ij,kij->k",avg,count)/96
                        d[f+"_lo"],d[f+"_hi"] = np.percentile(boot,[2.5,97.5])
                macro.append(d)
                by+=per
    return macro,by


def main():
    index = {read(j)["product"]:j for j in parents()[:6]}
    data,edits = [],[]
    counts = Counter()
    for p in P:
        expired()
        raw,rows,cfg = product_study(index[p],p)
        data.append(raw)
        edits+=rows
        for k in ("bytes_compared","errors","plans","variants","inactive","fully_active"):
            counts[k]+=cfg[k]
    macro,by = summarize(data)
    table("macro.csv",macro)
    table("by.csv",by)
    table("geometry.csv",edits)
    dump_metrics([metric("ALIAS2","six-trainfit",r["arm"],"global_triple",r["global_triple"],"ratio","macro.csv") for r in macro])
    save("summary.json",dict(index=index,counts=dict(counts),modes=["clean",*MODES],tap=TAP,views=VIEWS,
        total=96,arms=len(macro),design=DESIGN,
        alarm="Strictly beat a random 14/15 other same-product clean bases. No calibration or real labels.",
        scope="Every condition including unavailable changes. Active columns pooled over nonzero edits only.",
        local="Highest score in nominal window. Post hoc, fixed by template. Global = 2-peak average.",
        intervals="Conditional on fixed clean comparisons, 4096 resamples of bases by product, retaining matched variants."))


if __name__=="__main__":
    main()
