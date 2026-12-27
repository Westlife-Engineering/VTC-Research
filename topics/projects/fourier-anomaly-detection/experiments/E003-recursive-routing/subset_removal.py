"""D63. Family of all deletions with silent proper subsets up to order two."""
from collections import Counter, defaultdict
import csv
from itertools import combinations
import os
from pathlib import Path
import sys

import numpy as np

import drop_reference as dr
import pair_removal as pr
from control import R, digest, get, sha
from runio import product
from study import check_stop, info, manifest, path_for
from tables import output

PARENTS=[*pr.PARENTS,"D58"]
HIST=[27,111,309,644,893,816,509,220,63,11,1]
OUTPUTS=["sets.csv","summary.csv","summary.json","audit.json"]


def config():
    base=pr.config()
    return dict(base,name="D63",program="subset_removal.py",decision="records/D63.md",
                parents=PARENTS,outputs=OUTPUTS,
                code=[*base["code"],"pair_removal.py","test_subset_removal.py","SUBSET_REMOVAL.md"])


def subsets(quiet,edges):
    """Empty set first, then every complete subgraph in increasing order and mask."""
    quiet=set(quiet)
    assert all(0<=i<32 for i in quiet)
    assert all(i<j and i in quiet and j in quiet for i,j in edges)
    out=[()]
    def extend(head,tail):
        for j,i in enumerate(tail):
            chosen=head+(i,)
            out.append(chosen)
            extend(chosen,[t for t in tail[j+1:] if (i,t) in edges])
    extend((),sorted(quiet))
    assert out[0]==() and len(set(out))==len(out)
    assert {x for x in out if len(x)==2}==set(edges)
    return sorted(out,key=lambda t:(len(t),sum(1<<i for i in t)))


class Family:
    def __init__(self,n,quiet,edges):
        self.n=n
        self.sets=subsets(quiet,edges)
        assert 3<=n<=32 and set(quiet)<=set(range(n))
        self.idx={x:i for i,x in enumerate(self.sets)}
        self.sizes=np.array([len(x) for x in self.sets])
        self.depth=int(self.sizes.max())
        assert self.depth+1<n
        self.levels=[]
        for k in range(1,self.depth+1):
            idx=np.flatnonzero(self.sizes==k)
            target=slice(int(idx[0]),int(idx[-1]+1))
            masks=np.array([sum(1<<i for i in t) for t in self.sets[target]],dtype=np.int64)
            assert np.all(np.diff(masks)>0) and len(masks)==len(idx)
            parents=np.array([[self.idx[t[:i]+t[i+1:]] for i in range(k)] for t in self.sets[target]])
            assert np.all(self.sizes[parents]==k-1)
            self.levels.append((target,masks,parents))

    def maps(self,full,d,omit=None,audit=False):
        """Per-corner nearest after deletion. Parents cover all but exact prefix sets."""
        n=self.n
        assert full.shape==(4,576) and d.shape==(n,3,576,4)
        assert full.dtype==d.dtype==np.float32 and np.isfinite(full).all()
        x=d.reshape(n,-1)
        if omit is not None:
            assert 0<=omit<n and np.isposinf(x[omit]).all()
        assert not np.isnan(x).any() and x.min()>=0
        assert (x>2).sum()==int(omit is not None)*x.shape[1]
        col=np.arange(x.shape[1])
        order=x.argsort(axis=0,kind="stable")[:self.depth+1]
        assert np.array_equal(x[order[0],col].reshape(3,576,4).max(2),full[1:])
        dist=np.empty((len(self.sets),4,576),np.float32)
        dist[0]=full
        bits=np.zeros(x.shape[1],dtype=np.int64)
        for k,(target,masks,parents) in enumerate(self.levels,1):
            out=dist[target]
            out[:]=dist[parents[:,0]]
            for j in range(1,k):
                np.maximum(out,dist[parents[:,j]],out=out)
            bits |= np.left_shift(np.int64(1),order[k-1])
            hits=np.searchsorted(masks,bits)
            ok=masks[np.minimum(hits,len(masks)-1)]==bits
            site=(hits[ok],576+col[ok]//4)
            np.maximum.at(out.reshape(len(out),-1),site,x[order[k,ok],col[ok]])
            if audit:
                for j in range(k):
                    assert np.all(out>=dist[parents[:,j]])
                for i,candidate in enumerate(self.sets[target]):
                    keep=[j for j in range(n) if j!=omit and j not in candidate]
                    assert np.array_equal(out[i,1:],dr.q.pool(d,keep))
                    if omit in candidate:
                        assert np.array_equal(out[i],dist[self.idx[tuple(j for j in candidate if j!=omit)]])
        assert (dist[:,0]==full[0]).all() and (dist>=full).all() and dist.max()<=2.
        return dist

    def hereditary(self,changed):
        """Identify a violation with no violating strict subset, including non-monotone chains."""
        assert changed.shape==(len(self.sets),) and changed.dtype==np.bool_ and not changed[0]
        proper=np.zeros(len(changed),bool)
        for target,_,parents in self.levels:
            proper[target]=np.any(changed[parents] | proper[parents],1)
        return dict(changed=changed,minimal=changed&~proper,restored=~changed&proper,closed=~changed&~proper)

    def sources(self):
        return digest([list(x) for x in self.sets])


def families():
    quiet=defaultdict(set);edges=defaultdict(set);n={};changes={};all_pairs=defaultdict(set)
    with path_for("D58","out/pairs.csv").open() as f:
        for r in csv.DictReader(f):
            if r["size"]!="combined":continue
            key=r["dataset"]+"/"+r["product"]
            assert n.setdefault(key,int(r["references"]))==int(r["references"])
            a,b=int(r["left"]),int(r["right"])
            assert 0<=a<b<n[key] and (a,b) not in all_pairs[key]
            all_pairs[key].add((a,b))
            for donor,k in ((a,"gate_left"),(b,"gate_right")):
                assert changes.setdefault((key,donor),int(r[k]))==int(r[k])
                if not int(r[k]):quiet[key].add(donor)
            if a in quiet[key] and b in quiet[key] and not int(r["gate_changed"]):
                edges[key].add((a,b))
    assert len(n)==27 and len(changes)==844
    groups={}
    for key,m in n.items():
        assert len(all_pairs[key])==m*(m-1)//2
        groups[key]=Family(m,quiet[key],edges[key])
    hist=Counter(int(k) for g in groups.values() for k in g.sizes)
    assert hist==dict(enumerate(HIST))
    return groups


def train(key,g):
    n=g.n
    folder=R/"bank"/key
    proof=get(path_for("D09","out/summary.json"))["products"][key]
    assert sha(folder/"normal.npy")==proof["normal"] and n==proof["n"]
    normal=np.load(folder/"normal.npy",allow_pickle=False)
    taps=[]
    for layer in dr.maps.TAPS:
        p=path_for("D09",f"out/{key}/tap{layer}.npy")
        assert sha(p)==proof["taps"][str(layer)]["sha"]
        taps.append(np.load(p,allow_pickle=False))
    values=np.empty((len(g.sets),n,4,576),np.float32)
    for i,raw in enumerate(normal):
        d=np.stack([v[i] for v in taps],1).reshape(n,3,576,4)
        values[:,i]=g.maps(raw,d,omit=i,audit=i==0)
    assert np.array_equal(values[0],normal)
    fits=[dr.ref.estimate(v) for v in values]
    check=dict(n=n,sets=g.sources(),maps=dr.gate.sha_array(values),
               fits=digest([dr.ref.as_list(x) for x in fits]))
    return fits,dr.stack_fits(fits),check


def query(g,models,x,sim,witness,audit=False):
    fits,stack,_=models
    d=(np.float32(1)-np.clip(sim[:,576:],-1.,1.)).reshape(g.n,3,576,4)
    dist=g.maps(x,d,audit=audit)
    result=np.empty((2,len(dist)),float)
    for start in range(0,len(dist),128):
        r=slice(start,start+128)
        current=dist[r].astype(float)
        result[0,r],_=dr.risk(current,{k:(a[r],b[r]) for k,(a,b) in stack.items()})
        result[1,r],_=dr.risk(current,fits[0])
    assert (result[:,0]==witness).all()
    for target,_,parents in g.levels:
        assert np.all(result[1,target]+dr.EPS>=result[1,parents].max(1))
    if audit:
        for i,y in enumerate(dist):
            for j,model in enumerate((fits[i],fits[0])):
                branch,_,signals=dr.ref.route(y,model)
                assert result[j,i]==signals["PKB0131"] and (result[j,i]>=dr.CUT)==(branch=="H")
    return result

def report(key,g,samples,risk,actions):
    assert risk.shape==(2,len(g.sets),len(samples)) and actions.shape==(2,len(samples))
    parts,truth=dr.masks(samples)
    parts["combined"]=np.ones(len(samples),bool)
    flags=risk>=dr.CUT
    assert not np.any(flags[0,g.sizes<=2]!=flags[0,0])
    assert np.all(flags[1]>=flags[1,0])
    scores=np.where(flags[0],actions[1],actions[0])
    cut=dr.thresholds(scores[:,parts["calibration"]])
    alarm=scores>cut[:,None]
    fixed=scores>cut[0]
    gate=flags[0]!=flags[0,0]
    search=flags[1]!=flags[1,0]
    dif=alarm!=alarm[0]
    fixed_dif=fixed!=alarm[0]
    assert not np.any(fixed_dif&~gate)
    assert not np.any(dif[~gate.any(1)])
    family=g.hereditary(gate.any(1))
    assert np.all(family["closed"][g.sizes<=2])
    data={name:arr.astype(int) for name,arr in family.items()}
    data.update(threshold_moved=(cut!=cut[0]).astype(int),alarm_changed=dif.any(1).astype(int),
                search_changed=search.any(1).astype(int),near=(np.abs(risk[0]-dr.CUT)<dr.EPS).sum(1))
    for z,m in parts.items():
        if z=="other":continue
        group=dict(gate=gate,up=gate&flags[0],search=search,alarm=dif,fixed=fixed_dif,
                   threshold_only=dif&~fixed_dif,rescued=dif&(alarm==truth),lost=dif&(alarm!=truth))
        for name,mask in group.items():
            data[z+"_"+name]=mask[:,m].sum(1)
    ds,p=key.split("/",1)
    rows=[dict(dataset=ds,product=p,k=len(t),removed=list(t),**{k:int(v[i]) for k,v in data.items()})
          for i,t in enumerate(g.sets) if i]
    totals=[]
    for k in range(1,g.depth+1):
        m=g.sizes==k
        totals.append(dict(dataset=ds,product=p,k=k,subsets=int(m.sum()),
                      **{z+"_images":int(v.sum()) for z,v in parts.items() if z!="other"},
                      **{name:int(v[m].sum()) for name,v in data.items()}))
    return rows,totals


def registry(state):
    assert os.environ.get("CUDA_VISIBLE_DEVICES")=="" and state["config"]==config()
    runs={tag:info(tag) for tag in PARENTS}
    assert state["parents"]==[v[0].name for v in runs.values()]
    assert state["receipts"]=={t:v[2]["receipt"] for t,v in runs.items()}
    old=runs["D58"][1]
    assert old["config"]==pr.config() and old["parents"]==state["parents"][:-1]
    assert old["receipts"]=={t:state["receipts"][t] for t in pr.PARENTS}
    assert old["samples"]==state["samples"]=={r:sha(manifest(r)) for r in config()["samples"]}
    for name in ["pair_removal.py","drop_reference.py","reference_gate.py","map_store.py","binary_inputs.py","paired.py"]:
        assert old["code"][name]==state["code"][name]
    assert get(path_for("D58","out/summary.json"))["parent"]==dr.q.PARENT
    return runs


def main(path):
    state=get(path)
    runs=registry(state)
    graphs=families()
    stamps={};fit={}
    data=defaultdict(list)
    seen=Counter()
    with dr.maps.Evidence("Q09") as source:
        old,checks=dr.prepare(source.index,runs["D09"][1])
        assert checks==get(path_for("D54","out/summary.json"))["products"] and set(old)==set(graphs)
        for key,g in graphs.items():
            check_stop()
            fits,stack,record=train(key,g)
            assert dr.ref.as_list(fits[0])==dr.ref.as_list(old[key][1][0]["p"])
            fit[key]=fits,stack,record
            stamps[key]=record
        for i,(item,group,gates) in enumerate(dr.bi.sources(state),1):
            if i%250==0:
                print(i,flush=True)
                check_stop()
            key=product(item)
            role=item["role"]
            entry=source.index[item["id"]]
            s=source.read(item,full=True)["maxima"]
            full=dr.maps.expand(s)
            assert dr.gate.sha_array(full)==entry["maps"] and entry["key"]==key
            assert entry["visual"]==group[dr.bi.LOW]["visual_hash"] and entry["n"]==len(s)
            parent=dr.ref.check_anchors(full,old[key][1][0],gates)
            base=dr.ref.emit(dr.q.PARENT,full,fit[key][0][0],group)
            assert all(gates["p"][k]==v for k,v in base.items())
            risk=query(graphs[key],fit[key],full,s,parent,audit=not seen[key,role])
            data[key].append((item,risk,[group[act]["score"] for act in (dr.bi.LOW,dr.bi.HIGH)]))
            seen[key,role]+=1
    assert sum(seen.values())==12221 and len(seen)==54
    rows=[];summary=[]
    for key,g in graphs.items():
        samples,risk,acts=zip(*data[key],strict=True)
        raw,totals=report(key,g,samples,np.stack(risk,axis=-1),np.asarray(acts,float).T)
        rows.extend(raw);summary.extend(totals)
    assert len(rows)==sum(HIST[1:])
    for k in range(1,len(HIST)):
        group=[x for x in summary if x["k"]==k and x["product"]!="ALL"]
        totals={key:sum(x[key] for x in group) for key in group[0] if key not in ("dataset","product","k")}
        assert totals["subsets"]==HIST[k]
        assert totals["changed"]+totals["restored"]+totals["closed"]==HIST[k]
        assert totals["minimal"]<=totals["changed"]
        summary.append(dict(dataset="ALL",product="ALL",k=k,**totals))
    folder=path.parent/"out"
    folder.mkdir()
    output(folder,"sets",rows)
    output(folder,"summary",summary)
    dr.paired.write(folder/"summary.json",dict(parent=dr.q.PARENT,products=stamps,images=12221,
        single_witnesses=HIST[1],pair_witnesses=HIST[2],counts=HIST,new_forwards=0,
        maximums={key:g.depth for key,g in graphs.items()},totals=summary[-10:]))
    dr.paired.write(folder/"audit.json",dict(inputs=state["receipts"],samples=state["samples"],
                    outputs={p.name:sha(p) for p in folder.iterdir()}))


if __name__=="__main__":main(Path(sys.argv[1]))
