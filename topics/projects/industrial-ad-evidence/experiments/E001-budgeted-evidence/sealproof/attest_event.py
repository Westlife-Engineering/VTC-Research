"""D65c. Reconstruct settings, delivery and sequence independent of the actor."""
import base64
from functools import lru_cache
import json
import numpy as np
from blind.guard import stable,digest,require
from dose.prefix import tangent,single,merge
from mapfusion.area import pixel_set
from sealproof.attestation import HEX

ARMS=("s672","s784","m392")
SIDE=dict(zip(ARMS,(48,56,56),strict=True))
FIELDS={"score","ix","alert","strict","center","shape","work","rounds","selection","latency","near","ordered","tap"}
DELIVERY=("center","shape","near","ordered","tap")
SHARED=("score","ix","alert","strict","selection")


def independent(batch,i,mode):
    bid=batch["batch"]
    result=[(bid,"support","all",q) for q in batch["ref"]]
    buffer=batch["train"]+batch["donors"]
    while len(buffer)<48:
        buffer.append(batch["train"][len(buffer)-len(batch["donors"])-16])
    sequence=sorted((digest(stable([bid,"setup",mode,j,q])),q) for j,q in enumerate(buffer))
    result+=[(bid,"sample","all",q) for _,q in sequence]
    ids=batch["dev"]
    if mode=="dense":
        for k in ("m392","s784","s672"):
            ordered=sorted((digest(stable([bid,k,q])),q) for q in ids)
            result+=[(bid,"dense",k,q) for _,q in ordered]
    else:
        require(mode in ("probe","live"),"mode")
        count=10 if mode=="probe" else len(ids)
        forward=[(ARMS[(i+j+j//3)%3],ids[j//3]) for j in range(3*count)]
        for phase,sequence in (("warm",forward[:30]),("forward",forward),("reverse",forward[::-1])):
            result.extend((bid,phase,k,q) for k,q in sequence)
    return result


def number(value):
    return type(value) is float and np.isfinite(value)


def score(value):
    return number(value) and -.00001<=value<=2.00001


def rank(values,corrected):
    # At these sizes the nominal/strict operating points are the second largest/largest.
    n=len(values)
    order=n+int(corrected)
    place=order-order//20
    return sorted(values)[place-1] if place<=n else None


def rules(b,values):
    require(set(values)==set(b["train"]+b["donors"]),"setup coverage")
    out={}
    for k in ARMS:
        train=[values[v][k] for v in b["train"]]
        donors=[values[v][k] for v in b["donors"]]
        require(all(map(score,train+donors)) and np.std(train)>1.e-8,"normal scores")
        out[k]=dict(mean=float(np.average(train)),sd=float(np.sqrt(np.var(train))),cut=rank(donors,False),strict=rank(donors,True))
    return out


def elapsed(measurement,setup):
    fields={"seconds","allocated_mib"} if setup else {"ms","cpu_ms"}
    require(set(measurement)==fields|{"peak_mib","reserved_mib"} and
            all(number(v) and v>0 for v in measurement.values()),"timing")
    require(measurement.get("allocated_mib",0)<=measurement["peak_mib"]<=measurement["reserved_mib"],"memory")


def confirm_selection(k,h):
    require(type(h) is str and HEX.fullmatch(h) and (h==digest(b""))==(k!="m392"),"selection hash")


def transaction(raw,step,item,mode,rid,h,rgb,rule):
    data=json.loads(raw)
    require(raw==stable(data)+b"\n","journal framing")
    require(set(data)=={"action","input","response","roundtrip_ms"},"unexpected transaction")
    bid,phase,k,q=item
    a=data["action"]
    e=data["input"]
    require(stable(e)==stable(dict(batch=bid,phase=phase,arm=k,ticket=q,ordinal=step,sent=rgb[q],received=rgb[q])),"event identity")
    request={"nonce":digest(stable([h,rid,mode,step,*item]))}
    if k=="all":
        request.update(op=phase)
    else:
        request.update(op="query",arm=k,dense=phase=="dense",rule=rule)
    require(stable(a)==stable(request),"stale command")
    src=data["response"]
    require(set(src)=={"binding","command","nonce","received","result"},"response schema")
    body=dict(command=digest(stable(request)),nonce=request["nonce"],received=rgb[q],result=src["result"])
    require(stable(src)==stable(dict(**body,binding=digest(stable(body)))),"response binding")
    rt=data["roundtrip_ms"]
    require(number(rt) and rt>0,"transport time")
    if k!="all":
        require(src["result"]["latency"]["ms"]<=rt,"implausible host timing")
    return data


def decode(value,dtype,shape):
    require(type(value) is str,"array payload")
    blob=base64.b64decode(value,validate=True)
    require(base64.b64encode(blob).decode("ascii")==value,"array encoding")
    x=np.frombuffer(blob,dtype=dtype)
    require(x.size==int(np.prod(shape)) and np.isfinite(x).all(),"array length or values")
    return x.reshape(shape)


@lru_cache(maxsize=5000)
def ordered(point,n,shape):
    if shape=="circle":
        return pixel_set(point,n,2048).astype("<i4").tobytes()
    axis=tangent(point,n)
    a,b=(single(i,n,axis) for i in point)
    return merge(a,b)[0][:2048].astype("<i4").tobytes()


def recenter(near,tap,peak,rule,n,head):
    z=(near.astype(float)-rule["mean"])/rule["sd"]
    v=z-z[:,4:5]
    offsets=np.array([divmod(i,3) for i in range(9)])-1
    def displacement(a):
        return (a@offsets)/np.maximum(a.sum(axis=1,keepdims=True),1.e-12)
    x=np.hstack([tap.astype(float),v/np.maximum(z.std(1,keepdims=True),1.e-9),v,
                 displacement(np.maximum(0,z-np.median(z,axis=1,keepdims=True))),
                 displacement(np.exp(z-z.max(axis=1,keepdims=True)))])
    pred=np.mean([x@w+c for w,c in zip(*head,strict=True)],axis=0)
    adjusted=np.rint(15*pred.clip(-.5,.5)).astype(int).clip(-7,7)
    yx=np.array([divmod(i,n) for i in peak])*15+7+adjusted
    return (yx[:,0]*(15*n)+yx[:,1]).tolist()


def result(v,k,dense,rule,head):
    n=SIDE[k]
    require(set(v)==FIELDS and score(v["score"]),"result schema")
    elapsed(v["latency"],False)
    confirm_selection(k,v["selection"])
    require(v["alert"] is (v["score"]>rule["cut"]),"alarm")
    flag=None if rule["strict"] is None else v["score"]>rule["strict"]
    require(v["strict"] is flag,"corrected alarm")
    steps=v["rounds"]
    require(type(steps) is int and steps in ((1,) if dense else (1,2,3)),"search rounds")
    work=n*n if dense else (0,64,320,n*n+320)[steps]+18*v["alert"]
    require(type(v["work"]) is int and v["work"]==work,"search work")
    peak=v["ix"]
    require(type(peak) is list and len(peak)==2 and all(type(i) is int and 0<=i<n*n for i in peak),"raster peaks")
    def distance(pair,m):
        a,b=pair
        return (a//m-b//m)**2+(a%m-b%m)**2
    require(distance(peak,n)*1024**2>(32*n)**2,"peak separation")
    if not dense and not v["alert"]:
        require(all(v[x] is None for x in DELIVERY),"negative delivery")
        return
    near=decode(v["near"],"<f4",(2,9))
    tap=decode(v["tap"],"<f2",(2,384))
    require(near[:,4].astype(float).mean()==v["score"],"neighborhood center")
    require(np.all(np.abs(np.linalg.norm(tap.astype(float),axis=1)-1)<.001),"tap norm")
    point=recenter(near,tap,peak,rule,n,head)
    require(stable(v["center"])==stable(point),"head reconstruction")
    shape="axis" if distance(point,15*n)*1024**2*np.pi>4096*(15*n)**2 else "circle"
    require(v["shape"]==shape,"ellipse")
    pixels=decode(v["ordered"],"<i4",(2048,))
    require(pixels.tobytes()==ordered(tuple(point),15*n,shape),"ordered original pixels")


def concordance(live,dense):
    fields=SHARED+(DELIVERY if live["alert"] else ())
    require(all(stable(live[k])==stable(dense[k]) for k in fields),"dense disagreement")
