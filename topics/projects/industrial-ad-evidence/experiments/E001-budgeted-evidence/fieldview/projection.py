"""FOV1b. Geometric controls. All coordinates use original pixel centers."""
import csv
import numpy as np
from common import parent_file,sha
from evidence.verify import groups,mask_cells,mask_pixels
from fieldview.encode import UNITS,INPUTS,WIDE,HIGH,SHIFT,TAP
from peakspace.peaks import select,get,coords,Peak
from phasegrid.score import split
from scorecard import read
from smalltower.score import load,TAPS


def mask(records,span,n):
    assert span in (HIGH,WIDE,1024)
    if span==1024:
        return mask_cells(records,n)
    area = []
    for r in records:
        y,x = mask_pixels(r["mask_path"],r["mask_sha256"])
        assert len(x)==r["mask_pixels"]
        u,v = [((2*j.astype(int)+1-(1024-span))*n)//(2*span) for j in (y,x)]
        inside = (u>=0)&(u<n)&(v>=0)&(v<n)
        area.append(np.bincount(u[inside]*n+v[inside],minlength=n*n))
    return np.stack(area)


def choose(x,span,n,mode):
    if mode=="g2":
        return select(x,n,"g2")
    assert mode=="physical"
    first = x.argmax(1)
    y,u = coords(n)
    d2 = (y-y[first,None])**2+(u-u[first,None])**2
    second = np.where(d2*span**2>(32*n)**2,x,-np.inf).argmax(1)
    ix = np.stack([first,second],axis=1)
    values = get(x,ix)
    if span==1024:
        assert np.array_equal(ix,select(x,n,"far32").positions)
    return Peak(values.astype(float).mean(1),ix,values[:,1],None,n*n)


def center(x):
    width = WIDE//28
    k = SHIFT//2
    v = x.reshape(len(x),width,width,4)
    return v[:,k:-k,k:-k].reshape(len(x),-1,4)


def inputs(run,p):
    info = read(run)
    rows,h,g,refs = groups(p)
    ids = [r["id"] for r in rows+h]
    assert info["ids"]==ids and info["refs"]==[r["id"] for r in refs]
    assert info["patch_max"]==info["patch_count"]==0
    assert info["levels"]==list(TAP) and info["inputs"]==list(INPUTS)
    checks = {(r["id"],r["mode"]):r["sha"] for r in
              csv.DictReader(parent_file(run,"checks.csv").open())}
    data = {}
    for k in UNITS:
        a = np.load(parent_file(run,k+".npy"),allow_pickle=False)
        assert all(sha(v.tobytes())==checks[i,k] for v,i in zip(a,ids,strict=True))
        data[k] = a
    curve = read(info["curve"])
    def maps(s):
        job = curve["index"][p][str(s)]
        cfg = read(job,"design.json")
        assert cfg["ids"]==ids and cfg["refs"]==info["refs"]
        return load(job,"half",s)[:,:,cfg["support"].index("global")]
    low = split(maps(280)[:,TAPS.index(12)],280)
    high = maps(HIGH)
    data["scale"] = high[:,[TAPS.index(j) for j in TAP]]
    return rows,h,g,ids,low,data


def fields(data,level):
    j = TAP.index(level)
    yield "scale",1024,HIGH//14,split(data["scale"][:,j],HIGH)
    for i,source in enumerate(INPUTS):
        for kind in ("crop","position"):
            yield source+"."+kind,HIGH,HIGH//14,split(data[kind][:,i,j],HIGH)
        z = data["wide"][:,i,j]
        assert np.all(z[:,0]>=z[:,1])
        for k,readout in enumerate(("inner","whole")):
            small = center(z[:,k])
            yield source+".center_"+readout,HIGH,HIGH//14,split(small,HIGH)
            yield source+".wide_"+readout,WIDE,WIDE//14,split(z[:,k],WIDE)
