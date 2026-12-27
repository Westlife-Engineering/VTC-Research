"""DINO24b. Clamp source states and intervene only on selected outgoing K,V rows."""
import sys
import numpy as np
import torch
from common import OUT,expired,save,sha
from evidence.verify import groups
from propagation.swap import (EARLY,SIDE,RASTER,TAPS,top,regions,distance,donor)
from propagation.audit import load
from roles.data import load_rgb
from scorecard import parents,read,table
from smalltower.encoder import Small,digest
from smalltower.grid import Memory

ARMS = ("peak","radius")
FULL = ("send","matched","key","value","only10","only11","only12","nocls","direct")
LAST = FULL[:4]


def trajectory(model,r):
    x = model.network.embeddings(model.pixels(load_rgb(r),SIDE))
    out = {}
    for k,layer in enumerate(model.network.encoder.layer,1):
        x = layer(x)[0]
        if k>=9:
            out[k] = x
    return out


def kv(model,states):
    block = model.network.encoder.layer
    ans = {}
    for k in range(9,12):
        seq = block[k].norm1(states[k])
        att = block[k].attention.attention
        ans[k] = torch.stack([att.key(seq),att.value(seq)])
    return ans


def outgoing(model,base,start,idx,send,target,mode):
    x = base[start]
    for k in range(start,12):
        layer = model.network.encoder.layer[k]
        att = layer.attention.attention
        active = not mode.startswith("only") or mode==f"only{k+1}"
        hooks = []
        if active:
            for j,(name,projection) in enumerate((("key",att.key),("value",att.value))):
                if mode in ("key","value") and name!=mode:
                    continue
                def edit(_module,_input,y,value=send[k][j]):
                    return torch.index_copy(y,1,idx,value)
                hooks.append(projection.register_forward_hook(edit))
        try:
            y = layer(x)[0]
        finally:
            for h in hooks:
                h.remove()
        original = base[k+1]
        if mode=="direct":
            x = torch.index_copy(original,1,target,y.index_select(1,target))
        else:
            x = torch.index_copy(y,1,idx,original.index_select(1,idx))
            if mode=="nocls":
                x[:,0] = original[:,0]
    return x


def interventions(model,k,early,t,base,lookup,refs,projected,spots):
    target = torch.as_tensor(RASTER[t].reshape(-1),device="cuda")
    options = {}
    for arm in ARMS:
        idx,_,d,_,_ = donor(model,refs,k,base[k],spots[arm])
        src,send,norm = {},{},{}
        for j in range(k,12):
            src[j] = lookup[j].index_select(2,idx)
            send[j] = projected[d][j].index_select(2,idx)
            norm[j] = float((src[j].float()-send[j].float()).norm())
            assert norm[j]>0
        options[arm] = (idx,d,src,send,norm)
    cap = {j:min(options[a][-1][j] for a in ARMS) for j in range(k,12)}
    for arm,(idx,d,src,send,norm) in options.items():
        small = {}
        for j in range(k,12):
            if cap[j]==norm[j]:
                small[j] = send[j]
            else:
                small[j] = (src[j].float()+(send[j].float()-src[j].float())*(cap[j]/norm[j])).half()
        err = max(abs(float((small[j].float()-src[j].float()).norm())/cap[j]-1) for j in cap)
        assert err<.001
        assert torch.equal(outgoing(model,base,k,idx,src,target,"send"),base[12])
        for mode in (FULL if k==9 else LAST):
            x = outgoing(model,base,k,idx,small if mode=="matched" else send,target,mode)
            yield arm,mode,x,d,sum(norm.values()),sum(cap.values()),err


@torch.inference_mode()
def main(p):
    source,prior = parents()[:2]
    assert prior in read(source)["sources"] and read(prior)["product"]==p
    meta = read(prior)
    model = Small(meta["asset"])
    rows,h,_,refs = groups(p)
    rr = rows+h
    old,events,previous = load(prior,rr,refs)
    trajectories = [trajectory(model,r) for r in refs]
    projected = [kv(model,seq) for seq in trajectories]
    states = {j:torch.cat([z[j] for z in trajectories]) for j in EARLY}
    bank = Memory([model.tap(z[12],SIDE) for z in trajectories],SIDE)
    assert digest(bank.keys)==read(meta["source"],"half.672.json")["ref_keys"]["12"]
    from propagation.swap import ARMS as BEFORE
    info = {}
    for e in events:
        info[e["id"],int(e["depth"]),e["arm"]] = int(e["donor"])
    data = []
    output = []
    counts = {k:0 for k in EARLY}
    for i,r in enumerate(rr[16:]):
        expired()
        u = old[16+i]
        late = u[TAPS.index(12)]
        t = top(late.max(1))
        base = None
        for j,k in enumerate(EARLY):
            early = u[TAPS.index(k)].max(1)
            spots = regions(early,late.max(1),r["id"])
            if set(spots["peak"]) & set(t):
                continue
            counts[k] += 1
            if base is None:
                base = trajectory(model,r)
                assert np.array_equal(distance(model,bank,base[12]),late)
                lookup = kv(model,base)
            for arm,mode,x,d,raw,cap,err in interventions(model,k,early,t,base,lookup,states,projected,spots):
                assert d==info[r["id"],k,arm]
                m = distance(model,bank,x)
                selected = spots[arm]
                keep = np.ones(len(m),bool)
                keep[selected] = False
                assert np.array_equal(m[selected],late[selected])
                if mode=="send" and k==11:
                    assert np.array_equal(m[keep],previous[i,j,BEFORE.index(arm),keep])
                if mode=="direct":
                    keep[t] = False
                    assert np.array_equal(m[keep],late[keep])
                output.append(m)
                data.append(dict(id=r["id"],depth=k,arm=arm,mode=mode,donor=d,raw_norm=raw,
                            matched_norm=cap,error=err,sha256=sha(m.tobytes())))
        if i%50==0:
            print(p,i,counts,flush=True)
    assert len(output)==2*(len(FULL)*counts[9]+len(LAST)*counts[11])
    np.save(OUT/"maps.npy",np.stack(output),allow_pickle=False)
    table("details.csv",data)
    save("summary.json",dict(source=source,prior=prior,product=p,asset=meta["asset"],counts=counts,
          side=SIDE,arms=ARMS,modes=FULL,short=LAST,n=len(data),max_error=max(r["error"] for r in data),
          checks="B12 exact original replay, identity K/V replay, clamped cells and B11 exterior regression"))


if __name__=="__main__":
    main(sys.argv[1])
