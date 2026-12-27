"""PX02. Transfer four visual increments between permutations of the same options."""
import torch
from latejoin.core import mask,join,distance


SOURCES = ("full","mean","none")
ROUTES = tuple((align,what,base) for base in ("0","M") for align in ("own","letter","content")
                    for what in ("both","k","v")) + (("letter","raw","0"),("content","raw","0"),
                    ("letter","copy","0"),("content","copy","0"))
def name(a,w,b):
    return a+"."+w+"."+b


KEYS = SOURCES + tuple(name(*z) for z in ROUTES)


def rotate_half(v):
    a,b = v.chunk(2,dim=-1)
    return torch.cat((-b,a),dim=-1)


def apply_shift(x,cs):
    c,s = cs
    return x*c+rotate_half(x)*s


def coordinates(slots,views,mode):
    assert len(slots)==len(views)==2
    dst = [r["ends"] for r in slots]
    val = [v["options"] for v in views]
    assert set(val[0])==set(val[1]) and len(set(val[0]))==4
    assert sum(a!=b for a,b in zip(*val))==2
    assert all(len(set(c["ends"]))==4 and all(c["bare"]) and c["ends"][-1]==c["n"]-6 for c in slots)
    if mode=="own":
        src = dst
    elif mode=="letter":
        src = dst[::-1]
    elif mode=="content":
        src = [[dst[1-i][val[1-i].index(v)] for v in val[i]] for i in range(2)]
    else:
        raise ValueError(mode)
    return torch.tensor(dst),torch.tensor(src)


def native_trig(e,ll,tail,pos):
    # All text axes coincide. Obtain the very rotations used for text at the actual coordinates.
    ro = e.lm.layers[0].self_attn.rotary_emb if ll else e.lm.rotary_emb
    c,s = ro(tail.float(),pos)
    if not ll:
        assert pos.ndim==3 and pos.shape[0]==3 and torch.equal(pos[0],pos[1]) and torch.equal(pos[0],pos[2])
        assert torch.equal(c[0],c[1]) and torch.equal(c[0],c[2]) and torch.equal(s[0],s[1]) and torch.equal(s[0],s[2])
        c,s = c[0],s[0]
    assert c.shape==s.shape==(2,tail.shape[1],128)
    if not torch.allclose(c.square()+s.square(),torch.ones_like(s),atol=5.e-5):
        raise ValueError("Expected unit rotations on post-image tokens")
    return c,s


def indexer(dst,src,cos,sin,own=False):
    to = torch.arange(2,device=cos.device)[:,None]
    fr = to if own else to.flip(0)
    dst,src = dst.to(cos.device),src.to(cos.device)
    cc,sc = cos[to,dst],sin[to,dst]
    cp,sp = cos[fr,src],sin[fr,src]
    c = (cc*cp+sc*sp).unsqueeze(1)
    s = (sc*cp-cc*sp).unsqueeze(1)
    return to,fr,dst,src,c,s


def move(full,base,idx,what):
    out = []
    cached = {}
    for f,b in zip(full,base,strict=True):
        layer = []
        for i,(x,y) in enumerate(zip(f,b,strict=True)):
            if (i and what=="k") or (not i and what=="v"):
                layer.append(y[:,:,:-1])
                continue
            if x.device not in cached:
                cached[x.device] = tuple(t.to(x.device) for t in idx)
            to,fr,dst,src,c,s = cached[x.device]
            # Work transposed so advanced indexing returns (2,4,heads,dim).
            z = y.transpose(1,2)
            raw = x.transpose(1,2)[fr,src].float()
            inc = raw if what=="copy" else raw-z[fr,src].float()
            if not i and what!="raw":
                inc = apply_shift(inc.transpose(1,2),(c,s)).transpose(1,2)
            value = inc if what=="copy" else z[to,dst].float()+inc
            state = z[:,:-1].clone()
            state[to,dst] = value.to(y.dtype)
            layer.append(state.transpose(1,2))
        out.append(tuple(layer))
    return tuple(out)


def rebind(e,ll,forward,pre,w,tail,pos,banks,slots,views,old):
    n = tail.shape[1]
    results,states,checks = {},{},{}
    for a in SOURCES:
        k = w//4 if a=="mean" else w
        source = banks["M" if a=="mean" else "F"]
        state = tuple(tuple(t.expand(2,-1,-1,-1) for t in kv) for kv in source)
        see = list(range(n)) if a!="none" else []
        m = mask(tail,pre,k,pre+k,n,see).expand(2,-1,-1,-1)
        results[a],states[a] = forward(tail,pos,state,m,True)
        checks[a] = distance(results[a],old["arms"][a])
    pure = tuple(tuple(t[:,:,:pre] for t in kv) for kv in banks["F"])
    c,s = native_trig(e,ll,tail,pos)
    indexes = {a:indexer(*coordinates(slots,views,a),c,s,a=="own") for a in ("own","letter","content")}
    for a,what,b in ROUTES:
        mix = move(states["full"],states["mean" if b=="M" else "none"],indexes[a],what)
        photo = pure if b=="0" else banks["M"]
        z = 0 if b=="0" else w//4
        ctx = join(photo,mix,n-1)
        m = mask(tail,pre,z,pre+z+n-1,1,(0,)).expand(2,-1,-1,-1)
        tag = name(a,what,b)
        results[tag] = forward(tail[:,-1:],pos[...,-1:],ctx,m,False)[0]
        if a=="own" and what=="both":
            checks[tag] = distance(results[tag],old["arms"]["full.newline."+b])
    assert tuple(results)==KEYS
    assert max(v["max_error"] for v in checks.values())<.25
    return results,checks
