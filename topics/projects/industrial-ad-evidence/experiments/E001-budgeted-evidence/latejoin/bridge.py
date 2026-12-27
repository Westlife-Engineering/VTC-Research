"""PX. Cross where a question can see the photograph with what the last step can retrieve."""
import torch
from latejoin.core import mask,join,distance
from latejoin.markers import pick


SOURCES = ("full","mean","none","lex","newline")
# xy: x describes which donor read the image, y describes the rows passed to the last input token.
# Background 0 has no photograph. M keeps its own mean image and text.
TRANSFERS = [
    (x,role,"0") for x in ("full","lex","newline")
    for role in ("lex","newline","label","after","all","except_lex","except_newline")
] + [("full",role,"M") for role in ("lex","newline","label","after","all")]
def name(x,y,b):
    return x+"."+y+"."+b


KEYS = SOURCES + tuple(name(*spec) for spec in TRANSFERS)


def selectors(n,slots,device):
    assert len(slots)==2
    where = {}
    for group in ("lex","newline","label","after","all","except_lex","except_newline"):
        mask = torch.zeros((2,1,n-1,1),device="cpu",dtype=torch.bool)
        for row,c in enumerate(slots):
            assert c["n"]==n and all(c["bare"])
            assert all(i+1==j for i,j in zip(c["lex"],c["ends"],strict=True))
            if group=="all":
                mask[row] = True
            elif group.startswith("except_"):
                mask[row] = True
                mask[row,0,pick(c,group[7:]),0] = False
            else:
                ids = list(range(n-5,n-1)) if group=="after" else pick(c,group)
                assert len(set(ids))==4 and max(ids)<n-1
                assert n-6==c["ends"][-1]
                mask[row,0,ids,0] = True
        where[group] = mask.to(device)
    return where


def blend(left,right,flag):
    output = []
    by_device = {flag.device:flag}
    for a,b in zip(left,right,strict=True):
        line = []
        for x,y in zip(a,b,strict=True):
            assert x.device==y.device and x.shape==y.shape
            if x.device not in by_device:
                by_device[x.device] = flag.to(x.device)
            line.append(torch.where(by_device[x.device],x[:,:,:-1],y[:,:,:-1]))
        output.append(tuple(line))
    return tuple(output)


def cross(forward,pre,w,tail,pos,banks,slots,old,audit):
    n = tail.shape[1]
    states,results,checks = {},{},{}
    proof = selectors(n,slots,tail.device)
    for a in SOURCES:
        k = w//4 if a=="mean" else w
        source = banks["M" if a=="mean" else "F"]
        state = tuple(tuple(t.expand(2,-1,-1,-1) for t in kv) for kv in source)
        m = torch.cat([mask(tail,pre,k,pre+k,n,pick(c,a)) for c in slots])
        results[a],states[a] = forward(tail,pos,state,m,True)
        checks[a] = distance(results[a],old["arms"][a])
        assert checks[a]["max_error"]<.25
    pure = tuple(tuple(t[:,:,:pre] for t in kv) for kv in banks["F"])
    def answer(cached,bg):
        photo = pure if bg=="0" else banks[bg]
        k = photo[0][0].shape[2]-pre
        assert k in (0,w//4,w)
        ctx = join(photo,cached,n-1)
        m = mask(tail,pre,k,pre+k+n-1,1,(0,)).expand(2,-1,-1,-1)
        return forward(tail[:,-1:],pos[...,-1:],ctx,m,False)[0]
    for src,b in (("full","F"),("mean","M"),("none","0"),("lex","0"),("newline","0")):
        control = answer(states[src],b)
        checks["last."+src] = distance(control,results[src])
        assert checks["last."+src]["max_error"]<.5
    for x,y,b in TRANSFERS:
        mix = blend(states[x],states["none" if b=="0" else "mean"],proof[y])
        key = name(x,y,b)
        results[key] = answer(mix,b)
        if y=="all" and x in ("lex","newline"):
            checks["all."+x] = distance(results[key],results[x])
            assert checks["all."+x]==checks["last."+x]
    assert tuple(results)==KEYS
    if audit:
        for a in ("lex","newline"):
            state = blend(states["full"],states["none"],proof[a])
            other = blend(states["none"],states["full"],proof["except_"+a])
            assert all(torch.equal(x,y) for u,v in zip(state,other) for x,y in zip(u,v))
    return results,checks
