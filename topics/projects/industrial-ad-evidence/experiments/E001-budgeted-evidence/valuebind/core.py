"""RB. Rotate the visible answers and separately redirect the recipient's blind values."""
import torch

ALPHABET = "ABCD"
MODES = ("own","content","letter")
OFFSETS = (0,1,-1)
ROUTES = [(mode,"both",0) for mode in MODES] + [
    (mode,"k",s) for mode in MODES for s in OFFSETS]


def key(mode,component,offset):
    return f"{mode}.{component}.{offset}"


def views(first):
    def lines(opts):
        return "".join(f"{a}. {o}\n" for a,o in zip(ALPHABET,opts,strict=True))
    opts = first["options"]
    assert len(set(opts))==len(opts)==4 and first["prompt"].endswith(lines(opts))
    stem = first["prompt"][:-len(lines(opts))]
    return [dict(options=x,prompt=stem+lines(x)) for x in (opts,opts[-1:]+opts[:-1])]


def positions(slots,v,mode):
    assert mode in MODES and len(v)==len(slots)==2
    assert v[1]["options"]==v[0]["options"][-1:]+v[0]["options"][:-1]
    assert all(len(set(s["ends"]))==4 and all(s["bare"]) and s["ends"][-1]==s["n"]-6 for s in slots)
    dst = torch.tensor([s["ends"] for s in slots])
    if mode=="content":
        src = torch.tensor([[slots[1-i]["ends"][v[1-i]["options"].index(o)]
                             for o in v[i]["options"]] for i in range(2)])
    else:
        src = dst if mode=="own" else dst.flip(0)
    return dst,src


def redirect(cache,dst,offset):
    """The K at j now retrieves blind V from letter j+offset, without moving K."""
    assert offset in OFFSETS
    if not offset:
        return cache
    swapped = []
    indices = {}
    for k,v in cache:
        if v.device not in indices:
            indices[v.device] = (torch.arange(2,device=v.device)[:,None],dst.to(v.device))
        batch,index = indices[v.device]
        value = v.transpose(1,2).clone()
        value[batch,index] = value[batch,index.roll(-offset,1)]
        swapped.append((k,value.transpose(1,2)))
    return tuple(swapped)
