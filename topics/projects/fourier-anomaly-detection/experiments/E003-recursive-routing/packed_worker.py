"""R138. Read each algorithm from RGB with a frozen normal library and packed local SDPA."""
import torch

from control import append, digest
from frontend import Host
from packed_clock import PackedOnline
from packed_plan import BASE, ARMS, QUALITY, packed, reuse, base
from packed_verify import validate
from packed_window import preflight
from runio import Shard, rows, rgb, sha_tensor, product
from worker import balanced, mask_evidence


def checked(packet):
    p, keep, _, _ = packet
    rows = p.query if keep is None else p.query[keep]
    pos = p.qpos if keep is None else p.qpos[keep]
    assert rows.shape == (576 if keep is None else 192,3584) and rows.dtype==torch.bfloat16
    assert torch.equal(rows.contiguous().view(torch.uint8),p.hidden[0,pos].contiguous().view(torch.uint8))
    actual=packet[3][-1]
    assert p.qpos.shape==(576,) and p.pos.shape==(3,1,613)
    live=p.inputs[0]!=151655
    assert torch.equal(torch.where(~live)[0],p.qpos)
    live[pos]=True
    expected=p.pos[:,:,live]
    assert actual.shape==expected.shape==(3,1,37+len(rows))
    assert actual.dtype==expected.dtype==torch.long and torch.equal(actual,expected)
    return sha_tensor(rows)


def request(engine,host,image,key,arm,*,audit=False):
    resp = engine.request(host,image,key,arm,audit=audit)
    torch.cuda.synchronize()
    return engine.describe(resp,key,arm),checked(resp[0])


def probe(engine,host,image,key,a):
    """Verify the overlay itself, the timed entry and a fresh unmodified entry."""
    model = base(a)
    parent, h = request(engine,host,image,key,reuse(model))
    observed, hid = request(engine,host,image,key,a,audit=True)
    audit = observed.pop("mask_record")
    value, active = request(engine,host,image,key,a)
    short = dict(value)
    short.pop("mask_record")
    assert hid==active and digest(observed)==digest(short)
    restored = engine.raw.request(host,image,key,model)
    torch.cuda.synchronize()
    bare = engine.raw.describe(restored,key,model)
    raw = dict(parent)
    raw.pop("mask_record")
    assert checked(restored)==h and digest(raw)==digest(bare)
    return value,active,dict(parent=parent,parent_hidden=h,restored=digest(bare),
                             audited=digest(observed),audited_hidden=hid,attention=audit)


@torch.inference_mode()
def main():
    ex = Shard()
    cfg = ex.cfg
    validate(cfg,ex.f)
    audit = cfg["audit"]
    data = balanced(rows(cfg["samples"]),ex.i,ex.n)
    host = Host()
    identity = preflight(host)
    path, meta = (ex.w/(name+".jsonl") for name in ("predictions","products"))
    last = None
    for i,s in enumerate(data):
        key = product(s)
        if key != last:
            engine = PackedOnline(ARMS,[key],192,cfg["extensions"])
            append(meta,dict(product=key,identity=identity,library={a:engine.raw.meta[a][key] for a in BASE},
                             execution_payload_bytes=engine.execution_payload_bytes))
            last = key
        with rgb(s) as image:
            image.load()
            assert image.mode=="RGB"
            for arm in QUALITY:
                if audit:
                    value,active,proof = probe(engine,host,image,key,arm)
                else:
                    value,active = request(engine,host,image,key,arm)
                    proof = None
                append(path,dict(id=s["id"],role=s["role"],arm=arm,sha256=s["sha256"],active_sha=active,
                                 check=proof,**value,**mask_evidence(s,value["selected"])))
        if i==0 or (i+1)%10==0 or i+1==len(data):
            assert preflight(host)==identity
            ex.progress(rows=i+1,total=len(data),id=s["id"],peak=torch.cuda.max_memory_allocated())
    ex.finish([path,meta],arms=QUALITY,images=len(data),rows=len(data)*len(QUALITY),
              primary_forwards=len(data)*len(QUALITY)*(4 if audit else 1),id_hash=digest([s["id"] for s in data]))


if __name__=="__main__":
    main()
