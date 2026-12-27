"""R126. Require native, mask interventions, and unobserved request paths to agree."""
from contextlib import ExitStack

import torch

from control import append, digest
from frontend import Host
from mask_plan import ARMS, BASE, NATIVE, PROBES, opt, step
from mask_reuse import mask_mode, preflight
from mask_clock import MaskOnline
from mask_audit_verify import validate
from runio import Shard, product, rgb, rows, sha_tensor
from worker import balanced


def describe(engine, key, model, result):
    torch.cuda.synchronize()
    p, keep, _, _ = result
    active = p.query if keep is None else p.query[keep]
    assert active.shape == (576 if keep is None else 192, 3584)
    assert active.dtype == torch.bfloat16 and torch.equal(p.hidden[0,p.qpos] if keep is None else p.hidden[0,p.qpos[keep]], active)
    return engine.raw.describe(result, key, model), sha_tensor(active)


def audit(engine, host, image, key, model, policy):
    # No such hooks or mask reads in the production request.
    states = {}
    with ExitStack() as cleanup:
        for layer in (8,16,24,32):
            def capture(block, args, state, layer=layer):
                assert str(layer) not in states
                assert state.shape == (2304,1280) and state.dtype == torch.bfloat16
                states[str(layer)] = state
            cleanup.callback(host.vi.blocks[layer-1].register_forward_hook(capture).remove)
        with mask_mode(host, policy, audit=True) as proof:
            result = engine.raw.request(host, image, key, model)
    assert set(states)=={"8","16","24","32"}
    observation, active = describe(engine, key, model, result)
    return observation, active, {k:sha_tensor(x) for k,x in states.items()}, proof


def probe(engine, host, image, key, s, model):
    specs = [("native", model), ("reuse", opt(model))]
    if model in PROBES:
        specs.insert(1, ("bounds", step(model)))
    proofs = {}
    original = None
    for policy, name in specs:
        value, active, layers, proof = audit(engine, host, image, key, model, policy)
        if original is None:
            original = (value, active, layers)
        assert (value, active, layers) == original
        # Execute the actual clock path separately, with no audit observer.
        if name in ARMS:
            packet = engine.request(host, image, key, name)
            torch.cuda.synchronize()
            info = engine.describe(packet, key, name)
            receipt = info.pop("mask_record")
            bare = describe(engine, key, model, packet[0])
            assert info == value and bare == (value, active)
            del packet
        else:
            assert policy == "native" and name not in NATIVE
            receipt = None
            assert describe(engine, key, model, engine.raw.request(host, image, key, model)) == (value, active)
        proofs[policy] = dict(audit=proof, request=receipt, result=digest(value))
        assert not hasattr(host.vi,"_r126_mask_scope") and all("forward" not in vars(b.attn) for b in host.vi.blocks)
    # A fresh vanilla call after all interventions checks for leakage into the control.
    assert describe(engine, key, model, engine.raw.request(host,image,key,model)) == original[:2]
    return dict(id=s["id"], arm=model, role=s["role"], sha256=s["sha256"], original=original[0],
                active_sha=original[1], layer_sha=original[2], proofs=proofs, restored=digest(original[0]))


@torch.inference_mode()
def main():
    ex=Shard()
    validate(ex.cfg, ex.f)
    host=Host()
    identity=preflight(host)
    data=balanced(rows(ex.cfg["samples"]),ex.i,ex.n)
    log,meta=(ex.w/(stem+".jsonl") for stem in ("witness","products"))
    last=None
    for i,s in enumerate(data):
        key=product(s)
        if key != last:
            engine=MaskOnline(ARMS,[key],192,ex.cfg["extensions"])
            append(meta,dict(product=key, identity=identity,
                             library={a:engine.raw.meta[a][key] for a in BASE},
                             execution_payload_bytes=engine.execution_payload_bytes))
            last=key
        with rgb(s) as image:
            image.load()
            assert image.mode=="RGB"
            for model in BASE:
                append(log, probe(engine, host, image, key, s, model))
        assert preflight(host)==identity
        ex.progress(rows=i+1,total=len(data),id=s["id"],peak=torch.cuda.max_memory_allocated())
    calls=2*(2*len(BASE)+len(PROBES))+len(BASE)
    ex.finish([log,meta],arms=BASE,images=len(data),rows=len(data)*len(BASE),primary_forwards=len(data)*calls,
              id_hash=digest([s["id"] for s in data]))


if __name__=="__main__":
    main()
