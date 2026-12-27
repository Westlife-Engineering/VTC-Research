"""R140 fixed sampling patterns. One real score per arm, no learned gate or score reuse."""
from types import SimpleNamespace

import torch

from control import R, append, digest, get
from frontend import Host, prepare, audit_preparation, prompt_signature, read_cache, score
import phase_plan as p
from phase_verify import validate
from runio import Shard, product, rgb, rows, sha_tensor
from worker import balanced, get_cache, mask_evidence


def same(x, y):
    assert x.shape == y.shape and x.dtype == y.dtype and x.device == y.device
    assert torch.equal(x.contiguous().view(torch.uint8), y.contiguous().view(torch.uint8))


def read(host, prompt, arm, ids, start, audit):
    """Observe the main forward, from its first real hidden rows through the full projection."""
    keep = torch.tensor(ids, device=prompt.hidden.device, dtype=torch.long)
    norms = tuple(layer.input_layernorm for layer in host.lm.layers)
    assert len(norms) == len(set(map(id,norms))) == 28
    captured, visited, handles = [], [], []

    def see(module, args):
        assert len(visited) < 28 and module is norms[len(visited)]
        assert args[0].shape == (1,229,3584) and args[0].dtype == torch.bfloat16
        if not visited:
            captured.append(args[0].detach().clone())
        visited.append(len(visited))

    def projected(module, args, output):
        assert module is host.model.lm_head and len(visited) == 28
        assert output.shape == (1,229,152064) and output.dtype == torch.bfloat16
        visited.append("projection")
        # frontend.score may subsequently invoke an independent audit baseline.
        for handle in handles:
            handle.remove()

    try:
        for norm in norms:
            handles.append(norm.register_forward_pre_hook(see))
        handles.append(host.model.lm_head.register_forward_hook(projected))
        s, yes, no, pos = score(host, prompt, keep, audit=audit)
        assert visited == [*range(28),"projection"]
    finally:
        for handle in handles:
            handle.remove()
    x, = captured
    assert x.shape == (1, 229, 3584) and x.dtype == torch.bfloat16
    assert pos.shape == (3, 1, 229) and pos.dtype == torch.long
    active = x[0, start:start+192]
    same(active, prompt.query.index_select(0, keep))
    same(x[:, :start], prompt.hidden[:, :start])
    same(x[:, start+192:], prompt.hidden[:, start+576:])
    return dict(arm=arm, action=arm, readout_arm=arm, branch="single", steps=0, x=None, k=192,
                selected=ids, order=ids, layers=28, projected=229,
                position_hash=sha_tensor(pos), active_sha=sha_tensor(active),
                score=s, yes=yes, no=no)


def execute(host, prompt, audit):
    sig = prompt_signature(prompt)
    assert prompt.ref_n == 0 and sig["n"] == 576 and sig["text_rows"] == 37
    assert sig["grid"] == [24,24] and (prompt.mask == 1).all()
    start = int(prompt.qpos[0])
    assert 0 < start < 37 and (prompt.qpos.diff() == 1).all()
    assert torch.equal(prompt.qpos, torch.where(prompt.inputs[0] == 151655)[0])
    same(prompt.hidden[0, prompt.qpos], prompt.query)
    names = p.ARMS + ([p.NATIVE] if audit else [])
    outputs = []
    for arm in names:
        r = read(host, prompt, arm, p.POSITIONS[arm], start, audit)
        outputs.append(dict(**sig, **r))
    assert sig == prompt_signature(prompt)
    return outputs


@torch.inference_mode()
def main():
    ex = Shard()
    cfg = ex.cfg
    validate(cfg)
    audit = cfg["audit"]
    data = balanced(rows(cfg["samples"]), ex.i, ex.n)
    cache = get_cache(cfg["reference_run"])
    host = Host()
    meta = {}
    log = ex.w/"predictions.jsonl"
    witness = ex.w/"uniform.jsonl"
    for i, sample in enumerate(data):
        sid, name = sample["id"], product(sample)
        if name not in meta:
            bank = get(R/"bank"/name/"verified.json")
            meta[name] = SimpleNamespace(source_sha=bank["files"]["bank.safetensors"]["sha"])
        rec = cache[sid]
        assert sample["sha256"] == rec["image"]
        cached, fields = read_cache(host, meta[name], sid, rec["file"])
        assert prompt_signature(cached) == rec["signature"]
        del fields
        if audit:
            with rgb(sample) as image:
                prompt = prepare(host, image, check=True)
                audit_preparation(host, prompt, image)
            for k in ("hidden","query","inputs","pos","mask","qpos"):
                same(getattr(prompt,k), getattr(cached,k))
        else:
            prompt = cached
        results = execute(host, prompt, audit)
        for r in results:
            path = witness if r["arm"] == p.NATIVE else log
            append(path, dict(id=sid, role=sample["role"], sha256=sample["sha256"],
                              cache_sha=rec["file"], **r, **mask_evidence(sample,r["selected"])))
        if i == 0 or (i+1)%10 == 0 or i+1 == len(data):
            ex.progress(rows=i+1, total=len(data), id=sid, predictions=(i+1)*len(p.ARMS),
                        primary_forwards=(i+1)*len(results), peak=torch.cuda.max_memory_allocated())
        del prompt, cached
    n = len(data)
    count = n*(len(p.ARMS)+int(audit))
    ex.finish([log,witness] if audit else [log], arms=p.ARMS, audit=audit,
              images=n, rows=n*len(p.ARMS), primary_forwards=count,
              uniform_checks=n*int(audit), extra_forwards=count*int(audit),
              id_hash=digest([s["id"] for s in data]))


if __name__ == "__main__":
    main()
