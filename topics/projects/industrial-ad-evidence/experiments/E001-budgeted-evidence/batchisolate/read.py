"""PP01. Apply per-input causal matrices and check same-photo states after the last layer."""
from collections import defaultdict
import torch
from batchisolate.mask import MODES, mask
from batchlogic.design import prompts
from batchlogic.swap import ORDERS, ARMS
from common import expired, save
from engine import tensor_hash
from fruitqa.read import setup
from locofields.freeze import dump
from scorecard import parents, read
from slotqa.read import spatial
from temporalqa.freeze import image, restore
from temporalqa.reader import prepare, language, assemble, run_batch, WORDS, CAP


def decode(e, rd, batch, start, width, mode, states=None):
    n = batch[0]["text"]
    bias = mask(n, start, width, mode, e.device)[None, None].expand(len(batch), 1, n, n)
    calls = []

    def apply(module, args, kw):
        assert kw["use_cache"] and kw["attention_mask"].shape == (len(batch), n+len(calls))
        if not calls:
            assert kw["attention_mask"].all() and kw["inputs_embeds"].shape[:2] == (len(batch), n)
            assert all(torch.equal(kw["position_ids"][:, j:j+1], b["pos"]) for j,b in enumerate(batch))
            kw["attention_mask"] = bias
        else:
            assert kw["past_key_values"].get_seq_length() == n+len(calls)-1
        calls.append(1)
        return args, kw

    def collect(module, args, out):
        if len(calls) == 1 and states is not None:
            seg = out.last_hidden_state[0, start:start+3*(width+2)].view(3, width+2, -1)
            states.extend(tensor_hash(v) for v in seg)

    handles = [e.lm.register_forward_pre_hook(apply, with_kwargs=True), e.lm.register_forward_hook(collect)]
    try:
        y = run_batch(rd, batch)
    finally:
        for h in handles:
            h.remove()
    assert len(calls) == max(len(z["tokens"]) for z in y)
    return y


def layout(e, t, x, width):
    start = int(t["loc"][0])-1
    ids = t["ids"][0,x["keep"]][start:start+3*(width+2)].reshape(3,width+2)
    assert (ids[:,0] == e.model.config.vision_start_token_id).all()
    assert (ids[:,-1] == 151653).all() and (ids[:,1:-1] == e.model.config.image_token_id).all()
    assert torch.equal(x["pos"], t["pos"][:,:,x["keep"]])
    return start


def infer(e, rd, group, anchor, prior, verify):
    p = prepare(e, [image(r) for r in group["frames"]], "images", verify)
    ts = [language(e, p, prompts()[k], verify) for k in "123"]
    results, states = {}, {}
    for a in ARMS:
        expired()
        parts = [spatial(v, a) for v in p["visual"].reshape(3, 196, -1)]
        width = 196 if a == "full" else 49
        assert all(len(ix) == width and torch.equal(ix,parts[0][1]) for v,ix in parts)
        ix = torch.cat([part[1]+i*196 for i,part in enumerate(parts)])
        results[a], states[a] = {}, {}
        for order in ORDERS:
            v = torch.cat([parts[int(i)-1][0] for i in order])
            if order == "123":
                assert tensor_hash(v) == anchor[a]["content"]
            xx = [assemble(e,t,p,v,ix,False) for t in ts]
            start, = {layout(e,t,x,width) for t,x in zip(ts,xx,strict=True)}
            assert all(x["text"] == 55+3*width for x in xx)
            out = results[a][order] = {}
            for mode in MODES:
                if mode == "joint" and order != "123" and not verify:
                    continue
                hashes = [] if order == "123" else None
                y = decode(e,rd,xx[:2],start,width,mode,hashes) + decode(e,rd,xx[2:],start,width,mode)
                if mode == "joint":
                    assert y == prior[a][order]
                if hashes is not None:
                    assert len(hashes) == 3
                    states[a][mode] = hashes
                out[mode] = y
            if "joint" not in out:
                out["joint"] = prior[a][order]
    return dict(key=group["key"], outputs=results, states=states)


def audit(rows, queries):
    states = defaultdict(set)
    for row, q in zip(rows, queries, strict=True):
        for a in ARMS:
            for m in MODES:
                for i, frame in enumerate(q["frames"]):
                    states[a,m,i,frame["ticket"]].add(row["states"][a][m][i])
    stats = {}
    for a in ARMS:
        stats[a] = {}
        for m in MODES:
            counts = [sum(len(v) for (arm,mode,j,t),v in states.items() if (arm,mode,j) == (a,m,i))
                      for i in range(3)]
            assert counts[0] == 6 and (m != "segment" or counts == [6,6,6])
            stats[a][m] = counts
    return stats


@torch.inference_mode()
def main():
    ids = parents()
    freeze, weights, yellow, rest, swap, check = ids[:6]
    assert read(check)["inputs"][:2] == [freeze,swap] and read(check)["tests"] == 2
    assert read(swap)["inputs"][:4] == ids[:4] and read(check)["prompts"] == prompts()
    queries = restore(freeze,"queries")
    anchors = {r["key"]:r["arms"] for uid in (yellow,rest) for r in restore(uid,"outputs")}
    prior = restore(swap,"outputs")
    assert len(anchors) == len(queries) == 24
    e, rd = setup("7B",ids,WORDS)
    rows, colors = [], set()
    for q, r in zip(queries, prior, strict=True):
        assert q["key"] == r["key"]
        rows.append(infer(e,rd,q,anchors[q["key"]],r["outputs"],q["color"] not in colors))
        colors.add(q["color"])
        print(len(rows),rd.calls,flush=True)
    assert rd.calls == 2*2*(24*3*2+24+2*3)
    save("summary.json", dict(inputs=ids, n=len(rows), calls=rd.calls, replay=180, cap=CAP, modes=MODES,
         outputs=dump("outputs",rows), unique_states=audit(rows,queries), mapping=e.mapping,
         peak=[torch.cuda.max_memory_allocated(i) for i in range(2)]))


if __name__ == "__main__":
    main()
