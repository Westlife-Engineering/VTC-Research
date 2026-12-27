"""PL01. One language report containing direction followed by endpoint instructions."""
import json
import sys
import time

from PIL import Image
import torch

from attentionqa.mass import group_indices, representation
from common import OUT, expired, parent_file, read_jsonl, save, sha
from engine import tensor_hash
from fruitqa.read import setup
from multitask.panel import rgb
from multitask.precision import recover
from pointqa.read import point_template
from scorecard import parents, read
from traceqa.panel import SIDE

PROMPT = ("This 392 by 392 pixel industrial photo has an elongated defect. "
          "Describe its main direction in the image and mark its two ends for inspection. "
          "Use one word: horizontal, vertical, falling (upper left to lower right) or "
          "rising (lower left to upper right). Give the endpoints in either order, using integer pixel "
          "coordinates from 0 to 391, origin top left, x rightwards and y downwards. "
          'Return only a JSON array ["direction", [x1, y1], [x2, y2]].')
ARMS = ("full","mean")
COPIES = ("repeat","tied","raster")
REDUCED = ("anchor","energy")
CAP = 48


def render(visual,arm):
    if arm in REDUCED:
        mean,ix = representation(visual,"mean")
        if arm=="anchor":
            return visual[ix],ix
        target = visual[group_indices(ix.device)].float().square().sum(-1).mean(1,keepdim=True).sqrt()
        unit = torch.nn.functional.normalize(mean.float(),dim=-1)
        v = (unit*target).half()
        assert (v.float().norm(dim=-1,keepdim=True)/target-1).abs().max()<.001
        assert (torch.nn.functional.normalize(v.float(),dim=-1)-unit).norm(dim=-1).max()<.001
        return v,ix
    if arm=="tied":
        v,ix = representation(visual,"raster")
        return v,(ix//28)*28 + (ix%14//2)*2
    return representation(visual,arm)


def items(rid):
    rows = read_jsonl(parent_file(rid,"panel.jsonl"))
    assert len(rows) == len({r["id"] for r in rows}) == len({r["rgb"] for r in rows}) == read(rid)["n"] == 20
    for r in rows:
        for turn in (0,1):
            yield r, turn


def frame(r,turn):
    im = rgb(r)
    assert sha(im.tobytes()) == r["rgb"]
    im = im.resize((SIDE,SIDE),Image.Resampling.BICUBIC)
    return im.transpose(Image.Transpose.ROTATE_270) if turn else im


@torch.inference_mode()
def main():
    model, *mode = sys.argv[1:]
    arms = {():ARMS, ("copies",):COPIES, ("reduced",):REDUCED}[tuple(mode)]
    ids = parents()
    e,rd = setup(model,ids,("A","B"))
    begin = time.monotonic()
    native = []
    scales = []
    old = read_jsonl(parent_file(ids[2],"routes.jsonl")) if mode else None
    with (OUT/"routes.jsonl").open("x") as file:
        for i,(r,turn) in enumerate(items(ids[0])):
            expired()
            im = frame(r,turn)
            p = e.prepare(im,SIDE,taps=(16,))
            repair = recover(e,p)
            t = point_template(e,p,im,PROMPT)
            row = dict(id=r["id"],turn=turn,rgb=sha(im.tobytes()),template=t["template"],repair=repair,arms={})
            if mode:
                prev = old[i]
                assert all(row[k]==prev[k] for k in ("id","turn","rgb","template","repair"))
                for base in ARMS:
                    v,ix = render(p["visual"],base)
                    assert tensor_hash(v)==prev["arms"][base]["content"] and ix.tolist()==prev["arms"][base]["positions"]
                means,anchors = v,ix
            for arm in arms:
                v,ix = render(p["visual"],arm)
                assert len(v) == len(ix) == (49 if arm in ("mean",*REDUCED) else 196)
                if arm in REDUCED:
                    assert torch.equal(ix,anchors)
                    scales.append(dict(arm=arm,scale=float(v.float().norm()/means.float().norm())))
                if arm in COPIES:
                    j = torch.arange(196,device=v.device)
                    bins = j//4 if arm=="repeat" else j//28*7+j%14//2
                    assert torch.equal(v,means[bins]) and torch.equal(ix,j if arm=="raster" else anchors[bins])
                name = "recovered" if repair and arm=="full" else arm
                a, = rd.run(p,[t],v,ix,name,(0,) if not i else (),CAP)
                if name=="full" and not i:
                    out = e.model.generate(input_ids=t["ids"],attention_mask=t["mask"],pixel_values=p["pixels"],
                        image_grid_thw=p["grid"],max_new_tokens=CAP,repetition_penalty=1.,do_sample=False,use_cache=True)
                    seq = out[0,t["ids"].shape[1]:].tolist()
                    native.append(dict(tokens=seq,identical=seq==a["tokens"]))
                row["arms"][arm] = dict(content=tensor_hash(v),positions=ix.tolist(),answer=a)
            print(json.dumps(row,allow_nan=False),file=file,flush=True)
            print(i+1,rd.calls,round(time.monotonic()-begin,1))
    assert rd.calls==40*len(arms) and len(native)==int(not mode) and all(c["top_match"] for c in rd.checks)
    save("summary.json",dict(inputs=ids,model=model,arms=arms,cap=CAP,prompt=PROMPT,checks=rd.checks,native=native,
         calls=rd.calls,scales=scales,peak=[torch.cuda.max_memory_allocated(i) for i in range(torch.cuda.device_count())]))


if __name__=="__main__":
    main()
