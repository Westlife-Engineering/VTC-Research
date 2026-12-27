"""C11a/b. Training normals only; no development manifests or score files."""
import json,sys,time
import numpy as np
import torch
from common import PRODUCTS,EXPAND,OUT,product_rows,expired,save,sha
from evidence.memory import build_bank,representation,reference_distance
from roles.data import load_rgb
from vision import prefix
from vision.grid import neighbors
from bias.exchange import propose
from semanticpair.reader import Reader
from semanticpair.cards import SIDES,AMPS,COLOUR,CODES,card,crop,pair,features
from scorecard import parents,read


@torch.inference_mode()
def main():
    selection = "--confirm" not in sys.argv
    if selection:
        assert parents()
        choices = [(s,k) for s in SIDES for k in AMPS]
        ix = range(4)
    else:
        cfg = read(parents()[0])
        assert cfg["passed"]
        choices = [tuple(cfg["selected"])]
        ix = range(4,16)
    start = time.monotonic()
    two = "--two" in sys.argv
    if two:
        from semanticpair.separate import Separate
        model = Separate()
    else:
        model = Reader()
    e = model.e
    far = neighbors(392,e.device)
    examples = checks = 0
    fitting = []
    with (OUT/"events.jsonl").open("x") as out:
        for p in PRODUCTS+EXPAND:
            expired()
            train = product_rows(p,"trainfit",("trainfit",))["trainfit"]
            refs = product_rows(p,"extra",("extra",))["extra"]
            assert len(train)==16 and len(refs)==8
            assert all(r["official_pool"]=="train" and not r["label"] for r in refs+train)
            assert len({r["id"] for r in refs+train})==24
            bank = build_bank(e,refs,392,layers=(16,),rep=("raw",))[16,"raw"]
            fitting.append(dict(product=p,train=[train[j]["id"] for j in ix],refs=[r["id"] for r in refs]))
            for j in ix:
                expired()
                row = train[j]
                rgb = load_rgb(row)
                state = prefix.advance(e,prefix.start(e,rgb,392),16)
                query = representation(state.raster(),"raw",14)
                heat = reference_distance(query,bank,far).amin(0).amax(-1).cpu().numpy()
                win = propose(heat,heat)[0]["hot"]
                patch = crop(rgb,win)
                for side,k in choices:
                    u,v = pair(patch,patch,k,side)
                    stats = features(u,v)
                    assert abs(stats["redblue"]-20*k)<1.e-8 and abs(stats["y_code"])<.2
                    for order in (1,-1):
                        image = card(u,v,order)
                        obs,verified = model.observe(image)
                        item = dict(product=p,id=row["id"],j=j,window=win,side=side,k=k,order=order,
                             hash=sha(image.tobytes()),verified=verified,obs=obs,**stats)
                        print(json.dumps(item,allow_nan=False),file=out)
                        checks += len(verified)
                        examples += len(obs)
                out.flush()
                print(p,j,examples,round(time.monotonic()-start,2),flush=True)
    assert examples==len(ix)*6*len(choices)*2*len(COLOUR)*len(CODES)
    assert checks==len(set(s for s,k in choices))*len(COLOUR)*len(CODES)
    save("summary.json",dict(parents=parents(),selection=selection,choices=choices,products=fitting,
        queries=examples,checks=checks,protocol=model.protocol(),peak_mib=torch.cuda.max_memory_allocated()/2**20,
        two=two,source="G08 single-image 2x2 hotspot. Only training normals and extra. Native input, split into two photos when indicated."))
if __name__=="__main__":
    main()
