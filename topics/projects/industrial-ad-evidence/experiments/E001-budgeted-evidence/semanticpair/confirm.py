"""Further training normal controls, fixed LR register; recoding alternatives are diagnostics."""
import json,time
import torch
from common import PRODUCTS,EXPAND,OUT,product_rows,expired,save,sha
from evidence.memory import build_bank,representation,reference_distance
from roles.data import load_rgb
from vision import prefix
from vision.grid import neighbors
from bias.exchange import propose
from semanticpair.cards import COLOUR,card,crop,pair,features
from semanticpair.cross import Crossing
from semanticpair.listing import CONDITIONS
from scorecard import parents,read


@torch.inference_mode()
def main():
    select,control = parents()[:2]
    assert "LR.p.raw" in read(select)["passed"]
    old = read(control)
    chosen = {item["product"]:item for item in old["products"]}
    assert old["selection"] and old["two"]
    start = time.monotonic()
    model = Crossing()
    e = model.e
    far = neighbors(392,e.device)
    examples = checks = 0
    side,k = 224,6
    fitting = []
    with (OUT/"events.jsonl").open("x") as out:
        for p in PRODUCTS+EXPAND:
            expired()
            train = product_rows(p,"trainfit",("trainfit",))["trainfit"]
            refs = product_rows(p,"extra",("extra",))["extra"]
            assert len(train)==16 and len(refs)==8
            assert all(r["official_pool"]=="train" and not r["label"] for r in refs+train)
            assert all(len({r[field] for r in refs+train})==24 for field in ("id","group","file_sha256"))
            assert chosen[p]["train"]==[r["id"] for r in train[:4]]
            assert chosen[p]["refs"]==[r["id"] for r in refs]
            bank = build_bank(e,refs,392,layers=(16,),rep=("raw",))[16,"raw"]
            fitting.append(dict(product=p,train=[r["id"] for r in train[4:]],refs=[r["id"] for r in refs]))
            for j,row in enumerate(train[4:],4):
                expired()
                rgb = load_rgb(row)
                state = prefix.advance(e,prefix.start(e,rgb,392),16)
                query = representation(state.raster(),"raw",14)
                heat = reference_distance(query,bank,far).amin(0).amax(-1).cpu().numpy()
                win = propose(heat,heat)[0]["hot"]
                patch = crop(rgb,win)
                u,v = pair(patch,patch,k,side)
                stats = features(u,v)
                assert abs(stats["redblue"]-20*k)<1.e-8 and abs(stats["y_code"])<.2
                for order in (1,-1):
                    image = card(u,v,order)
                    obs,verified = model.observe(image,COLOUR,CONDITIONS)
                    item = dict(product=p,id=row["id"],j=j,window=win,side=side,k=k,order=order,
                            hash=sha(image.tobytes()),verified=verified,obs=obs,**stats)
                    print(json.dumps(item,allow_nan=False),file=out)
                    checks += len(verified)
                    examples += len(obs)
                out.flush()
                print(p,j,examples,round(time.monotonic()-start,2),flush=True)
    assert examples==72*2*36 and checks==36
    save("summary.json",dict(parents=parents(),selection=False,choices=[[side,k]],products=fitting,
        queries=examples,checks=checks,protocol=model.protocol(),peak_mib=torch.cuda.max_memory_allocated()/2**20,
        primary="LR.p.raw",two=True,source="Final 12 trainfit per product at fixed 224/k6, same G08 protocol."))
if __name__=="__main__":
    main()
