"""W04. Replicate direct M02 scores on the disjoint original fit pool only."""
import sys
import numpy as np
import torch
from torch.nn.functional import normalize
from common import PRODUCTS,EXPAND,OUT,expired,product_rows,parent_file,save,sha
from contrast.standalone import VisualOnly
from contrast.assets import REVISIONS
from contrast.score import load,NAMES
from evidence.verify import groups
from roles.data import load_rgb
from scorecard import parents,read
from synth.blocked import BlockBank
from vision import prefix

P=PRODUCTS+EXPAND
SPEC={392:20,672:23}


def h03_index(run):
    ids=read(run,"config.json")["parent_run_ids"][1:]
    assert len(ids)==6
    return {read(u,"design.json")["p"]:u for u in ids}


def original(p):
    fit=product_rows(p,"manifest" if p in PRODUCTS else "extension",roles=("fit",))["fit"]
    assert len(fit)==16 and all(not r["label"] and r["official_pool"]==("test" if p in PRODUCTS else "train") for r in fit)
    return fit


@torch.inference_mode()
def main():
    model=sys.argv[1]
    assert model in ("3B","7B")
    source,control,h03,_=parents()
    e=VisualOnly(source,model)
    idx=read(control)["index"]
    old=h03_index(h03)
    checks=[]
    info={}
    for p in P:
        rows,h,g,refs=groups(p)
        fit=original(p)
        assert len({r["group"] for r in refs+fit+rows+h})==len(refs+fit+rows+h)
        for side,depth in SPEC.items():
            expired()
            def encode(r):
                st=prefix.start(e,load_rgb(r),side)
                return prefix.advance(e,st,depth).raster()
            bank=normalize(torch.stack([encode(r) for r in refs]).float(),dim=-1)
            search=BlockBank(bank,7 if side==392 else 4)
            prior=idx[p][str(side)][model]
            assert read(read(prior,"design.json")["check"])["source"]==source
            name,s,m,pr,ph,_,x,_=load(prior)
            assert (name,s,m)==(p,side,model) and pr+ph==rows+h
            replay=search(encode(rows[0])).cpu().numpy()
            assert np.array_equal(replay,x[0,NAMES.index(f"b{depth}")])
            heat=[]
            for row in fit:
                expired()
                heat.append(search(encode(row)).cpu().numpy())
            heat=np.stack(heat)
            assert np.isfinite(heat).all() and heat.shape==(16,(side//28)**2)
            cross=None
            if model=="3B" and side==392:
                design=read(old[p],"design.json")
                assert design["ids"]==[r["id"] for r in rows+h+fit] and design["normal_banks"][0]==[r["id"] for r in refs]
                with np.load(parent_file(old[p],"arrays.npz"),allow_pickle=False) as f:
                    before=f["x"][-16:,design["depths"].index(depth),design["arms"].index("raw")]
                cross=float(np.max(abs(heat-before)))
                assert cross==0
            np.save(OUT/f"{p}-{side}.npy",heat,allow_pickle=False)
            info[f"{p}-{side}"]=dict(source=prior,sha=sha(heat.tobytes()),ids=[r["id"] for r in fit],
                                    refs=[r["id"] for r in refs],depth=depth,side=side)
            checks.append(dict(product=p,side=side,first_trainfit_same=True,h03_max_diff=cross))
            print(model,p,side,cross,flush=True)
            del search,bank,x
    save("summary.json",dict(model=model,revision=REVISIONS[model],maps=info,checks=checks,
                             nfit=96,language=False,peak_mib=torch.cuda.max_memory_allocated()/2**20))


if __name__=="__main__":
    main()
