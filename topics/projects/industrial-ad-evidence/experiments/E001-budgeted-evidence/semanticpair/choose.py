"""C12. Input the first two disjoint proposals from a single image."""
import json,time
import torch
from common import OUT,save,expired,sha,PRODUCTS,EXPAND
from scorecard import read,parents
from evidence.verify import load_map
from roles.data import load_rgb
from semanticpair.cards import crop,card,pair
from semanticpair.cross import Crossing
from semanticpair.choice import WORDS,CODES,candidates,primary_order,gaps,decode


class ChoiceReader(Crossing):
    def cache_text(self,image,word,code,base):
        # Construct a token-only comparison with the C11 red template. No extra answer.
        if (image.height,"red",code) not in self.cache:
            super().cache_text(image,"red",code,base)
        return super().cache_text(image,word,code,base)


@torch.inference_mode()
def main():
    audit,*sources = parents()
    prior = read(audit)
    assert not prior["partial"] and prior["n"]==286
    assert sorted(sources)==sorted(read(r)["parents"][2] for r in prior["runs"])
    model = ChoiceReader()
    start = time.monotonic()
    ids = []
    checks = 0
    with (OUT/"predictions.jsonl").open("x") as out:
        for p,source in zip(PRODUCTS+EXPAND,sources,strict=True):
            product,side,rows,h,g,names,maps = load_map(source)
            assert (product,side)==(p,392)
            d = {k:maps[:,names.index(f"{k}.raw.eight")] for k in (16,20)}
            for i in range(g["nfit"],len(rows)):
                expired()
                row = rows[i]
                assert row["role"]=="dev"
                uid = row["id"]
                win = candidates(d[16][i])
                order = primary_order(uid)
                rgb = load_rgb(row)
                a,b = [crop(rgb,w.tolist()) for w in win]
                u,v = pair(a,b,None,224)
                raw = {}
                verify = []
                hashes = {}
                for o in (order,-order):
                    image = card(u,v,o)
                    hashes[o] = sha(image.tobytes())
                    raw[o],check = model.observe(image,WORDS,CODES)
                    verify += check
                checks += len(verify)
                obs = decode(raw,order,model.labels)
                item = dict(product=p,id=uid,order=order,win=win.tolist(),obs=obs,raw=raw,verify=verify,hashes=hashes,
                            direct={k:gaps(v[i],win) for k,v in d.items()})
                print(json.dumps(item,allow_nan=False),file=out)
                ids.append(uid)
                if len(ids)%25==0:
                    out.flush()
                    print(p,len(ids),round(time.monotonic()-start,2),flush=True)
    assert len(set(ids))==len(ids)==506 and checks==4
    save("summary.json",dict(n=len(ids),queries=8*len(ids),checks=checks,sources=sources,audit=audit,
        peak_mib=torch.cuda.max_memory_allocated()/2**20,protocol=model.protocol(WORDS,CODES),
        allocation="Top 2x2 b16 total vs best non-overlapping runner-up. On tie retain first proposal."))
if __name__=="__main__":
    main()
