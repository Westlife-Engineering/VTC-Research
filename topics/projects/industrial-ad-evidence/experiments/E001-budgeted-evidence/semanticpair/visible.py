"""C11e. Blind paired window proposal, RGB treatment, both orderings and both labels."""
import json,time,sys
import torch
from common import OUT,save,expired,sha,read_jsonl,parent_file
from scorecard import read,parents
from bias.exchange import propose,pair_table
from evidence.verify import load_map
from roles.data import load_rgb
from semanticpair.cards import crop,features,card,pair
from semanticpair.cross import Crossing
from semanticpair.design import WORDS,CODES,SHADES,blind_order


@torch.inference_mode()
def main():
    choice,base,source = parents()[:3]
    assert "LR.p.raw" in read(choice)["passed"]
    ref = read(base,"design.json")
    assert source==ref["source"]
    p,side,rows,h,g,names,heat = load_map(source)
    assert side==392 and p==ref["product"]
    proposal = heat[:,names.index("16.raw.eight")]
    table = pair_table(rows,h,g)
    allrows = rows+h
    old = read_jsonl(parent_file(base,"predictions.jsonl"))
    assert len(old)==len(table)
    smoke = "--smoke" in sys.argv
    ids_check = (0,len(table)-1)
    saved = {}
    if not smoke and len(parents())>3:
        old_smoke = read_jsonl(parent_file(parents()[3],"events.jsonl"))
        saved = {(r["j"],r["loc"],r["shade"],r["order"]):r for r in old_smoke if r["product"]==p}
    same = 0
    start = time.monotonic()
    model = Crossing()
    count = checks = 0
    peak = torch.cuda.max_memory_allocated()
    with (OUT/"events.jsonl").open("x") as out:
        for j,((typ,a,b),prior) in enumerate(zip(table,old,strict=True)):
            if smoke and j not in ids_check:
                continue
            expired()
            ids = [allrows[i]["id"] for i in (a,b)]
            assert (prior["kind"],prior["i"],[prior["a"],prior["b"]])==(typ,j,ids)
            ix,translated = propose(proposal[a],proposal[b])
            assert (ix,translated)==propose(proposal[b],proposal[a])==(prior["windows"],prior["translated"])
            rgb = [load_rgb(allrows[i]) for i in (a,b)]
            order = blind_order(ids)
            for loc in ("hot","mirror"):
                patches = [crop(r,ix[loc]) for r in rgb]
                checksums = [sha(r.tobytes()) for r in patches]
                for shade,offset in SHADES.items():
                    u,v = pair(*patches,offset,224)
                    measure = features(u,v)
                    for o in (order,-order):
                        image = card(u,v,o)
                        obs,verified = model.observe(image,WORDS,CODES)
                        row = dict(product=p,j=j,ids=ids,kind=typ,loc=loc,window=ix[loc],translated=translated,
                             hashes=checksums,order=o,primary=(o==order),shade=shade,offset=offset,obs=obs,
                             verified=verified,hash=sha(image.tobytes()),**measure)
                        if saved and j in ids_check:
                            assert row==saved[j,loc,shade,o]
                            same += len(obs)
                        print(json.dumps(row,allow_nan=False),file=out)
                        count += len(obs)
                        checks += len(verified)
                out.flush()
            peak = max(peak,torch.cuda.max_memory_allocated())
            print(p,j,len(table),count,round(time.monotonic()-start,2),flush=True)
    assert count==128*(2 if smoke else len(table)) and checks==8 and same==8*len(saved)
    save("summary.json",dict(product=p,parents=parents(),n=count//128,smoke=smoke,same=same,checks=checks,queries=count,
         peak_mib=peak/2**20,protocol=model.protocol(WORDS,CODES),main="hot.rgb.LR.p.p hashed image order",
         target="Compare visible versus matched C1 without visible annotation. Use G05 normal-normal placebo."))


if __name__=="__main__":
    main()
