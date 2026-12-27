"""G02. Same underlying NG acquisition, C1 with vs without a visible annotation.

Controls never enter the clean-normal bank or the operational false-positive count.
"""
import argparse
import json
import numpy as np
import torch
from common import OUT, PRODUCTS, EXPAND, expired, paired, parent_file, product_rows, read_jsonl, save
from engine import Engine
from vision.grid import get_maps, fields, neighbors
from roles.data import load_rgb


@torch.inference_mode()
def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("product",choices=PRODUCTS+EXPAND)
    a=ap.parse_args()
    masked=product_rows(a.product,"visibility",roles=("hidden",))["hidden"]
    normal=product_rows(a.product,"manifest" if a.product in PRODUCTS else "extension")
    previous=json.loads((OUT/"config.json").read_text())["parent_run_ids"][0]
    parents=json.loads(parent_file(previous,"summary.json").read_text())["index"][a.product]
    assert set(parents)=={"392","672","1008"}
    dev={r["id"]:r for r in normal["dev"]}
    assert len({q["matched_id"] for q in masked})==len(masked)
    assert all(q["object_anomalous"] and not q["label"] and dev[q["matched_id"]]["label"]
               and dev[q["matched_id"]]["group"]!=q["group"] for q in masked)
    engine=Engine()
    summary={}
    for side in [672,392,1008]:
        run=parents[str(side)]
        proto=json.loads(parent_file(run,"selection.json").read_text())
        assert proto["ids"]=={k:[r["id"] for r in v] for k,v in normal.items()}
        taps=proto["settings"]["layers"]
        channels=json.loads(parent_file(run,"channels.json").read_text())
        source=read_jsonl(parent_file(run,"predictions.jsonl"))
        paired(source,normal["fit"]+normal["dev"])
        replay={r["id"]:i for i,r in enumerate(source)}
        matrix=np.load(parent_file(run,"distances.npy"),allow_pickle=False)
        far=neighbors(side,engine.device)
        def encode(row):
            return engine.prepare(load_rgb(row),side,taps)
        refs=[fields(encode(r)) for r in normal["ref"]]
        bank={k:torch.stack([v[k] for v in refs]) for k in refs[0]}
        del refs
        ids,arrs=[],[]
        with (OUT/f"hidden-{side}.jsonl").open("x") as f:
            for i,row in enumerate(masked):
                expired()
                # Verify three visible controls via independent re-encoding.
                if i in {0, len(masked)//2, len(masked)-1}:
                    v=dev[row["matched_id"]]
                    j=replay[v["id"]]
                    p=encode(v)
                    assert engine.read(p)["score"]==source[j]["lm"]["score"]
                    assert np.array_equal(get_maps(fields(p),bank,far)[1],matrix[j])
                    del p
                p=encode(row)
                names,x=get_maps(fields(p),bank,far)
                assert names==channels
                record=dict(id=row["id"],matched_id=row["matched_id"],lm=engine.read(p),product=a.product,side=side)
                f.write(json.dumps(record,allow_nan=False)+"\n")
                f.flush()
                ids.append(record)
                arrs.append(x)
                del p
                if i%10==0:
                    print(side,i+1,len(masked))
        paired(ids,masked)
        np.save(OUT/f"hidden-{side}.npy",np.stack(arrs),allow_pickle=False)
        summary[side]=dict(parent=run,controls=3,n=len(masked),shape=list(np.stack(arrs).shape))
        del bank,arrs
    save("summary.json",dict(product=a.product,sizes=summary,peak_mib=torch.cuda.max_memory_allocated()/2**20))


if __name__=="__main__":
    main()
