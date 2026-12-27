"""Tie T01/T02 latency arms to all development scores, including neighboring scales."""
import argparse
import json
import numpy as np
import torch
from common import PRODUCTS, OUT, expired, metrics, paired, product_rows, save
from roles.data import load_rgb
from engine import Engine


@torch.inference_mode()
def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("product",choices=PRODUCTS)
    ap.add_argument("--sides",nargs="+",type=int,default=[504,560,588,616])
    a=ap.parse_args()
    splits=product_rows(a.product)
    sequence=splits["fit"]+splits["dev"]
    e=Engine()
    by=[]
    with (OUT/"predictions.jsonl").open("x") as f:
        for i,r in enumerate(sequence):
            expired()
            im=load_rgb(r)
            values={f"full@{s}":e.read(e.prepare(im,s)) for s in a.sides}
            record=dict(id=r["id"],role=r["role"],product=a.product,score=values)
            f.write(json.dumps(record,allow_nan=False)+"\n")
            f.flush()
            by.append(record)
            if i%10==0:
                print(i,len(sequence))
    paired(by,sequence)
    y=[r["label"] for r in splits["dev"]]
    tiny=[r["tiny"] for r in splits["dev"]]
    n=len(splits["fit"])
    scores={}
    for key in by[0]["score"]:
        z=np.array([x["score"][key]["score"] for x in by])
        scores[key],_=metrics(z[n:],y,tiny,z[:n])
    save("summary.json",dict(config=vars(a),arms=scores,peak_mib=torch.cuda.max_memory_allocated()/2**20))


if __name__=="__main__":
    main()
