"""G01. Which original predictions actually depend on the background corners?

These interventions use only the first reference and blind donor permutations.
Never inspect a label, path metadata, or mask to select a donor or a region.
"""
import argparse
import json
import numpy as np
import torch
from PIL import Image
from common import PRODUCTS, EXPAND, OUT, expired, paired, product_rows, read_jsonl, parent_file, save, sha
from engine import Engine
from roles.data import load_rgb
from vision.grid import normal_scores, neighbors


def stencil(side=96, feather=16):
    # Weight 1 right through the physical border, taper near the interior seam only.
    u=np.arange(side)
    v=np.clip((side-1-u)/feather,0,1)
    v=(1-np.cos(np.pi*v))*.5
    alpha=np.zeros((1024,1024),dtype=np.uint8)
    alpha[:side,:side]=np.rint(255*np.outer(v,v)).astype(np.uint8)
    alpha=np.maximum(alpha,alpha[::-1])
    alpha=np.maximum(alpha,alpha[:,::-1])
    assert alpha[side:,side:][0,0]==0 and alpha[0,0]==255
    return Image.fromarray(alpha)


def chain(rows, count):
    assert count < len(rows)
    tables=[]
    # Deterministic independent permutations with rejected fixed points. Labels are never consulted.
    for i in range(count):
        order=sorted(range(len(rows)),key=lambda j:sha(f"G01/{i}/{rows[j]['id']}".encode()))
        link={j:v for j,v in zip(order,order[1:]+order[:1])}
        assert all(j!=v for j,v in link.items()) and len(set(link.values()))==len(rows)
        tables.append(link)
    return tables


def features(p):
    return {"b16p":p["blocks"][16],"b24p":p["blocks"][24],
            "b16c":p["blocks"][16].float().mean(1),"m":p["visual"]}


@torch.inference_mode()
def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("product",choices=PRODUCTS+EXPAND)
    ap.add_argument("--donors",type=int,default=3)
    a=ap.parse_args()
    data=product_rows(a.product, "manifest" if a.product in PRODUCTS else "extension")
    source=json.loads((OUT/"config.json").read_text())["parent_run_ids"][0]
    manifest=json.loads(parent_file(source,"selection.json").read_text())
    assert manifest["settings"]["side"]==672
    assert manifest["ids"]=={k:[r["id"] for r in v] for k,v in data.items()}
    dense=read_jsonl(parent_file(source,"predictions.jsonl"))
    paired(dense,data["fit"]+data["dev"])
    dim=json.loads(parent_file(source,"channels.json").read_text())
    orig=np.load(parent_file(source,"distances.npy"),allow_pickle=False)
    ctrl={v["id"]:(v["lm"]["score"],orig[i]) for i,v in enumerate(dense)}
    e=Engine()
    far=neighbors(672,e.device)
    def encode(im):
        return e.prepare(im,672,(16,24))
    reference=load_rgb(data["ref"][0])
    ref=[features(encode(load_rgb(r))) for r in data["ref"]]
    bank={k:torch.stack([d[k] for d in ref]) for k in ref[0]}
    alpha=stencil()
    def read(im):
        prep=encode(im)
        result=e.read(prep)
        fields=features(prep)
        heat=torch.stack([normal_scores(x,bank[key],far)[:,1].amin(0).amax(-1)
                          for key,x in fields.items()]).cpu().numpy()
        assert np.isfinite(heat).all()
        return result["score"], heat
    names=list(bank)
    idx=[dim.index(k+".near") for k in names]
    variants=["original","fixed","only"]+[f"swap{i}" for i in range(a.donors)]
    save("design.json",dict(config=vars(a), variants=variants, names=names, parent=source,
                            alpha=sha(alpha.tobytes()),reference_id=data["ref"][0]["id"]))
    maps=[]
    records=[]
    with (OUT/"predictions.jsonl").open("x") as f:
        for role in ["fit","dev"]:
            rows=data[role]
            donors=chain(rows,a.donors)
            pictures=[load_rgb(r) for r in rows]
            for i,row in enumerate(rows):
                expired()
                rgb=pictures[i]
                assert rgb.size==(1024,1024)
                signal, heat=ctrl[row["id"]]
                query=[rgb,Image.composite(reference,rgb,alpha),Image.composite(rgb,reference,alpha)]
                query.extend(Image.composite(pictures[d[i]],rgb,alpha) for d in donors)
                lm={"original":signal}
                batch=[heat[idx]]
                # Exact rerun verifies parent-path equivalence at both ends and middle of each block.
                if i in {0,len(rows)//2,len(rows)-1}:
                    direct, verify=read(rgb)
                    assert direct==signal and np.array_equal(verify,batch[0]), (i,signal,direct,abs(verify-batch[0]).max())
                for key,input_im in zip(variants[1:],query[1:],strict=True):
                    val,arr=read(input_im)
                    lm[key]=val
                    batch.append(arr)
                maps.append(np.stack(batch))
                r=dict(id=row["id"],role=role,product=a.product,donors=[rows[d[i]]["id"] for d in donors],lm=lm)
                records.append(r)
                f.write(json.dumps(r,allow_nan=False)+"\n")
                f.flush()
                if i%10==0:
                    print(role,i+1,len(rows),torch.cuda.max_memory_allocated()/2**20)
            paired(records[-len(rows):],rows)
            del pictures
    cube=np.stack(maps)
    assert cube.shape==(len(records),len(variants),len(bank),576)
    np.save(OUT/"maps.npy",cube,allow_pickle=False)
    save("summary.json",dict(n=len(records),original_checks=6,shape=list(cube.shape),
                              product=a.product, variants=variants,peak_mib=torch.cuda.max_memory_allocated()/2**20))


if __name__=="__main__":
    main()
