"""T6b. Untimed byte proof for all authorized current dev inputs, including the threaded baseline."""
from concurrent.futures import ThreadPoolExecutor
import json
import numpy as np
from PIL import Image
import torch
from common import OUT,EXPAND,PRODUCTS,expired,product_rows,save,sha,P0_SHA,P1_SHA
from fastpixels import SIDES,prepare,device_rgb,resize
from fastpixels.probe import runtime
from roles.data import load_rgb
from timing import observe


def population():
    rows=[]
    for p in PRODUCTS+EXPAND:
        d=product_rows(p,"manifest" if p in PRODUCTS else "extension",roles=("dev",))["dev"]
        rows.extend(sorted(d,key=lambda r:sha(("M05/856/"+r["id"]).encode())))
    assert len(rows)==len(set(r["id"] for r in rows))==506
    return rows


class Four:
    def __init__(self):
        self.pool=ThreadPoolExecutor(4,thread_name_prefix="PIL4")

    def __call__(self,im,side):
        assert im.size==(1024,1024) and im.mode=="RGB" and side in SIDES and side%4==0
        jobs=[self.pool.submit(im.resize,(side,side//4),Image.Resampling.BICUBIC,(0,k,1024,k+256)) for k in range(0,1024,256)]
        out=Image.new("RGB",(side,side))
        for i,f in enumerate(jobs):
            out.paste(f.result(),(0,i*(side//4)))
        return out

    def close(self):
        self.pool.shutdown(wait=True)


@torch.inference_mode()
def main():
    rows=population()
    save("environment.json",runtime())
    different={s:{"gpu":0,"threads":0} for s in SIDES}
    n=0
    with observe(),(OUT/"checks.jsonl").open("x") as f:
        prepare()
        pool=Four()
        try:
            for j,r in enumerate(rows):
                expired()
                im=load_rgb(r)
                src=device_rgb(im)
                assert src.is_contiguous() and np.array_equal(src.cpu().numpy(),np.asarray(im))
                for s in SIDES:
                    original=im.resize((s,s),Image.Resampling.BICUBIC)
                    expected=np.asarray(original)
                    item=dict(product=r["product"],id=r["id"],side=s,bytes=expected.size,sha=sha(expected.tobytes()))
                    x=resize(src,s)
                    assert x.is_contiguous() and x.dtype==torch.uint8 and x.shape==expected.shape
                    for name,out in (("gpu",x.cpu().numpy()),("threads",np.asarray(pool(im,s)))):
                        changes=int(np.count_nonzero(expected!=out))
                        item[name]=dict(changed=changes,hash=sha(out.tobytes()),
                                        maximum=0 if changes==0 else int(np.abs(expected.astype(np.int16)-out).max()))
                        different[s][name]+=changes
                    print(json.dumps(item),file=f)
                    n+=1
                if j%25==0:
                    f.flush()
                    print(j,r["product"],n)
        finally:
            pool.close()
    assert n==4048
    save("summary.json",dict(sizes=SIDES,n=len(rows),requests=n,different=different,hashes=[P0_SHA,P1_SHA],
                             byte_count=sum(3*s*s for s in SIDES)*len(rows)))
    assert all(d["gpu"]==0 for d in different.values())


if __name__=="__main__":
    main()
