"""DINO20a. Identity and captured path audit plus isolated timing."""
import numpy as np
import torch
from accelerated.bench import stamp,timed
from common import save,expired
from evidence.verify import groups
from fastpixels import device_rgb,prepare,resize
from roles.data import load_rgb
from scorecard import read,parents,table
from smalltower.encoder import Small
from thincontext.layers import Sparse,block,schedule,PLANS
from timing import observe,stat


@torch.inference_mode()
def main(plans=PLANS,maker=Sparse):
    asset,curve,pixels=parents()[:3]
    assert read(pixels)["changed"]==0 and read(pixels)["n"]==506
    checks=[];times=[]
    with observe():
        tower=Small(asset)
        prepare([672,784,896])
        images=[(r["id"],device_rgb(load_rgb(r))) for p in ("bottle_cap","usb_adaptor") for r in groups(p)[0][:2]]
        for uid,im in images:
            a=resize(im,896)
            y=tower.network.embeddings(tower.normalize(a))
            baseline=tower.forward(tower.normalize(a),896,(12,))[12]
            for i,layer in enumerate(tower.network.encoder.layer):
                old=layer(y)[0]
                new=block(layer,y,"all")
                assert torch.equal(new,old)
                y=new
            assert torch.equal(tower.tap(y,896),baseline)
            checks.append(dict(id=uid,bits=True,blocks=12))
        for k,(s,m) in plans.items():
            expired()
            runner,setup=timed(lambda:maker(tower,s,m))
            ms=[];delta=[]
            for uid,im in images:
                a=resize(im,s)
                y=runner.encode(a)
                runner.input.copy_(a)
                z=runner.capture()
                assert torch.equal(y,z) and torch.isfinite(z).all()
                baseline=tower.forward(tower.normalize(a),s,(12,))[12]
                if m=="native":
                    assert torch.equal(z,baseline)
                delta.append(float(torch.nn.functional.cosine_similarity(z.float(),baseline.float(),dim=-1).mean()))
                for _ in range(5):
                    start=stamp()
                    runner.capture()
                    ms.append((stamp()-start)*1.e-6)
            times.append(dict(arm=k,side=s,**stat(ms),mean_cos=np.mean(delta),build=setup["seconds"]))
            print(k,times[-1]["mean_ms"],np.mean(delta),flush=True)
            del runner
    table("summary.csv",times)
    save("summary.json",dict(checked=checks,asset=asset,curve=curve,pixels=pixels,plans=plans,
         schedules={k:(schedule(m) if k in PLANS else [m]*12) for k,(s,m) in plans.items()},timings=times))


if __name__=="__main__":
    main()
