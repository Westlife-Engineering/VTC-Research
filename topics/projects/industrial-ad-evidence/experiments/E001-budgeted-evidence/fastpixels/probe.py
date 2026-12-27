"""T6a pilot. Compare CPU, Triton and actual Pillow pixels including boundaries."""
from hashlib import sha256
from pathlib import Path
import time
import numpy as np
import PIL
from PIL import Image,_imaging
import torch
import triton
from common import save,sha,product_rows
from fastpixels import SIDES,prepare,resize,device_rgb
from fastpixels.coeff import cpu,coefficients
from fastpixels.samples import fixtures
from roles.data import load_rgb
from timing import observe


def runtime():
    return dict(torch=torch.__version__,triton=triton.__version__,pillow=PIL.__version__,
                files={str(p):sha256(Path(p).read_bytes()).hexdigest() for p in
                       (Image.__file__,_imaging.__file__,triton.__file__)},
                coeff={s:dict(hash=sha(lo.tobytes()+w.tobytes()),taps=w.shape[1],
                              absmax=int(np.abs(w).sum(1).max())) for s in SIDES for lo,w in [coefficients(s)]})


@torch.inference_mode()
def main():
    codes=runtime()
    save("environment.json",codes)
    assert PIL.__version__=="12.3.0" and triton.__version__=="3.1.0"
    checks=[]
    items=list(fixtures())
    items.extend((r["id"],load_rgb(r)) for r in product_rows("bottle_cap",roles=("dev",))["dev"][:3])
    with observe():
        t=time.perf_counter()
        prepare()
        setup=time.perf_counter()-t
        for i,(name,im) in enumerate(items):
            dev=device_rgb(im)
            assert np.array_equal(dev.cpu().numpy(),np.asarray(im))
            for side in SIDES:
                original=im.resize((side,side),Image.Resampling.BICUBIC)
                gold=np.asarray(original)
                actual=resize(dev,side)
                assert actual.is_contiguous() and actual.shape==gold.shape and actual.dtype==torch.uint8
                host=actual.cpu().numpy()
                delta=host.astype(np.int16)-gold
                local=cpu(np.asarray(im),side) if i<5 else None
                row=dict(name=name,side=side,gold=sha(gold.tobytes()),device=sha(host.tobytes()),
                         cpu=sha(local.tobytes()) if local is not None else None,
                         changed=int(np.count_nonzero(delta)),abs_max=int(np.abs(delta).max()))
                checks.append(row)
                if not (row["changed"]==0 and (local is None or row["cpu"]==row["gold"])):
                    save("mismatch.json",checks)
                    raise ValueError(row)
            print(name,len(checks))
    save("checks.json",checks)
    save("summary.json",dict(cases=len(items),sizes=SIDES,checks=len(checks),changed=0,setup_s=setup,environment=codes))


if __name__=="__main__":
    main()
