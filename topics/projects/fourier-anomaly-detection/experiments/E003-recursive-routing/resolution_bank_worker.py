"""Create the new compact 22x22 normal library only. Do not write to R01 or R69."""
from safetensors.torch import save_file,load_file
import torch

from control import put, get
from frontend import Host
from runio import Shard
from support import check_refs
from resolution_assets import validate,files
from resolution_bank import build,validate as verify


@torch.inference_mode()
def main():
    ex=Shard()
    names=validate(ex.cfg,ex.f)[ex.i::ex.n]
    data=check_refs()
    host=Host()
    images=0
    saved=[]
    for j,name in enumerate(names):
        t,m=files(ex.w,name)
        raw,meta=build(host,name,data[name])
        verify(raw,meta,name,data[name])
        assert not t.exists() and not m.exists()
        save_file(raw,str(t))
        put(m,meta,new=True)
        del raw
        verify(load_file(str(t)),get(m),name,data[name])
        images+=len(data[name])
        saved.extend([t,m])
        ex.progress(rows=j+1,total=len(names),product=name,images=images,peak=torch.cuda.max_memory_allocated())
    ex.finish(saved,products=names,images=images)


if __name__=="__main__":
    main()
