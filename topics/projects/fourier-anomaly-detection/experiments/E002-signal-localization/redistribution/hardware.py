"""One isolated CUDA preflight in each free physical slot. No image files."""
from __future__ import annotations
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import json
import os
import subprocess
import sys
import time

from signalops.provenance import HERE, ROOT, elapsed, new_id, sha, t0, write, read
from .space import guard


def smi(query):
    return subprocess.check_output(['nvidia-smi',query,'--format=csv,noheader,nounits'],text=True).strip()


def processes():
    rows = smi('--query-compute-apps=gpu_uuid,pid,used_memory')
    flags = {}
    for s in rows.splitlines():
        uuid, pid, _ = s.split(', ')
        flags.setdefault(uuid,set()).add(int(pid))
    return flags


def idle():
    busy = processes()
    selected = {}
    for row in smi('--query-gpu=index,uuid,name,memory.total,memory.free,utilization.gpu').splitlines():
        i,u,name,total,free,load = row.split(', ')
        if '2080 Ti' in name and int(total)==11264 and int(free)>10700 and int(load)<5 and not busy.get(u):
            selected[int(i)] = u
    if not selected:
        raise RuntimeError('no free Turing device')
    return selected


def backend_state():
    import torch
    assert torch.cuda.device_count()==1 and torch.cuda.get_device_capability()==(7,5)
    assert '2080 Ti' in torch.cuda.get_device_name() and 'sm_75' in torch.cuda.get_arch_list()
    assert torch.__version__=='2.4.1+cu121' and torch.version.cuda=='12.1'
    assert torch.get_default_dtype()==torch.float32 and not torch.is_autocast_enabled()
    assert not torch.backends.cuda.matmul.allow_tf32 and not torch.backends.cudnn.allow_tf32
    assert torch.backends.cudnn.deterministic and not torch.backends.cudnn.benchmark
    assert torch.backends.cuda.cufft_plan_cache.max_size==128 and torch.get_num_threads()==1
    return dict(arch=torch.cuda.get_device_capability(),driver=smi('--query-gpu=driver_version').splitlines()[0],
                build=torch.version.cuda,cudnn=torch.backends.cudnn.version(),tf32=False,
                autocast=False,default=str(torch.get_default_dtype()),cufft_cache=128,batch=1)


def probe(out):
    import torch
    from signalops.frontend import backend
    from signalops.pilot import test_windows, test_signal
    from expansion.pilot import test_search
    from .pixel import _rank
    clock = t0()
    info = backend()
    properties = backend_state()
    torch.cuda.reset_peak_memory_stats()
    values = torch.tensor([[0.,-0.,1.],[1.,0.,0.]],device='cuda')
    ids = torch.tensor([0,2],device='cuda')
    assert _rank(values,ids,(1,1))==_rank(values.cpu(),ids.cpu(),(1,1))
    constant = _rank(torch.zeros_like(values),ids,(1,1))
    assert all(x['auc']==.5 and x['top01']==.01 for x in constant)
    exact = test_search()
    transforms = test_signal()
    rank = test_windows()
    torch.cuda.synchronize()
    assert processes().get(info['gpu'])=={os.getpid()}
    write(out,dict(startup=info,device=properties,nearest=exact,signal=transforms,windows=rank,
                   pixel=constant,peak=torch.cuda.max_memory_allocated(),execution=elapsed(clock)))
    print('passed',info['gpu'],transforms['fft_error'],transforms['dct_error'],exact['error'])


def main():
    assert not os.environ['CUDA_VISIBLE_DEVICES']
    guard()
    stamp = new_id()
    folder = ROOT/'audits/hardware'/stamp
    folder.mkdir(parents=True)
    clock = t0()
    devices = idle()
    def test(pair):
        g,u = pair
        assert not processes().get(u)
        path = folder/f'gpu{g}.json'
        cmd = [sys.executable,'-B','-u','-m','redistribution.hardware',str(path)]
        start = t0()
        with (folder/f'gpu{g}.log').open('x') as f:
            result = subprocess.run(cmd,stdout=f,stderr=subprocess.STDOUT,
                env={**os.environ,'CUDA_VISIBLE_DEVICES':u},cwd=HERE)
        record = dict(cmd=cmd,gpu=g,uuid=u,rc=result.returncode,time=elapsed(start))
        if result.returncode==0:
            assert read(path)['startup']['gpu']==u
            record['receipt']=sha(path)
        print(g,u,result.returncode,record['time']['seconds'],flush=True)
        return record
    print(folder,devices,flush=True)
    with ThreadPoolExecutor(min(5,len(devices))) as pool:
        result = list(pool.map(test,devices.items()))
    status = 'passed' if all(r['rc']==0 for r in result) else 'failed'
    record = dict(status=status,attempt=stamp,execution=elapsed(clock),devices=devices,results=result,
                  builds={f.name:sha(f) for f in (ROOT/'build').glob('*.so')},code=sha(__file__),
                  env=sha(ROOT/'meta/pip.freeze'),gpu_hours=sum(r['time']['seconds'] for r in result)/3600)
    write(folder/'record.json',record)
    if status!='passed':
        raise RuntimeError(f'see {folder}')
    write(ROOT/'meta/hardware.json',record)


if __name__=='__main__':
    if len(sys.argv)==1:
        main()
    else:
        probe(Path(sys.argv[1]))
