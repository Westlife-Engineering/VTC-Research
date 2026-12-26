"""One isolated persistent service per function and physical GPU. No polling."""
import json
import sys
import os
import time
import traceback
from pathlib import Path
import torch
from .provenance import read, write, t0, elapsed


def main():
    role=sys.argv[1]
    from .frontend import backend
    start=time.perf_counter()
    info=backend()
    info['startup_ms']=1000*(time.perf_counter()-start)
    if role=='pixel':
        from .pixels import score
    elif role=='quality':
        from .frontend import quality
    elif role=='timer':
        from .frontend import timing
    print('E002_REPLY '+json.dumps(info),flush=True)
    for line in sys.stdin:
        params=json.loads(line)
        directory=Path(params['dir'])
        scratch=Path(params['scratch'])
        clock=t0()
        try:
            if params.get('smoke'):
                from .pilot import smoke
                smoke(directory)
            elif role=='quality':
                quality(directory,read(directory/'request.json'),scratch)
            elif role=='pixel':
                score(directory,scratch)
            elif role=='timer':
                timing(directory,read(directory/'request.json'))
            else:
                raise ValueError(role)
            torch.cuda.synchronize()
            torch.cuda.empty_cache()
            res=dict(ok=True,**info,**elapsed(clock))
        except BaseException:
            res=dict(ok=False,error=traceback.format_exc(),peak=torch.cuda.max_memory_allocated(),**info,**elapsed(clock))
            traceback.print_exc()
        write(directory/(role+'-worker.json'),res)
        print('E002_REPLY '+json.dumps(res),flush=True)
        if not res['ok']:
            return 1
    return 0


if __name__=='__main__':
    sys.exit(main())
