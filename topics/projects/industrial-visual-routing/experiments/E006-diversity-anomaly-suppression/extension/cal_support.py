"""Extension preparation. Check all normal inputs, estimate normal support and verify saved anchors."""
import os
import hashlib
import sys
import time
import fcntl
from pathlib import Path

import replay
from common6 import DS, R, cohort, keyset, require, put, hashfile, digest, run_dir
from contract6 import check, read_row, packet
from fleet6 import devices, is_free
from stage6 import read_index

HOME = R / 'extension/support'
SELF = Path(__file__).resolve()
ANCHORS = ('D1_neighbors_5', 'D1_neighbors_10', 'D2_slope_1p5', 'A3_mid_weight_0p75',
           'B_progress_linear_max_0p2', 'AN16', 'AP192')


def worker(g, folder):
    uid = os.environ['CUDA_VISIBLE_DEVICES']
    lock = (R/'extension'/f'g{g}.lock').open('a')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    from worker6 import Session, torch, validate_replay, trace_identity, compare_inputs
    from features6 import stable_neighbors
    import routes
    import numpy as np
    stamp = check()
    state = devices()[g]
    require(state['uuid']==uid and is_free(state), 'busy')
    put(folder/'binding.json', dict(time=time.time(), state=state, stamp=stamp, script=hashfile(SELF),
            physical=g, pid=os.getpid(), anchors=ANCHORS, launcher=hashfile(replay.__file__)))
    model = Session(stamp)
    with torch.inference_mode():
        for ds in DS:
            data = cohort(ds,'cal')[1]
            index = read_index('cal-'+ds, stamp)
            put(folder/(ds+'.json'),dict(rows=keyset(data[g::8]), parent=run_dir('cal-'+ds).name))
            for n in range(g,len(data),8):
                if (HOME/'stop').exists():
                    return
                if n//8%12==0:
                    state=devices()[g]
                    require(state['uuid']==uid and state['pids']==[os.getpid()],'concurrent use')
                begin=time.time()
                s=data[n]
                require(not s['gold'] and s['split']=='cal', 'only normal calibration')
                orig=read_row(index[s['id']])
                bank=model.load_bank(ds,s['category'])
                inp,mapping,blocks=model.vision(s)
                compare_inputs(s,mapping,model.history.get(s),bank)
                args=bank.features(inp.visual_tokens,blocks)
                native=routes.select_routes(**args,config_ids=ANCHORS)
                a0,val,idx=stable_neighbors(args['unit_merger'],bank.unit,k=1024)
                require(torch.equal(idx[:,:20],args['nn_indices']) and torch.equal(a0,args['a0']),
                        'inconsistent stable retrieval')
                # The number of distinct normal images contributing the closest k rows,
                # with the same ordering as the locked original D1.
                ix=(idx//576).cpu().numpy()
                support={}
                for k in (1,3,5,10,20,32,64,128,256,512,1024):
                    counts=1+np.count_nonzero(np.diff(np.sort(ix[:,:k],axis=1),axis=1),axis=1)
                    support[k]=[int(counts.sum()),int((counts==1).sum()),int((counts==len(bank.unit)//576).sum())]
                ref=args['reference16'].cpu().numpy()
                responses={}
                for a in ANCHORS:
                    order=native.orders[a]
                    require(order.tolist()==orig['outputs'][a]['selection_order'],'order drift')
                    out=model.forward(s,inp,a,order)
                    validate_replay(out,orig['outputs'][a],a)
                    responses[a]=dict(value=out['s'],sha=digest(out))
                trace_identity(model.engine,inp,model.base,mapping)
                put(folder/f'{ds}-{n:05}.json',dict(index=n,id=s['id'],category=s['category'],source=ds,
                    original=index[s['id']]['sha'],start=begin,end=time.time(),bank=bank.signature,
                    peak_allocated=torch.cuda.max_memory_allocated(),peak_reserved=torch.cuda.max_memory_reserved(),
                    top1024=hashlib.sha256(idx.to(torch.int32).cpu().numpy().tobytes()).hexdigest(),
                    verified=responses,reference16=packet(ref),support=support))
                if n//8%10==0:
                    print('verified',g,ds,n,len(data),time.time(),flush=True)


if __name__ == '__main__':
    if len(sys.argv)==1:
        replay.ROOT, replay.SELF = HOME, SELF
        replay.main()
    else:
        worker(int(sys.argv[1]),Path(sys.argv[2]))
