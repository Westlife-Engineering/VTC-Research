"""Fresh B1 language calls for the optional KSDD2 development continuation."""
import hashlib
import os
from pathlib import Path
from time import time, perf_counter

import numpy as np
import torch

import features6
from common6 import digest, keyset, load, put, require, verify_entry
from contract6 import read_row, recover, save_row, unpack
from stage6 import read_index
from worker6 import Session, compare_inputs, trace_identity, trace_positions, validate_replay
import wide_plan as w
import wide_routes
import stages


def selections(x,bank,spec,ref,previous):
    u=features6.normalize(x)
    require(bank.shape==(18432,u.shape[1]),'expected 32 references')
    a0,dist,ix=features6.stable_neighbors(u,bank,k=len(bank))
    require(np.array_equal(unpack(ref['signals']['a0']),a0.cpu().numpy()),'A0 changed')
    short=hashlib.sha256(ix[:,:1024].to(torch.int32).cpu().numpy().tobytes()).hexdigest()
    require(short==previous['features']['top1024'],'neighbor regression')
    order,diagnostic=wide_routes.select(x=u,bank=bank,indices=ix,dist=dist,a0=a0,sim=u@u.T,
                                       specs={**w.ANCHOR,**spec})
    anchors={a:order[a].tolist() for a in w.ANCHOR}
    entries={a:order[a] for a in spec}
    checks=dict(anchor_orders=digest(anchors),top1024=short,indices=features6.tensor_hash(ix),
                distances=features6.tensor_hash(dist),fallback={a:diagnostic[a] for a in spec})
    return entries,anchors,checks


class Wide(Session):
    def __init__(self,experiment):
        base=w.install()
        require(w.check()==experiment and w.ready(),'experiment version or prior completion')
        self.protocol=experiment
        self.active=w.specification()
        super().__init__(base)
        self.orig=read_index('dev',base)
        self.extra=stages.read_index('dev',w.DS,w.main_check())

    def infer(self,s,inp,a,order):
        require(a in self.active,'unknown language call')
        self.selected=torch.as_tensor(order,device=self.device,dtype=torch.long)
        spec=self.specs.Arm(label=a,mode='E6',k=192)
        hidden,info=self.engine.prefill(s,inp,spec,trace=True)
        answer=self.engine.decode(hidden,s,trace=True)
        del hidden
        record=self.base.cpu({**info,**answer})
        verify_entry(record,192)
        require(record['selection_order']==order.tolist(),'changed selector')
        return record

    def score(self,s,bank,phase):
        begin=perf_counter()
        i=s['id']
        old,prior=read_row(self.orig[i]),read_row(self.extra[i])
        history=self.history.get(s)
        inp,mapping,_=self.vision(s,verify=phase=='smoke')
        compare_inputs(s,mapping,history,bank)
        trace_positions(inp,history)
        require(old['mapping']==mapping==prior['mapping'] and old['image']==prior['image']==s['sha256']
            and old['group_id']==s['group_id']==prior['group_id']
            and old['library']==bank.signature==prior['library'] and prior['parent_row']==self.orig[i]['sha'],
            'raw input identity')
        ready=perf_counter()
        orders,anchors,info=selections(inp.visual_tokens,bank.unit,self.active,old,prior)
        refs={**history['arms'],**old['outputs'],**prior['outputs']}
        for a in w.ANCHOR:
            require(anchors[a]==refs[a]['selection_order'],'selector regression '+a)
        middle=perf_counter()
        calls={}
        times={}
        for a,o in orders.items():
            start=perf_counter()
            calls[a]=self.infer(s,inp,a,o)
            times[a]=perf_counter()-start
        trace_identity(self.engine,inp,self.base,mapping)
        end=perf_counter()
        repeats={}
        if phase=='smoke' and i in {w.cohort(w.DS,'smoke')[1][k]['id'] for k in (0,8)}:
            inp2,match,_=self.vision(s,verify=True)
            require(match==mapping,'different smoke input')
            rerun,secondary,check=selections(inp2.visual_tokens,bank.unit,self.active,old,prior)
            require(info==check and secondary==anchors,'different replay geometry')
            for a in reversed(self.active):
                answer=self.infer(s,inp2,a,rerun[a])
                validate_replay(answer,calls[a],a)
                repeats[a]=digest(answer)
            trace_identity(self.engine,inp2,self.base,mapping)
        return dict(mapping=mapping,bank=bank.hash,library=bank.signature,
                    parent_row=self.orig[i]['sha'],extended_row=self.extra[i]['sha'],
                    outputs=calls,repeats=repeats,diagnostics=info,
                    timings=dict(input=ready-begin,routes=middle-ready,lm=end-middle,
                                 repeats=perf_counter()-end,by_arm=times))

    @torch.inference_mode()
    def run(self,task):
        start=time()
        job,key=task['job'],task['key']
        fp=digest(job)
        require(self.protocol==w.check() and fp==task['fingerprint'],'job integrity')
        group=w.check_job(job,key,self.protocol)
        path=Path(task['attempt'])
        torch.cuda.reset_peak_memory_stats()
        bank=self.load_bank(w.DS,job['category'])
        out=[]
        for j,s in enumerate(group):
            t=time()
            r=recover(path,j,s,fp)
            if r is None:
                result=self.score(s,bank,job['phase'])
                v=dict(fingerprint=fp,experiment=self.protocol,run=job['run'],start=t,end=time(),
                       source=w.DS,category=job['category'],phase=job['phase'],id=s['id'],split=s['split'],
                       group_id=s['group_id'],image=s['sha256'],physical=task['physical'],uuid=task['uuid'],**result)
                r=save_row(path,j,v,fp)
            out.append(r)
            print('progress',key,j+1,len(group),r['sha'][:12],time()-t,time(),flush=True)
        torch.cuda.synchronize()
        w.check_job(job,key,self.protocol)
        require(self.protocol==w.check(),'protocol after work')
        put(path/'done.json',dict(run=job['run'],key=key,fingerprint=fp,rows=out,experiment=self.protocol,
            start=start,end=time(),images=len(group),dataset=w.DS,phase=job['phase'],category=job['category'],
            keys=keyset(group),bank=bank.signature,physical=task['physical'],uuid=task['uuid'],pid=os.getpid(),
            peak_allocated=torch.cuda.max_memory_allocated(),peak_reserved=torch.cuda.max_memory_reserved()))
