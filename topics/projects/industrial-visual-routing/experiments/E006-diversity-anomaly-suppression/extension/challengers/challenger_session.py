"""Re-evaluate all new formula endpoints at the archived E006 visual and LM boundary."""
import os
from pathlib import Path
from time import time, perf_counter

import numpy as np
import torch

import features6
from common6 import cohort, digest, keyset, load, put, require, run_dir, verify_entry
from contract6 import read_row, recover, save_row, unpack
from stage6 import read_index
from worker6 import Session, compare_inputs, trace_identity, trace_positions, validate_replay
from challenger_plan import NORMAL, check, check_job, install, original
from nested_reference import read as scales
from novel_routes import ARMS, ANCHORS, choose, dpp_routes


def remaining(v,i,k):
    require(len(v)%k==0 and 0<=i<len(v)//k,'holdout index')
    return torch.cat([v[:i*k],v[(i+1)*k:]],dim=0)


def parents(phase,ds,base):
    if phase=='normal':
        return load(run_dir(NORMAL)/'index.json')
    return read_index(original(phase,ds),base)


def reference_key(s,held):
    return s['id'] if held is None else s['source']+'/'+s['category']+'/'+str(held)


def evidence(row):
    x=row['maps'] if 'maps' in row else row['signals']
    return {k:unpack(x[k]) for k in ('a0','a2_block8','a2_block16','a2_block24')}


class Challenger(Session):
    def __init__(self,experiment):
        parent=install()
        require(check()==experiment,'wrong challenge seal')
        super().__init__(parent)
        self.protocol=experiment
        self.indexes={}

    def infer(self,s,inp,a,order):
        require(a in ARMS,'selector id')
        self.selected=torch.as_tensor(order,device=self.device,dtype=torch.long)
        spec=self.specs.Arm(label=a,mode='E6',k=192)
        hidden,info=self.engine.prefill(s,inp,spec,trace=True)
        token=self.engine.decode(hidden,s,trace=True)
        del hidden
        result=self.base.cpu({**info,**token})
        verify_entry(result,192)
        require(result['selection_order']==order.tolist(),'selection order changed')
        return result

    def routes(self,s,inp,blocks,bank,held,prior):
        b,b16=bank.unit,bank.layers[16]
        if held is not None:
            require(torch.equal(inp.visual_tokens,bank.merger[held*576:(held+1)*576]),
                    'image embedding drift')
            for layer in (8,16,24):
                expected=bank.layers[layer][held*2304:(held+1)*2304]
                require(torch.equal(features6.normalize(blocks[layer]),expected),'normal patch drift')
            b=remaining(b,held,576)
            b16=remaining(b16,held,2304)
        stats=scales(s['source'],s['category'])[0 if held is None else held+1]
        question=dpp_routes.question_relevance(self.engine,inp.visual_tokens)
        orders,anchors,diagnostics,ap=choose(inp.visual_tokens,blocks[16],b,b16,evidence(prior),stats,question)
        require(all(v.tolist()==prior['outputs'][a]['selection_order'] for a,v in anchors.items()),
                'AN16 or AP192 anchor drift')
        if held is None:
            np.testing.assert_array_equal(ap,unpack(prior['signals']['ap192']))
        return orders,diagnostics,digest({a:anchors[a].tolist() for a in ANCHORS})

    def score(self,s,bank,phase,held):
        begin=perf_counter()
        key=phase,s['source']
        if key not in self.indexes:
            self.indexes[key]=parents(*key,self.stamp)
        rec=self.indexes[key][reference_key(s,held)]
        prior=read_row(rec)
        inp,mapping,blocks=self.vision(s,verify=phase in ('normal','smoke'))
        require(mapping==prior['mapping'] and bank.signature==prior['library']
                and prior['image']==s['sha256'] and prior['id']==s['id']
                and prior['group_id']==s['group_id'] and prior['category']==s['category']
                and prior.get('excluded')==held,'parent mismatch')
        if held is None:
            history=self.history.get(s)
            compare_inputs(s,mapping,history,bank)
            trace_positions(inp,history)
        else:
            refs=cohort(s['source'],'cal')[0][s['category']]
            require(phase=='normal' and s==refs[held] and prior['template']==refs[int(held==0)]['id']
                    and prior['membership']==keyset(refs[:held]+refs[held+1:]),'nested references')
        ready=perf_counter()
        orders,stats,anchor=self.routes(s,inp,blocks,bank,held,prior)
        routed=perf_counter()
        records,spent={},{}
        for a in ARMS:
            start=perf_counter()
            records[a]=self.infer(s,inp,a,orders[a])
            spent[a]=perf_counter()-start
        trace_identity(self.engine,inp,self.base,mapping)
        scored=perf_counter()
        repeats={}
        if held==0 or (phase=='smoke' and s['id'] in
                       {cohort('KSDD2','smoke')[1][j]['id'] for j in (0,8)}):
            inp2,mapping2,blocks2=self.vision(s,verify=True)
            require(mapping==mapping2,'isolated input')
            replay,again,hash2=self.routes(s,inp2,blocks2,bank,held,prior)
            require(stats==again and anchor==hash2,'replayed diagnostics')
            for a in reversed(ARMS):
                out=self.infer(s,inp2,a,replay[a])
                validate_replay(out,records[a],a)
                repeats[a]=digest(out)
            trace_identity(self.engine,inp2,self.base,mapping2)
        return dict(parent_row=rec['sha'],parent_run=prior['run'],mapping=mapping,held=held,
                    anchors=anchor,outputs=records,diagnostics=stats,library=bank.signature,
                    repeats=repeats,timings=dict(input=ready-begin,routing=routed-ready,
                    lm=scored-routed,reverse=perf_counter()-scored,by_arm=spent))

    @torch.inference_mode()
    def run(self,task):
        job,key,fp=task['job'],task['key'],task['fingerprint']
        require(digest(job)==fp and self.protocol==check(False),'source or job drift')
        start=time()
        group=check_job(job,key,self.protocol)
        ds,cat,phase=job['dataset'],job['category'],job['phase']
        folder=Path(task['attempt'])
        torch.cuda.reset_peak_memory_stats()
        bank=self.load_bank(ds,cat)
        load_seconds=time()-start
        records=[]
        for i,s in enumerate(group):
            tick=time()
            rec=recover(folder,i,s,fp)
            if rec is None:
                held=(i+job['start']) if phase=='normal' else None
                payload=self.score(s,bank,phase,held)
                row=dict(fingerprint=fp,experiment=self.protocol,run=job['run'],start=tick,end=time(),
                         id=s['id'],image=s['sha256'],group_id=s['group_id'],source=ds,split=s['split'],
                         phase=phase,category=cat,physical=task['physical'],uuid=task['uuid'],**payload)
                rec=save_row(folder,i,row,fp)
            records.append(rec)
            print(key,i+1,len(group),rec['sha'][:10],round(time()-tick,4),time(),flush=True)
        torch.cuda.synchronize()
        require(self.protocol==check(False) and check_job(job,key,self.protocol)==group
                and [r['id'] for r in records]==[s['id'] for s in group],'changed shard')
        put(folder/'done.json',dict(key=key,fingerprint=fp,run=job['run'],experiment=self.protocol,
            dataset=ds,category=cat,phase=phase,rows=records,physical=task['physical'],uuid=task['uuid'],
            start=start,end=time(),images=len(group),keys=keyset(group),bank=bank.signature,pid=os.getpid(),
            load_seconds=load_seconds,peak_allocated=torch.cuda.max_memory_allocated(),
            peak_reserved=torch.cuda.max_memory_reserved()))
