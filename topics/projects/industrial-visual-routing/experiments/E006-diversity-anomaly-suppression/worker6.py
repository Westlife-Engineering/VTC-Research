"""B1 E006 inference on one CUDA-visible 3090, independent KV state per configuration."""
from __future__ import annotations

import os
from pathlib import Path
from time import time, perf_counter

import numpy as np
import torch

import features6
from common6 import (EXTERNAL, HISTORY, SELECTORS, cohort, digest, encode, hashfile, keyset, load,
                     put, require, run_dir, verify_entry)
from contract6 import (LOCK, QWEN_NEW, bank_source, check, check_job, items_for, packet, pack_edges,
                       read_row, recover, save_row)
from history6 import Archive
import industrial6
import routes
import worker as original


def trace_identity(engine,p,base,mapping):
    mask = p.input_ids[0]==engine.model.config.image_token_id
    require(torch.equal(p.input_embeds[0,mask], p.visual_tokens)
            and base.tensor_hash(p.visual_tokens)==mapping['visual_hash']
            and base.tensor_hash(p.position_ids)==mapping['position_hash']
            and mapping['input_ids']==p.input_ids[0].tolist(), 'mutable query across arms')


def validate_replay(x,y,arm):
    for k in ('selected','position_hash','yes','no','s','raw','first_id','generated_ids','nt',
              'stop','layer_lengths','kv_shape','kv_bytes'):
        require(x[k]==y[k],f'historical {arm} mismatch on {k}')
    if arm!='D':
        require(x['selection_order']==y['selection_order'],f'historical {arm} order')


def trace_positions(inp,old):
    # Hash all five *current* compressed positions, with no additional LM calls.
    positions=inp.position_ids.cpu()
    vision=np.flatnonzero(np.array(old['mapping']['input_ids'])==151655)
    require(len(vision)==576 and np.all(np.diff(vision)==1), 'unexpected image token IDs')
    first=int(vision[0])
    for a,x in old['arms'].items():
        survive=np.r_[np.arange(first),vision[x['selected']],np.arange(first+576,613)]
        pos=positions.index_select(2,torch.as_tensor(survive,dtype=torch.long))
        require(features6.tensor_hash(pos)==x['position_hash'],f'old M-RoPE mismatch {a}')


def compare_inputs(sample, mapping, old, bank):
    require(old['id']==sample['id'] and mapping==old['mapping'] and old['bank']==bank.hash,
            f"unmatched historical input, visual or bank: {sample['id']}")


class Session:
    def __init__(self, stamp):
        self.stamp=stamp
        require(stamp==check() and features6.hashfile(routes.prepare_kernel())==
                load(LOCK)['spec']['kernel_sha'], 'selector kernel or config drift')
        self.history=Archive(validate=True)
        self.engine,self.base,self.specs=original.checked_engine()
        self.vision=features6.Vision(self.engine,self.specs)
        self.bank=None
        self.category=None
        self.device=self.engine.device
        self.engine.bank=None
        torch.backends.cudnn.allow_tf32=False
        require(self.engine.model.config.image_token_id==151655,'unexpected tokenizer')
        self.saved_entry=self.engine.entry

        def route(p,s,arm,trace,live_blocks):
            if arm.mode!='E6':
                return self.saved_entry(p,s,arm,trace,live_blocks)
            order=self.selected
            return order.sort().values,None,dict(selection_order=order)

        # Only this instance is extended. The five historical paths delegate to their exact entry.
        self.engine.entry=route

    def unload(self):
        self.engine.bank=None
        self.bank=None
        self.category=None
        torch.cuda.empty_cache()

    def load_bank(self, ds, cat):
        folder,h=bank_source(ds,cat,self.stamp)
        if self.category!=(ds,cat,h):
            self.unload()
            refs=cohort(ds,'cal')[0][cat]
            self.bank=features6.Bank(folder,self.history.banks[ds+'/'+cat],refs,
                                     self.device,self.stamp,h)
            self.category=ds,cat,h
            self.engine.bank=self.bank.merger
        return self.bank

    def forward(self,s,inp,arm,order=None):
        if order is None:
            require(arm in HISTORY,'unknown reference')
            self.engine.lam=4. if arm in ('ST','DY') else 0.
            spec=self.specs.Arm(label=arm,mode=arm,k=576 if arm=='D' else 192)
        else:
            require(arm in QWEN_NEW,'unknown configuration')
            self.selected=torch.as_tensor(order,dtype=torch.long,device=self.device)
            spec=self.specs.Arm(label=arm,mode='E6',k=192)
        f,info=self.engine.prefill(s,inp,spec,trace=True)
        result=self.engine.decode(f,s,trace=True)
        del f
        row=self.base.cpu(dict(**info,**result))
        verify_entry(row,spec.k)
        if order is not None:
            require(row['selection_order']==order.tolist(),'selection order changed at entry')
        return row

    def replay(self,s,bank):
        old=self.history.get(s)
        inp,mapping,_=self.vision(s,capture=False)
        compare_inputs(s,mapping,old,bank)
        result={}
        for arm in HISTORY:
            output=self.forward(s,inp,arm)
            validate_replay(output,old['arms'][arm],arm)
            if arm in ('AN','ST','DY'):
                require(output['anomaly']==old['a0'],'old anomaly drift')
            result[arm]=output
        trace_identity(self.engine,inp,self.base,mapping)
        return dict(mapping=mapping,bank=bank.hash,previous=old['run'],shard=old['shard'],
                    first_line=old['first_line'],verified=list(HISTORY),replayed=result)

    def pilot_checks(self,s,bank,ref_output,mode):
        """Check fresh image/arm preparation and order independence; no extra E005 forwards."""
        controls=[]
        if mode=='reverse':
            p,m,blocks=self.vision(s,verify=True)
            compare_inputs(s,m,self.history.get(s),bank)
            kwargs=bank.features(p.visual_tokens,blocks)
            prepared=routes.select_routes(**kwargs,config_ids=tuple(reversed(SELECTORS)))
            external,_,_=industrial6.lookup(s,'smoke')
            orders={**prepared.orders,**external}
        for a in reversed(QWEN_NEW):
            if mode=='isolated':
                p,m,blocks=self.vision(s,verify=True,capture=a not in EXTERNAL)
                compare_inputs(s,m,self.history.get(s),bank)
                if a in EXTERNAL:
                    orders,_,_=industrial6.lookup(s,'smoke')
                else:
                    kwargs=bank.features(p.visual_tokens,blocks)
                    orders=routes.select_routes(**kwargs,config_ids=(a,)).orders
            row=self.forward(s,p,a,orders[a])
            validate_replay(row,ref_output[a],a)
            trace_identity(self.engine,p,self.base,m)
            controls.append(dict(arm=a,sha=digest(row)))
        return dict(mode=mode,verified=controls)

    def score(self,s,bank,phase):
        old=self.history.get(s)
        t0=perf_counter()
        inp,mapping,blocks=self.vision(s,verify=phase=='smoke')
        compare_inputs(s,mapping,old,bank)
        trace_positions(inp,old)
        t1=perf_counter()
        args=bank.features(inp.visual_tokens,blocks)
        require(args['a0'].tolist()==old['a0'],'A0 differs from the historically verified path')
        t2=perf_counter()
        # Independent trajectory recomputation checks the full 17,030-image reuse join.
        old_routes=routes.select_e005(sim=args['sim'],a0=args['a0'])
        for name in HISTORY:
            x=old['arms'][name]
            require(old_routes[name].tolist()==x.get('selection_order',x['selected']),
                    f'old {name} trajectory drift')
        t3=perf_counter()
        native=routes.select_routes(**args)
        require(tuple(native.orders)==SELECTORS and set(native.anomaly_keys)==set(SELECTORS),
                'incomplete native selection')
        t4=perf_counter()
        orders,signals,ext=industrial6.lookup(s,phase)
        vectors={**native.anomalies,**signals}
        keys={**native.anomaly_keys,**{a:a for a in EXTERNAL}}
        require(set(keys.values())==set(vectors),'unexpected raw anomaly map')
        assigned={**native.orders,**orders}
        require(tuple(assigned)==QWEN_NEW,'configuration order')
        packed={k:packet(v) for k,v in vectors.items()}
        result={}
        lm_seconds={}
        t5=perf_counter()
        for a in QWEN_NEW:
            started=perf_counter()
            item=self.forward(s,inp,a,assigned[a])
            lm_seconds[a]=perf_counter()-started
            result[a]=item
        trace_identity(self.engine,inp,self.base,mapping)
        t6=perf_counter()
        diagnostic={}
        if phase=='smoke':
            diagnostic['mmr']=routes.check_mmr_equivalence(sim=args['sim'],a0=args['a0'])
            diagnostic['layer_hashes']={n:features6.tensor_hash(v) for n,v in blocks.items()}
            pilot=cohort('KSDD2','smoke')[1]
            if s['id'] in (pilot[0]['id'],pilot[8]['id']):
                mode='isolated' if s['id']==pilot[0]['id'] else 'reverse'
                diagnostic['repeat']=self.pilot_checks(s,bank,result,mode)
        return dict(mapping=mapping,bank=bank.hash,library=bank.signature,previous=old['run'],
                    shard=old['shard'],first_line=old['first_line'],historical_order_check=list(HISTORY),
                    external_sha=ext['sha256'],expert_bank=ext['bank'],direct=ext['scores'],
                    expert_run=ext['source'],signals=packed,signal_keys=keys,
                    neighbor_cosines=pack_edges(args['sim']),
                    diagnostic=diagnostic,route_diagnostics=native.diagnostics,outputs=result,
                    timings=dict(image_vision=t1-t0,search=t2-t1,history=t3-t2,
                                 routing=t4-t3,maps_and_packing=t5-t4,
                                 entry_decode=t6-t5,by_arm=lm_seconds,
                                 only_smoke_checks=perf_counter()-t6))

    @torch.inference_mode()
    def run(self, task):
        job,fp=task['job'],task['fingerprint']
        require(digest(job)==fp,'changed request')
        check_job(job,self.stamp)
        ds,cat,mode,phase=job['dataset'],job['category'],job['mode'],job['phase']
        folder=Path(task['attempt'])
        data=items_for(job)
        torch.cuda.reset_peak_memory_stats()
        started=time()
        info={}
        if mode=='bank':
            self.unload()
            refs=self.history.banks[ds+'/'+cat]
            report=features6.build(self.vision,data,refs,folder,self.stamp)
            info.update(bank_sha=hashfile(folder/'bank.json'),bank_hash=report['bank_hash'],
                        bank_file_sha=report['sha256'],references=len(data),timing=report['timing'])
        else:
            require(mode in ('quality','replay'),'wrong operation')
            bank=self.load_bank(ds,cat)
            outputs=[]
            load_seconds=time()-started
            for i,s in enumerate(data):
                begin=time()
                record=recover(folder,i,s,fp)
                if record is None:
                    if mode=='replay':
                        out=self.replay(s,bank)
                    else:
                        out=self.score(s,bank,phase)
                    row=dict(fingerprint=fp,stamp=self.stamp,run=job['run'],start=begin,end=time(),
                             phase=phase,split=s['split'],source=ds,id=s['id'],category=cat,
                             group_id=s['group_id'],image=s['sha256'],physical=task['physical'],
                             uuid=task['uuid'],**out)
                    record=save_row(folder,i,row,fp)
                outputs.append(record)
                print('progress',task['key'],i+1,len(data),record['sha'][:12],
                      'seconds',round(time()-begin,3),'at',time(),flush=True)
            require([r['id'] for r in outputs]==[s['id'] for s in data], 'incomplete shard')
            info.update(rows=outputs,load_seconds=load_seconds,bank_hash=bank.hash)
        torch.cuda.synchronize()
        require(check()==self.stamp,'end-of-shard code changed')
        check_job(job,self.stamp)
        info.update(key=task['key'],fingerprint=fp,start=started,end=time(),stamp=self.stamp,
                    run=job['run'],mode=mode,dataset=ds,phase=phase,category=cat,keys=keyset(data),
                    images=len(data),physical=task['physical'],uuid=task['uuid'],pid=os.getpid(),
                    peak_allocated=torch.cuda.max_memory_allocated(),
                    peak_reserved=torch.cuda.max_memory_reserved())
        put(folder/'done.json',info)
        print('done',task['key'],info['images'],info['end'],info['peak_allocated'],flush=True)

