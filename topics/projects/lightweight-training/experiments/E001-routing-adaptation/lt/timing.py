"""T1. Serial B1 from two predecoded RGB images to first greedy id on one exclusive device."""
from collections import defaultdict
from hashlib import sha256
import json
import os
from pathlib import Path
import time

from PIL import Image
import torch

from .data import load_image
from .host import slot_info, tensor_hash
from .routes import Routes
from .learn import frozen_init, inputs, model_hash
from .timing_panel import timing_panel, arm_order, paired_latency, PANEL_SHA
from .worker import put, dump, note


def protocol(c):
    if not (c['action']=='timing' and c['timing_sha']==PANEL_SHA and c['micro_eval']==1
            and c['warm']==16 and c['repeats']==3 and c['measured']==192 and c['side']==448
            and c['taps']==[16] and c['slots']==[0] and c['ref_k']==[16] and not c['require_cache']
            and c['panels']==['dev1','dev2'] and c['deterministic'] and not c.get('resolution')):
        raise ValueError('unexpected latency protocol')
    names=[]
    for arm in c['timing_arms']:
        if not (arm['name'] not in names and arm['route'] in ('full','wide','global','div','pool')
                and (arm['k']==256 if arm['route']=='full' else arm['k'] in (16,64))
                and arm.get('arch') in ('m512','m1536','t320','m128')
                and arm.get('feature') in (None,'map') and arm.get('init_sha256')
                and Path(arm['init']).parent.name in c['parents']
                and not (set(arm)-{'name','k','arch','route','feature','init','init_sha256'})):
            raise ValueError('unlocked or duplicate timing arm')
        names.append(arm['name'])
    if not 2<=len(names)<=8:
        raise ValueError('need between 2 and 8 serial arms')
    return names


def arm_models(c, host):
    loaded, result, info = {}, {}, []
    for arm in c['timing_arms']:
        key = arm['init_sha256'],arm['arch'],arm.get('feature')
        cfg=dict(c,**arm, routes=[arm['route']], action='eval')
        if key not in loaded:
            loaded[key]=frozen_init(cfg,host).eval().requires_grad_(False)
        m=loaded[key]
        result[arm['name']]=cfg,m
        info.append(dict(name=arm['name'],arch=m.name,model=model_hash(m), init_sha256=arm['init_sha256'],
                         parameters=sum(p.numel() for p in m.parameters())))
    return result, info


def observation(index, progress):
    from .dispatch import gpus,command
    uid=os.environ['CUDA_VISIBLE_DEVICES']
    device=gpus()[index]
    if device['uuid']!=uid or device['pids']!=[os.getpid()]:
        raise RuntimeError(f'failed exclusive device check before {progress}: {device}')
    fields='temperature.gpu,power.draw,clocks.current.sm,clocks.current.memory'
    env=command('nvidia-smi','-i',uid,'--query-gpu='+fields,'--format=csv,noheader,nounits')
    return dict(index=index, progress=progress, wall_ns=time.time_ns(), **device,
                conditions=dict(zip(fields.split(','),env.split(', '),strict=True)))


def images(row):
    q,r=load_image(row['image']),load_image(row['supports'][0])
    assert sha256(b'1024x1024\n'+q.tobytes()).hexdigest()==row['rgb_sha256']
    assert q.mode==r.mode=='RGB' and q.size==r.size==(1024,1024)
    return q,r


def run_one(host, rgb, prompt, cfg, model):
    # Uniformly cold per-request template encoding. No raw disk access in the timed region.
    host.text.encode.cache_clear()
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    resident=torch.cuda.memory_allocated()
    t0=time.perf_counter_ns()
    q=host.visual(rgb[0].resize((host.side,host.side),Image.Resampling.BICUBIC))
    r=host.visual(rgb[1].resize((host.side,host.side),Image.Resampling.BICUBIC))
    pair=Routes(q,[r])
    slots=inputs(pair,cfg['route'],cfg['k'],cfg,model)
    packed=host.pack(slots,prompt,model)
    logits=host.logits([packed])[0]
    token=int(logits.argmax().item())
    torch.cuda.synchronize()
    ns=time.perf_counter_ns()-t0
    peak=torch.cuda.max_memory_allocated()
    reserved=torch.cuda.max_memory_reserved()
    assert ns>0 and torch.isfinite(logits).all()
    k=len(slots[-1]['idx'])
    assert len(slots)==2 and len(slots[0]['idx'])==16 and k==cfg['k']
    code=host.text.tok.decode([token])
    opts=logits[packed[2]].tolist()
    assert code not in prompt['letters'] or opts[prompt['letters'].index(code)]==max(opts)
    return dict(elapsed_ns=ns,baseline_bytes=resident,peak_bytes=peak,peak_reserved=reserved,
                input_length=len(packed[0]),generated=1,first_id=token,pred=code,options=opts,
                kq=k,kr=[16],kextra=0,layout=slot_info(slots),positions=tensor_hash(packed[1]))


def summaries(measured, arms, records, draws=2000):
    byid={r['questions'][r['field']]['question_id']:r for r in measured}
    data,stable,stats={}, {}, defaultdict(lambda:defaultdict(int))
    assert len(byid)==len(measured)==192
    for x in records:
        qid,rep,name=x['qid'],x['repeat'],x['arm']
        key=qid,rep,name
        assert key not in data and name in arms and qid in byid and rep in range(3)
        r=byid[qid]
        f=r['field']
        q=r['questions'][f]
        assert r['group_id']==x['group_id'] and q['answer']==x['answer'] and x['field']==f
        assert x['generated']==1 and x['input_length']>x['kq']+sum(x['kr'])
        fixed={k:x[k] for k in ('input_length','first_id','pred','options','layout','positions')}
        assert stable.setdefault((qid,name),fixed)==fixed, f'non-repeatable timing prediction {key}'
        data[key]=x['elapsed_ns']/1e6
        a=stats[name]
        for metric in ('peak_bytes','peak_reserved'):
            a[metric]=max(a[metric],x[metric])
        a['incremental_peak']=max(a['incremental_peak'],x['peak_bytes']-x['baseline_bytes'])
        if rep==0:
            a['correct']+=x['pred']==x['answer']
            a['n']+=1
            a[f+'_correct']+=x['pred']==x['answer']
            a[f+'_n']+=1
            a['invalid']+=x['pred'] not in q['letters']
            a['length_sum']+=x['input_length']
    report=paired_latency(measured,arms,data,draws=draws)
    for name in arms:
        a=stats[name]
        assert a['n']==192 and all(a[f+'_n']==48 for f in ('vis','type','loc','binding'))
        a['mean_length']=a['length_sum']/a['n']
    report.update(quality=stats,generated_per_request=1)
    return report


@torch.no_grad()
def measure(host,rows,c,out,start):
    names=protocol(c)
    warm,measured,sha=timing_panel()
    all_rows={r['view_id']:r for r in rows}
    assert len(all_rows)==384
    for r in warm+measured:
        assert all_rows[r['view_id']]['questions'][r['field']]==r['questions'][r['field']]
    models,meta=arm_models(c,host)
    index=json.loads((out/'request.json').read_text())['gpu']
    put(out,'timing_inputs.json',dict(models=meta,selection=sha,clock='perf_counter_ns',
        timer=time.get_clock_info('perf_counter').implementation,active_pid=os.getpid(),
        arms=names,visible=os.environ['CUDA_VISIBLE_DEVICES']))
    records=[]
    samples=0
    with (out/'measurements.jsonl').open('x') as raw,(out/'device.jsonl').open('x') as telemetry:
        for rep in (-1,0,1,2):
            panel=warm if rep==-1 else measured
            for i,r in enumerate(panel):
                if i%16==0:
                    dump(telemetry,observation(index,len(records)))
                    telemetry.flush()
                    raw.flush()
                    note(processed=len(records),repeat=rep,elapsed=time.monotonic()-start)
                    if time.monotonic()-start>c['soft_limit']:
                        return dict(complete=False,processed=len(records))
                rgb=images(r)
                q=r['questions'][r['field']]
                for rank,arm in enumerate(arm_order(names,i,max(0,rep))):
                    result=run_one(host,rgb,q,*models[arm])
                    a=dict(**result,repeat=rep,arm=arm,index=i,order=rank,group_id=r['group_id'],
                           view=r['view_id'],reference=r['support_view_ids'][0],field=r['field'],
                           qid=q['question_id'],answer=q['answer'])
                    dump(raw,a)
                    if rep>=0:
                        records.append(a)
                    samples+=1
        dump(telemetry,observation(index,len(records)))
    assert samples==len(names)*(16+192*3) and not host.hits and not host.writes
    report=summaries(measured,names,records)
    put(out,'latency.json',report)
    return dict(complete=True,processed=len(records),warm_samples=16*len(names),
                total_peak=max(v['peak_bytes'] for v in report['quality'].values()),
                metrics=[dict(name=v['percentile']+'_ms',value=v['ms'],task='latency',arm=v['arm'],
                              split='dev1+dev2',source='latency.json') for v in report['rows']])
