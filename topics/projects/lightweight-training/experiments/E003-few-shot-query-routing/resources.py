"""Build the wall time, per-worker GPU deployment, and training cost tables from closed runs."""
import argparse
from collections import Counter
from pathlib import Path
import json
from statistics import mean, median

import lease_audit
from publish import table
from run_record import read, digest, iso, store

GIB=1<<30


def json_lines(path):
    with path.open() as f:
        for line in f:
            yield json.loads(line)


def pilot_memory(worker, done, checked, verify):
    """Pilot writes peaks per stage, not at the top level of done.json."""
    records = [checked(worker / 'train-cache.json')['bank']['mem'], done['bank']['mem']]
    for name in ('full', 'p2-16', 'cont-16', 'p2-64', 'cont-64'):
        records.append(checked(worker / ('smoke-' + name) / 'fit.json')['mem'])
    path = worker / 'pilot-timing.jsonl'
    verify(path)
    requests = [row['mem'] for row in json_lines(path)]
    if len(requests) != done['layouts'] or done['layouts'] * 3 != done['questions']:
        raise ValueError('incomplete pilot memory records')
    records.extend(requests)
    if any(not 0 < r['peak'] <= r['reserved'] for r in records):
        raise ValueError('invalid pilot allocator peaks')
    return {key: max(r[key] for r in records) for key in ('peak', 'reserved')}


def timeline(receipts):
    """Get true elapsed time, including gaps, and the union of all per-card leases."""
    events=Counter()
    per_gpu={}
    for item in receipts:
        t,u=item['start'],item['end']
        if not u>=t:
            raise ValueError('negative lease')
        events[t]+=1
        events[u]-=1
        per_gpu.setdefault(item['gpu'],[]).append((t,u))
    for intervals in per_gpu.values():
        pairs=sorted(intervals)
        if any(t<earlier_end for (_,earlier_end),(t,_) in zip(pairs,pairs[1:])):
            raise ValueError('overlap on a physical card')
    coverage=Counter()
    start=last=min(events)
    active=0
    for t,delta in sorted(events.items()):
        coverage[active]+=t-last
        active+=delta
        last=t
    total=sum(g*s for g,s in coverage.items())
    if active or abs(total-sum(x['wall_s'] for x in receipts))>1e-4:
        raise ValueError('inconsistent lease time')
    return dict(first=iso(start),last=iso(last),calendar_s=last-start,occupied_s=last-start-coverage[0],
                max_cards=max(coverage),gpu_hours=total/3600,seconds_by_parallel_cards={str(k):v for k,v in coverage.items()})


def fit_details(path, name, spec, result):
    steps=list(json_lines(path/name/'steps.jsonl'))
    if len(steps)!=result['steps'] or abs(sum(s['seconds'] for s in steps)-result['steps_s'])>1e-4:
        raise ValueError('step count/clock')
    components={k:sum(s['components'][k] for s in steps) for k in steps[0]['components']}
    other=result['steps_s']-sum(components.values())
    if other<0 or result['steps_s']>result['wall_s']:
        raise ValueError('overlap in training clocks')
    return dict(name=name,type=spec['type'],seed=spec['seed'],mode=spec['mode'],supports=spec['which'],
        k=spec['k'],position=spec.get('position','p0'),head=spec.get('head'),condition=spec.get('input_mode'),
        updated=result['trainable']+result.get('type_loss',{}).get('extra_trainable',0),
        training_only=result.get('type_loss',{}).get('extra_trainable',0),auxiliary=spec.get('type_loss'),
        auxiliary_active=result.get('type_loss',{}).get('active',0),steps=len(steps),objects=len(steps)*8,question_exposures=len(steps)*24,
        repeated_objects=len(steps)*8 if spec['type'] in ('t2','t3','t4c') else 0,
        step_mean_s=result['steps_s']/len(steps),step_p50_s=median(x['seconds'] for x in steps),
        per_object_s=result['steps_s']/(len(steps)*8),per_question_s=result['steps_s']/(len(steps)*24),
        **{k+'_s':v for k,v in components.items()},optimizer_and_step_overhead_s=other,
        checkpoint_and_loop_overhead_s=result['wall_s']-result['steps_s'],train_s=result['wall_s'],
        peak_allocated_gib=result['mem']['peak']/GIB,peak_reserved_gib=result['mem']['reserved']/GIB,
        first16_ce=mean(s['mean_ce'] for s in steps[:16]),last16_ce=mean(s['mean_ce'] for s in steps[-16:]),
        input_adapter_sha=result['adapter_in'],final_adapter_sha=result['adapter_out'],final_weights=result['checkpoints'][-1]['weights'])


def export(roots, out):
    all_leases,workers,training,evaluation,supervision=[],[],[],[],[]
    refs={}
    roots=sorted(map(Path,roots))
    receipts=lease_audit.reconcile(roots)
    for root in roots:
        doc=read(root/'run-record.json')
        refs[root.name]=digest(root/'run-record.json')
        for stage,proof in zip(doc['attempts'],doc['evidence'],strict=True):
            index=stage['index']
            attempt=root/f'attempt-{index:02d}'
            cfg=read(attempt/'config.json')
            if digest(attempt/'evidence.json')!=proof['sha256'] or digest(attempt/'config.json')!=stage['config']:
                raise ValueError('wrong source record')
            inventory=read(attempt/'evidence.json')
            def verify(path):
                if digest(path)!=inventory[path.relative_to(attempt).as_posix()]['sha256']:
                    raise ValueError('file changed '+str(path))
            def checked(path):
                verify(path)
                return read(path)
            result=checked(attempt/'dispatch.json')
            for rank,(lease,job) in enumerate(zip(result['results'],cfg['spec']['jobs'],strict=True)):
                w=attempt/f'worker-{rank}'
                ident=dict(run=root.name,attempt=index,worker=rank,gpu=lease['gpu'])
                all_leases.append(lease)
                done=checked(w/'done.json') if (w/'done.json').exists() else {}
                err=checked(w/'error.json') if (w/'error.json').exists() else {}
                action=job.get('action',job['module'])
                if job['module']=='timing':
                    action='profile' if job['stages'] else 'timing_'+job['policy']
                memory=done.get('peak') or done.get('memory') or done.get('mem') or {}
                if action == 'pilot' and lease['accepted']:
                    memory = pilot_memory(w, done, checked, verify)
                fits=done.get('fits',{})
                if fits:
                    memory={k:max(fit['mem'][k] for fit in fits.values()) for k in ('peak','reserved')}
                bank=done.get('bank',{})
                requests_s=None
                if job['module']=='timing' and lease['accepted']:
                    if job['policy']!='cold':
                        bank=checked(w/'bank.json')
                    verify(w/'requests.jsonl')
                    requests_s=0.
                    count=0
                    for record in json_lines(w/'requests.jsonl'):
                        count+=1
                        requests_s+=record['ms']/1000
                        for key in ('peak','reserved'):
                            memory[key]=max(memory.get(key,0),record['mem'][key])
                    if count!=done['requests'] or requests_s>done['elapsed_s']:
                        raise ValueError('inconsistent timing clocks or counts')
                workers.append(dict(**ident,**receipts[attempt,rank],action=action,label=cfg['spec']['label'],accepted=int(lease['accepted']),
                   batch=job.get('batch',3 if action=='evaluate' else None),
                   started=iso(lease['start']),restored_or_returned=iso(lease['end']),lease_s=lease['wall_s'],
                   worker_s=done.get('wall_s',err.get('elapsed_s',0)),model_load_s=done.get('model_load_s'),
                   uuid=cfg['before'][str(lease['gpu'])]['uuid'],
                   reported_peak_gib=memory.get('peak',0)/GIB if memory else None,
                   reported_reserved_gib=memory.get('reserved',0)/GIB if memory else None,
                   cache_s=done.get('wall_cache'),cache_images=done.get('count') if action=='cache' else None,
                   bank_s=bank.get('wall_s'),bank_images=bank.get('count'),request_s=requests_s,
                   cache_hits=done.get('cache_hits'),feature_reads_s=None,
                   cache_writes=done.get('cache_writes'),eval_s=done.get('eval_s'),questions=done.get('questions'),
                   warmup_requests=done.get('warmup'),timed_requests=done.get('requests'),timed_loop_s=done.get('elapsed_s'),
                   split=job.get('split'),eval_arms=done.get('n_arms'),error=err.get('type') or lease.get('reason')))
                if not lease['accepted']:
                    continue
                if action=='train':
                    for spec in job['runs']:
                        name=spec['name']
                        fit=checked(w/name/'fit.json')
                        if fit!=done['fits'][name]:
                            raise ValueError('training summary changed')
                        verify(w/name/'steps.jsonl')
                        training.append(dict(**ident,**fit_details(w,name,spec,fit)))
                elif action in ('r3','r4'):
                    r=checked(w/action/(action+'.json'))
                    for name,h in r['heads'].items():
                        supervision.append(dict(**ident,family=action,mode=name,mask_images=r['masks_read'],eligible=r['eligible_images'],
                           steps=r['steps'],parameters=h['parameters'],mean_loss=h['mean_loss'],
                           **h['stage_seconds'],shared_job_s=r['wall_s'],peak_allocated_gib=r['memory_bytes']['end']['peak_allocated']/GIB,
                           final_weights=h['final']['weights']))
                elif action=='evaluate':
                    costs=checked(w/'quality-costs.json')
                    if (costs['total_s']!=done['eval_s'] or len(costs['arms'])!=done['n_arms'] or
                            sum(r['workpieces']*3 for r in costs['arms'].values())!=done['questions']):
                        raise ValueError('inconsistent evaluation clocks or counts')
                    workers[-1]['feature_reads_s']=costs['feature_reads_s']
                    for name,info in costs['arms'].items():
                        n=info['workpieces']
                        evaluation.append(dict(**ident,arm=name,split=job['split'],support_seed=job['support_seed'],
                           batch=job.get('batch',3),
                           reorder=int(job['reorder']),n=n,questions=3*n,route_computations=info['route_computations'],
                           measured_s=info['measured_s'],per_object_s=info['measured_s']/n,
                           per_question_s=info['measured_s']/(3*n),worker_peak_allocated_gib=done['peak']['peak']/GIB))
    work_by_kind=Counter()
    lease_by_kind=Counter()
    for row in workers:
        work_by_kind[row['action']]+=row['worker_s']
        lease_by_kind[row['action']]+=row['lease_s']
    if len(receipts)!=len(workers):
        raise ValueError('one receipt per worker required')
    restore=[row['exit_to_verified_s'] for row in workers]
    summary=dict(**timeline(all_leases),runs=len(refs),leases=len(all_leases),
                 verified_card_hours=sum(row['handoff_to_verified_s'] for row in workers)/3600,
                 process_hours=sum(row['worker_process_s'] for row in workers)/3600,
                 benchmark_wait_s=sum(row['occupied_before_handoff_s'] for row in workers),
                 post_verify_s=sum(row['verified_to_return_s'] for row in workers),
                 release_to_worker_s=sum(row['release_to_worker_s'] for row in workers),
                 restore_s=sum(restore),restore_p50_s=median(restore),restore_max_s=max(restore),
                 restored_min_mib=min(row['restored_mib'] for row in workers),
                 failed_leases=sum(not item['accepted'] for item in all_leases),training_branches=len(training),
                 training_objects=sum(r['objects'] for r in training),
                 training_exposure=sum(r['question_exposures'] for r in training),
                 quality_arms=len(evaluation),quality_questions=sum(r['questions'] for r in evaluation),
                 quality_by_batch={f'B{batch}':sum(r['questions'] for r in evaluation if r['batch']==batch)
                                   for batch in (1,3)},
                 warmup_requests=sum(r['warmup_requests'] or 0 for r in workers),
                 timed_requests=sum(r['timed_requests'] or 0 for r in workers),
                 worker_s=sum(work_by_kind.values()),worker_hours=sum(work_by_kind.values())/3600,
                 handoff_and_wait_s=sum(lease_by_kind.values())-sum(work_by_kind.values()),
                 worker_seconds=dict(work_by_kind),
                 lease_seconds=dict(lease_by_kind),records=refs)
    out=Path(out)
    out.mkdir(parents=True,exist_ok=False)
    table(out/'workers.csv',workers)
    table(out/'fits.csv',training)
    table(out/'evaluation.csv',evaluation)
    table(out/'mask-training.csv',supervision)
    store(out/'summary.json',summary)
    return summary


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('out',type=Path)
    parser.add_argument('root',nargs='+',type=Path)
    args=parser.parse_args()
    info=export(args.root,args.out)
    print({k:v for k,v in info.items() if not isinstance(v,dict)})
