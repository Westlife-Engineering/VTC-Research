"""Publish the E003 hardware ledger and matched pilot forecasts from verified GPU attempts."""
import argparse
from collections import defaultdict
import csv
from pathlib import Path
from statistics import median

from publish import table
from resources import export
from run_record import digest, read, store

HERE=Path(__file__).resolve().parent
EXPERIMENT=HERE/'results'
CLOCKS=('features_route_s','adapter_pack_s','forward_ce_s','backward_s','evidence_s',
        'optimizer_and_step_overhead_s','checkpoint_and_loop_overhead_s')


def rows(path):
    with path.open() as fp:
        return list(csv.DictReader(fp))


def group(data,*keys):
    grouped=defaultdict(list)
    for row in data:
        grouped[tuple(row[k] for k in keys)].append(row)
    for k,block in sorted(grouped.items()):
        yield dict(zip(keys,k,strict=True)),block


def total(block,k):
    return sum(float(x[k] or 0) for x in block)


def sample(block,k,f=median):
    numbers=[float(x[k]) for x in block if x[k]!='']
    return f(numbers) if numbers else None


def fit_summary(fits):
    for keys,block in group(fits,'type','k','steps'):
        steps=int(keys['steps'])*len(block)
        train_s=total(block,'train_s')
        clocks={k:total(block,k)/steps for k in CLOCKS}
        if abs(sum(clocks.values())*steps-train_s)>1e-4:
            raise ValueError('unreconciled training time')
        yield dict(**keys,branches=len(block),total_s=train_s,seconds_per_step_including_io=train_s/steps,
                   fit_min_s=sample(block,'train_s',min),fit_median_s=sample(block,'train_s'),
                   fit_max_s=sample(block,'train_s',max),peak_gib=sample(block,'peak_allocated_gib',max),
                   peak_reserved_gib=sample(block,'peak_reserved_gib',max),**clocks)


def forecasts(fits,pilot):
    """Compare training clocks only for the five recipes actually measured in the pilot."""
    index={r['branch']:r for r in pilot}
    if len(index)!=len(pilot):
        raise ValueError('ambiguous pilot baseline')
    for x in fits:
        k,c,s=x['k'],x['type'],x['seed']
        recipe={f't1-s{s}':'smoke-full',f't2-k{k}-p2_coords-s{s}':'smoke-p2-'+k,
                f't3-k{k}-wide_p0-s{s}':'smoke-cont-'+k}.get(x['name'])
        if not recipe:
            continue
        r=index[recipe]
        if (x['updated']!=r['trainable_parameters'] or x['k']!=r['k_query'] or
                (c!='t1' and (x['mode'],x['supports'])!=('wide','AB'))):
            raise ValueError('unmatched pilot recipe')
        estimate=int(x['steps'])*float(r['mean_step_s'])
        actual=float(x['train_s'])
        yield dict(branch=x['name'],run=x['run'],pilot=recipe,steps=x['steps'],estimate_s=estimate,
                   steps_s=float(x['step_mean_s'])*int(x['steps']),measured_fit_s=actual,
                   fit_over_estimate_pct=100*(actual/estimate-1),peak_gib=x['peak_allocated_gib'])


def worker_summary(workers):
    for keys,block in group(workers,'action','split','batch','accepted'):
        yield dict(**keys,leases=len(block),gpu_workers_s=total(block,'worker_s'),
                   handoff_to_verified_s=total(block,'handoff_to_verified_s'),
                   occupied_before_handoff_s=total(block,'occupied_before_handoff_s'),
                   model_load_s=total(block,'model_load_s'),cache_s=total(block,'cache_s'),
                   bank_s=total(block,'bank_s'),eval_s=total(block,'eval_s'),
                   feature_reads_s=total(block,'feature_reads_s'),timed_loop_s=total(block,'timed_loop_s'),
                   request_s=total(block,'request_s'),
                   questions=int(total(block,'questions')),eval_arms=int(total(block,'eval_arms')),
                   warmup_requests=int(total(block,'warmup_requests')),timed_requests=int(total(block,'timed_requests')),
                   reported_peak_gib=sample(block,'reported_peak_gib',max))


def publish(roots,raw,out):
    """Recompute from sealed attempt evidence and compare to versioned run records."""
    summary=export(roots,raw)
    if any(digest(EXPERIMENT/'runs'/(k+'.json'))!=v for k,v in summary['records'].items()):
        raise ValueError('record mismatch')
    fits=rows(raw/'fits.csv')
    workers=rows(raw/'workers.csv')
    pilot=EXPERIMENT/'pilot/training.csv'
    if (abs(summary['gpu_hours']*3600-summary['verified_card_hours']*3600
            -summary['benchmark_wait_s']-summary['post_verify_s'])>1e-4 or
            abs(summary['verified_card_hours']*3600-summary['process_hours']*3600
                -summary['release_to_worker_s']-summary['restore_s'])>1e-4):
        raise ValueError('card lifecycle does not balance')
    if (total(workers,'eval_arms')!=summary['quality_arms'] or
            total([w for w in workers if w['action']=='evaluate'],'questions')!=summary['quality_questions']):
        raise ValueError('missing quality evidence')
    out.mkdir(parents=True,exist_ok=False)
    table(out/'steps.csv',fit_summary(fits))
    table(out/'forecast.csv',forecasts(fits,rows(pilot)))
    table(out/'tasks.csv',worker_summary(workers))
    table(out/'mask-training.csv',rows(raw/'mask-training.csv'))
    table(out/'fits.csv',({k:v for k,v in r.items() if k not in
                           ('input_adapter_sha','final_adapter_sha','final_weights')} for r in fits))
    table(out/'handoffs.csv',workers)
    store(out/'summary.json',{k:v for k,v in summary.items() if k!='records'})
    store(out/'source.json',dict(records=summary['records'],pilot_sha256=digest(pilot),
          code={s:digest(HERE/s) for s in ('cost_report.py','resources.py','lease_audit.py','run_record.py','publish.py')},
          raw={p.name:digest(p) for p in sorted(raw.iterdir())},
          outputs={p.name:digest(p) for p in sorted(out.iterdir())}))
    return summary


def main():
    p=argparse.ArgumentParser()
    p.add_argument('runs',type=Path,help='GPU artifact root containing one directory per Run')
    p.add_argument('raw',type=Path)
    p.add_argument('out',type=Path)
    p.add_argument('--source',type=Path,help='replay precisely these registered run IDs')
    a=p.parse_args()
    roots=([a.runs/key for key in read(a.source)['records']] if a.source else
           [f.parent for f in a.runs.glob('*/run-record.json')])
    summary=publish(roots,a.raw,a.out)
    if a.source and read(a.source)!=read(a.out/'source.json'):
        raise ValueError('replay mismatch')
    print({k:summary[k] for k in ('runs','leases','failed_leases','training_branches','quality_arms',
                                 'calendar_s','verified_card_hours','worker_hours')})


if __name__=='__main__':
    main()
