"""Regenerate resource tables from immutable B1 records. Keep timing boundaries separate."""
import argparse
from pathlib import Path
from statistics import median

import timing_results as t
from publish import table
from run_record import store,digest


def export(out,attempts):
    workers=t.load(attempts)
    report=t.summarize(workers)
    endpoint,paired,modules,bank,quality,rollup=[],[],[],[],[],[]
    for w,worker in zip(report['timing_workers'],workers,strict=True):
        ident=dict(run_id=worker['path'].parents[1].name,policy=w['policy'],instrumented=int(w['instrumented']))
        for r in w['timing']:
            endpoint.append(dict(**ident,arm=r['arm'],round=r['round'],n=r['n'],
                p50_ms=r['ms']['p50'],p95_ms=r['ms']['p95'],
                **{k:v for k,v in r.items() if k.endswith('_bytes') and k!='reference_bytes'},
                **{k+'_ref_bytes':v for k,v in r['reference_bytes'].items()}))
        for r in w['paired']:
            paired.append(dict(**ident,arm=r['arm'],versus=r['versus'],round=r['round'],n=r['n'],
                      p50_delta_ms=r['delta_ms']['p50'],p95_delta_ms=r['delta_ms']['p95']))
        for r in w['modules']:
            item=dict(**ident,arm=r['arm'],stage=r['module'])
            for clock in ('host_ms','stream_ms'):
                values=r[clock] or {}
                for p in ('p50','p95'):
                    item[p+'_'+clock]=values.get(p)
            modules.append(item)
        for r in w['quality']:
            quality.append(dict(**ident,**r))
        if w['bank']:
            b=w['bank']
            rows=t.read(worker['path']/'bank.json')['references']
            costs=('load_s','vision_or_cache_s','pool_s','prep_s','store_s')
            bank.append(dict(**ident,views=b['views'],a_views=b['a_views'],storage=b['storage'],
                       build_s=b['wall_s'],build_peak_bytes=b['build_peak'],
                       **{k+'_bytes':v for k,v in b['bytes'].items()},
                       **{k:sum(x[k] for x in rows) for k in costs},
                       **{'p50_'+k:median(x[k] for x in rows) for k in costs}))
        if not w['instrumented']:
            for name in w['arms']:
                rows=[r for r in w['timing'] if r['arm']==name]
                timing=dict(**ident,arm=name,rounds=len(rows),n_per_round=rows[0]['n'])
                for p in ('p50','p95'):
                    values=[r['ms'][p] for r in rows]
                    for label,stat in (('min',min),('median',median),('max',max)):
                        timing[f'{p}_{label}_ms']=stat(values)
                timing.update(peak_allocated_gib=max(r['peak_bytes'] for r in rows)/2**30,
                              peak_extra_mib=max(r['peak_extra_bytes'] for r in rows)/2**20,
                              peak_reserved_gib=max(r['reserved_bytes'] for r in rows)/2**30)
                rollup.append(timing)
    out.mkdir(parents=True,exist_ok=False)
    for name,rows in [('endpoint',endpoint),('paired',paired),('modules',modules),
                      ('bank',bank),('quality',quality),('rounds',rollup)]:
        table(out/(name+'.csv'),rows)
    sources=[{k:w[k] for k in ('attempt','policy','instrumented','hashes','protocol','device','arms')}
             for w in report['timing_workers']]
    store(out/'source.json',dict(sources=sources,alignment=report['cross_run_checks'],
        code={p.name:digest(p) for p in map(Path,(__file__,t.__file__))},
        outputs={p.name:digest(p) for p in sorted(out.iterdir())}))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('out',type=Path)
    p.add_argument('attempts',nargs='+',type=Path)
    args=p.parse_args()
    export(args.out,args.attempts)
