"""Add a separately frozen, descriptive evidence analysis to P4 after its design seal."""
import argparse
import time
import unittest

from analysis6 import checked_csv
from common6 import DS, allocate, csv_rows, digest, hashfile, load, put, require, run_dir
import evidence_retention as retention
import effects
import grid as g
import prepare
import resample

LOCK=g.RUN/'retention.json'
FILES=('evidence_retention.py','test_evidence_retention.py','retention_run.py',
       '../adaptive/cache_maps.py','../../mechanism6.py')


def guard():
    return dict(sources={n:hashfile(g.DIR/n) for n in FILES},parent=hashfile(prepare.LOCK),
                fixed=list(retention.COVERED),tolerance=retention.AREA_TOLERANCE,
                order=list(retention.TRACE_ARMS),threshold='each policy uses its own strict cutoff')


def check():
    data=load(LOCK)
    require(guard()==data['spec'] and digest(data['spec'])==data['stamp'],'changed retention analysis')
    return data['stamp']


def freeze():
    start=guard()
    require(not LOCK.exists(),'already signed')
    suite=unittest.defaultTestLoader.loadTestsFromName('test_evidence_retention')
    result=unittest.TextTestRunner(verbosity=2).run(suite)
    require(result.wasSuccessful() and result.testsRun>=3 and not result.skipped
            and start==guard(),'retention unit tests')
    put(LOCK,dict(spec=start,stamp=digest(start),tests=result.testsRun,frozen=time.time()))
    print('retention seal',check())


def tag(ds):
    return 'conditional-retention-'+ds


def bindings(ds):
    name=resample.name(ds)
    previous=run_dir(name)/'analysis/accepted.json'
    meta=load(previous)
    require(meta['statistics']==hashfile(run_dir(name)/'accepted.json'),'missing statistics')
    return dict(retention=check(),parent=prepare.check(),analysis=hashfile(previous),
                test=hashfile(run_dir(prepare.tag('test',ds))/'accepted.json'))


def verify_counts(rows,quality):
    prefix=rows['retention_prefix']
    trans=rows['retention_transfers']
    counts={r['arm']:int(float(r['micro_tp'])) for r in quality}
    require(set(counts)==set(g.ARMS) and len(prefix)==9084 and len(trans)==26812,
            'bad number of traced policies')
    require({r['arm'] for r in prefix}==set(retention.COVERED)
            and all(r['micro_tp']==counts[r['arm']] for r in prefix),'micro count disagreement')
    require(len({(r['arm'],r['comparator']) for r in trans})==len(trans),'duplicate transition')
    for r in trans:
        a,side=r['arm'],r['comparator']
        ref=g.AP if side==g.AP else g.PROBES[a][side]
        require(ref==r['reference'] and r['gain']-r['loss']==counts[a]-counts[ref] and
                all(sum(r[k+'_'+t] for t in ('more','same','less'))==r[k] for k in ('gain','loss')),
                'direction or denominator drift')


def run(ds,verify):
    start,cpu=time.time(),time.process_time()
    spec=bindings(ds)
    deps=[resample.name(ds),prepare.tag('test',ds)]
    folder=run_dir(tag(ds)) if verify else allocate(tag(ds),[run_dir(n).name for n in deps],**spec)
    rows=retention.analyze_accepted(ds,spec['parent'])
    verify_counts(rows,effects.read(ds,'quality'))
    hashes={key:checked_csv(folder/(key+'.csv'),values,verify) for key,values in rows.items()}
    require(spec==bindings(ds),'changed input')
    prepare.fixed(folder/'accepted.json',dict(spec=spec,tables=hashes),verify)
    print('retention',ds,folder.name,hashes,'wall',time.time()-start,'cpu',time.process_time()-cpu,flush=True)


def read(ds,key):
    folder=run_dir(tag(ds))
    receipt=load(folder/'accepted.json')
    where=folder/(key+'.csv')
    require(receipt['spec']==bindings(ds) and receipt['tables'][key]['sha256']==hashfile(where),
            'unbound retention records')
    return csv_rows(where)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('dataset',choices=('seal',*DS))
    parser.add_argument('--verify',action='store_true')
    args=parser.parse_args()
    prepare.install()
    if args.dataset=='seal':
        freeze()
    else:
        run(args.dataset,args.verify)
