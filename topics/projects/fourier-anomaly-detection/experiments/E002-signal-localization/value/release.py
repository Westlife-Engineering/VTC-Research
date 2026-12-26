"""Build descriptive releases after the transfer Run is closed. CPU only."""
from __future__ import annotations

import argparse
import csv
import gzip
from io import StringIO
import json
import math
import os
from pathlib import Path

from signalops.provenance import HERE,ROOT,digest,sha,write,new_id,checked,read
from redistribution.space import guard
from transfer.archive import snapshot,REPO
from . import atlas,model,fusion,bounds,reliability,development,history,misses

OUT=HERE/'results/value'
COMPRESS={'atlas','atlas_class','atlas_timing','atlas_controls','model_classes','concordance_class'}
MODULES=(atlas,model,fusion,history,development,misses)
PRIVATE={'uid','file','image_id','path','group','mask','key','prediction'}


def encode(records):
    assert records
    keys=list(records[0])
    assert not set(keys).intersection(PRIVATE)
    table=StringIO()
    writer=csv.DictWriter(table,fieldnames=keys,lineterminator='\n')
    writer.writeheader()
    for r in records:
        assert set(r)==set(keys)
        assert all(v is None or isinstance(v,str) or math.isfinite(v) for v in r.values()),r
        writer.writerow(r)
    return table.getvalue().encode('utf-8')


def identity():
    files=sorted(set(p for module in MODULES for p in module.SOURCES))
    parents=history.parents(files)
    sources={str(p.relative_to(REPO)):sha(p) for p in files+parents}
    local=HERE/'value'
    code={str(p.relative_to(REPO)):sha(p) for p in sorted(local.glob('*.py'))
          if p.name not in ('archive.py','recheck.py','viewer.py','viewcheck.py')}
    code[str((local/'README.md').relative_to(REPO))]=sha(local/'README.md')
    return dict(sources=sources,versions=code,parents=[p.stem for p in parents],
                restriction='archived summaries + A0 M only for raw descriptive work; no fitted rules',
                env=sha(ROOT/'meta/pip.freeze'),gpu_hours=0)


def data():
    tables={}
    for module in (history,atlas,model,fusion):
        result=module.build()
        print(module.__name__,{k:len(v) for k,v in result.items()},flush=True)
        assert not set(result).intersection(tables)
        tables.update(result)
    tables.update(misses.build(tables['model_classes']))
    src=ROOT.parent/read(development.TRANSFER)['run']
    assert src!=ROOT and src.parent==ROOT.parent
    labels,image,regs,quality=development.admitted(src)
    tables.update(bounds.build(labels,image,regs))
    query,signal,cal=development.collect(src,labels,image,quality)
    tables.update(reliability.build(labels,image,query,signal,cal))
    return tables


def run(check):
    assert __debug__ and not os.environ.get('CUDA_VISIBLE_DEVICES')
    if check:
        assert ROOT.name==read(OUT/'evidence.json')['run']
    else:
        assert not (HERE/'results/runs'/(ROOT.name+'.json')).exists() and not (OUT/'evidence.json').exists()
    guard()
    initial=identity()
    assert ROOT.name not in initial['parents']
    key=digest(initial)
    attempt=new_id()
    if not check:
        snap=snapshot(['value'],[HERE/'value/review.html',HERE/'transfer/archive.py',HERE/'signalops/provenance.py',
                    HERE/'redistribution/space.py',HERE/'redistribution/run.sh',HERE/'redistribution/record.sh'])
        write(ROOT/'meta'/('start-'+attempt+'.json'),dict(config=initial,protocol=key,**snap))
    tables=data()
    assert initial==identity()
    guard()
    dest=OUT if check else ROOT/'release'/attempt
    if not check:
        dest.mkdir(parents=True)
    output={}
    for k,v in tables.items():
        bl=encode(v)
        if k in COMPRESS:
            bl=gzip.compress(bl,compresslevel=9,mtime=0)
        path=dest/(k+'.csv'+('.gz' if k in COMPRESS else ''))
        if not check:
            with path.open('xb') as f:
                f.write(bl)
        assert path.read_bytes()==bl,k
        output[path.name]=sha(path)
    manifest=dict(**initial,protocol=key,run=ROOT.name,published=output,
                  rows={k:len(v) for k,v in tables.items()})
    if check:
        assert read(OUT/'evidence.json')==manifest
    else:
        write(dest/'evidence.json',manifest)
    print('verified' if check else 'created private release',dest,manifest['rows'],key)


def publish(name):
    """Admit only a complete private attempt after an independent table check."""
    from . import recheck
    assert len(Path(name).parts)==1 and name not in ('.','..','') and '-gpu39-' in name
    source=ROOT/'release'/name
    meta,_=recheck.validate(source)
    assert meta['run']==ROOT.name and digest(identity())==meta['protocol']
    ready=read(ROOT/'meta'/('start-'+name+'.json'))
    assert ready['protocol']==meta['protocol']
    OUT.mkdir(parents=True,exist_ok=True)
    for k in [*meta['published'],'evidence.json']:
        raw=(source/k).read_bytes()
        if not (OUT/k).exists():
            with (OUT/k).open('xb') as f:
                f.write(raw)
        assert (OUT/k).read_bytes()==raw
    seal=ROOT/'meta/released.json'
    final=dict(attempt=name,protocol=meta['protocol'],evidence=sha(OUT/'evidence.json'))
    if not seal.exists():
        write(seal,final)
    assert read(seal)==final
    print('published',name,meta['run'])


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    group=parser.add_mutually_exclusive_group()
    group.add_argument('--check',action='store_true')
    group.add_argument('--publish')
    args=parser.parse_args()
    if args.publish:
        publish(args.publish)
    else:
        run(args.check)
