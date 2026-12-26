"""A separate development Run. Reuse the archived grid loader and bind anonymous RGB by UID."""
from __future__ import annotations
from contextlib import contextmanager
from concurrent.futures import ThreadPoolExecutor
import argparse
from pathlib import Path
import shutil
import sys

from postmap import prepare as parent
from postmap.prepare import BASE,PREV,archive,copy_verified,POOL
from signalops.provenance import ROOT,HERE,ARMS,checked,sha,write,read,digest,stamp,new_id
from .operators import SPECS

STUDY = ROOT/'stages/regrid'
LOCK = STUDY/'lock.json'
RGB = ROOT/'meta/anonymous-rgb.json'
PAIRS = [(name,c) for name,s in SPECS.items() for c in s['controls']]
PRIOR = parent.protocol
SNAPSHOT = parent.snapshot
RUN = '20261226T030958Z-gpu41-d5f0f74099c743e980c6d5eeff15630a'


def snapshot(label):
    record = SNAPSHOT(label)
    target = ROOT/'source'/label
    for src in sorted((HERE/'regrid').rglob('*')):
        if src.suffix in ('.py','.md'):
            rel = src.relative_to(HERE)
            (target/rel).parent.mkdir(parents=True,exist_ok=True)
            shutil.copyfile(src,target/rel)
            record['files'][str(rel)] = sha(target/rel)
    record['source'] = digest(record['files'])
    write(target/'fingerprints.json',record['files'])
    return record


def stage_scope():
    if ROOT.name!=RUN or any((ROOT/'stages'/s).exists() for s in
                         ('postmap','extension','sifting','mechanism','frequency','P3','dispersion')):
        raise ValueError('Independent regrid development directory required')
    assert not (ROOT/'meta/confirm-pixels.json').exists()


def install_rgb():
    pool = read(checked(ROOT/'meta/pool.json',POOL))
    uids = [u for d in pool.values() for group in ('cal','queries') for u in d[group]]
    assert len(uids)==len(set(uids))==582
    source = read(checked(ROOT/'meta/dev-pixels.json',archive()['meta/dev-pixels.json']))
    allowed = {u:source[u] for u in uids}
    assert all(r['uid']==u and set(r)=={'rgb','source','uid','shapes'} and set(r['shapes'])==set(ARMS)
               and all(set(v)=={'width','height','rgb'} for v in r['shapes'].values()) for u,r in allowed.items())
    def copy(u):
        copy_verified(BASE/'rgb'/(u+'.npy'),ROOT/'rgb'/(u+'.npy'),source[u]['source'])
    with ThreadPoolExecutor(6) as pool:
        list(pool.map(copy,uids))
    write(RGB,allowed)
    return sha(RGB)


def protocol():
    p = PRIOR()
    p.update(stage='regrid',version=1,methods=SPECS,order=list(SPECS),pairs=PAIRS,
        input='E001 M.ref.16 + corresponding same-arm effective RGB',
        cost='CPU combined ranking intervention and checks only',anonymous_rgb=sha(RGB),
        tie='twice midrank, then original value and row order',gate_source='Raw',
        negative_control='native pixel centers, no interpolation, fractional top 1% at ties')
    paths = sorted((HERE/'regrid').glob('*.py')) + sorted((HERE/'regrid').glob('*.md'))
    paths += [HERE/'postmap/analysis.py',HERE/'expansion/interpret.py']
    p['source'].update({str(f.relative_to(HERE)):sha(f) for f in paths})
    return p


@contextmanager
def configured():
    stage_scope()
    settings = dict(STUDY=STUDY,LOCK=LOCK,SPECS=SPECS,PAIRS=PAIRS,protocol=protocol,snapshot=snapshot)
    before = {k:getattr(parent,k) for k in settings}
    try:
        for k,v in settings.items():
            setattr(parent,k,v)
        yield parent
    finally:
        for k,v in before.items():
            setattr(parent,k,v)


def verify():
    with configured():
        return parent.verify()


def lock(tests):
    stage_scope()
    assert not LOCK.exists() and ' passed' in tests.read_text() and 'failed' not in tests.read_text()
    staged = parent.install()
    staged['meta/anonymous-rgb.json'] = install_rgb()
    with configured():
        spec = protocol()
        write(LOCK,dict(hash=digest(spec),at=stamp(),protocol=spec,imported=staged,source=snapshot(new_id()),
                  tests=str(tests),test_sha=sha(tests),cmd=sys.argv))
        print('locked',parent.verify())


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('mode',choices=('lock','import'))
    parser.add_argument('--tests',type=Path)
    args = parser.parse_args()
    if args.mode=='lock':
        lock(args.tests)
    else:
        with configured():
            parent.extract()
