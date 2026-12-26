"""Full development inputs for the additional spectral diagnostics. No new split or model outputs."""
import os
from pathlib import Path
import shutil
from concurrent.futures import ThreadPoolExecutor

from signalops.provenance import HERE, ROOT, ARMS, checked, digest, elapsed, read, write, sha, t0
from signalops.prepare import META, manifest
from expansion.prepare import BASE, CUDA

PREV = Path(os.environ['E002_PREV'])
SOURCE = { 'inputs.json':'718987d3fb9d549cc6df9ce49f9fe30e51394ccbe187ae0d7fe045205a7d3d73',
    'dev-pixels.json':'1867f80b24c80c36ac10d0de449ed2ed028a62d2e879f7cc6fc787aff495446e',
    'dev-verified.json':'0452c49940380501ebccab498d6b1814891b4909f3e2a5e3298b15516f225f9c'}


def install(relative,source,checksum):
    target = ROOT/relative
    checked(source,checksum)
    if not target.exists():
        target.parent.mkdir(exist_ok=True,parents=True)
        shutil.copyfile(source,target)
        target.chmod(0o600)
    return checked(target,checksum)


def main():
    start = t0()
    assert ROOT not in (BASE,PREV)
    for f,v in SOURCE.items():
        checked(BASE/'meta'/f,v)
    prior = read(BASE/'meta/inputs.json')
    install('meta/anonymous.key',BASE/'meta/anonymous.key',prior['key_sha256'])
    install('build/integrals.so',BASE/'build/integrals.so',CUDA)
    install('build/nearest.so',PREV/'build/nearest.so','cc874de67c000f98b56753672052bc13b6435a60c82206c89d41c105e8980235')
    checked(META/'pip.freeze',sha(BASE/'meta/pip.freeze'))
    ids,cfg = manifest()
    assert digest(cfg)==digest(prior)
    pixels = read(BASE/'meta/dev-pixels.json')
    assert digest(pixels)==read(BASE/'meta/dev-verified.json')['decoded']
    support = read(checked(PREV/'meta/audit.json','e3f02eda357755d7989d3b15fac18c1b68a9c2aa36193c35aa0202eb35ecaf9c'))
    subset = read(PREV/'meta/pool.json')
    assert digest(subset)==support['pool']
    refs = read(PREV/'private/roster.json')
    assert digest(refs)==support['roster']
    extra = read(PREV/'meta/pixels.json')
    assert digest(extra)=='d6699c7706302aa654c0d025acd0fe7fc3b5eb31e43d9179919d3f805ad95295'
    for u in set(pixels) & set(extra):
        assert pixels[u]==extra[u]
    scope = {}
    sources = {}
    for category,s in cfg['stages']['P2b'].items():
        bank = subset[category]['bank']
        assert bank[:3]==[s['refs'][k] for k in ('ref','ref2','ref3')]
        assert s['cal']==subset[category]['cal']
        assert set(subset[category]['queries']) <= set(s['queries'])
        assert len(bank)==16 and all(refs[u]['role']=='bank' for u in bank)
        assert all(ids[u]['role']=='dev' for u in s['queries'])
        assert all(ids[u]['role']=='cal' and not ids[u]['label'] for u in s['cal'])
        assert set(s['timed'])<=set(s['queries'])
        for u in [*s['queries'],*s['cal'],*bank]:
            assert u not in sources
            if u in pixels:
                sources[u] = BASE
            else:
                assert u in bank
                sources[u] = PREV
                pixels[u] = extra[u]
        scope[category] = dict(**s,bank=bank)
    assert len(sources)==len(pixels)==1272
    assert sum(len(s['queries']) for s in scope.values())==926
    assert sum(len(s['cal']) for s in scope.values())==234
    assert len({u for s in scope.values() for u in s['bank']})==112
    # Copy immutable .npy bytes. Never change an inode in either parent.
    def copy(pair):
        u,src = pair
        assert set(pixels[u]['shapes'])==set(ARMS)
        install('rgb/'+u+'.npy',src/'rgb'/(u+'.npy'),pixels[u]['source'])
    with ThreadPoolExecutor(6) as pool:
        list(pool.map(copy,sources.items()))
    write(META/'inputs.json',cfg)
    write(META/'pixels.json',pixels)
    write(META/'pool.json',scope)
    done = dict(scope=digest(scope),decoded=digest(pixels),inputs=digest(cfg),version=sha(__file__),
                parent=BASE.name,bank_run=PREV.name,nested_bank=digest(subset),n=len(pixels),
                git=(META/'git-head').read_text().strip(),source=SOURCE,execution=elapsed(start))
    write(META/'prepared.json',done)
    print(done,flush=True)


if __name__=='__main__':
    main()
