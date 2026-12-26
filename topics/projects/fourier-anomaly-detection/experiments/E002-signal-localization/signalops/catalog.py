"""Specification for quality, timing and the independent held-out comparison."""
from . import spectral, relational
from .provenance import ARMS, BASE, HERE, ROOT, PLAN_SHA, checked, read, sha, digest, write


def flat(d):
    return [s for v in d.values() for s in v]


def catalog():
    assert sorted((*spectral.BASE,*relational.BASE)) == list(BASE)
    spec={'base':list(BASE)}
    for name in ('MECH','PARAM','AUX'):
        a,b=getattr(spectral,name),getattr(relational,name)
        assert not a.keys() & b.keys()
        spec[name.lower()]={**a,**b}
    all_ids=[*BASE,*flat(spec['mech']),*flat(spec['param']),*flat(spec['aux'])]
    assert len(all_ids) == len(set(all_ids))
    return spec


def suite(stage, arm, ref='main', lock=None):
    spec=catalog()
    if stage=='P3':
        assert ref=='main' and lock
        pairs=[p for p in lock['comparisons'] if p['arm']==arm]
        assert len(pairs)==len({p['family'] for p in pairs})<=2
        chosen={'R01','R02'} if any(p['family']=='R' for p in pairs) else set()
        for pair in pairs:
            chosen.update((pair['candidate'],pair['opponent']))
            chosen.update(spec['mech'].get(pair['candidate'],[]))
            if pair['candidate']=='Q10':
                chosen.add('Q03')
        return sorted(chosen)
    if ref!='main':
        assert stage=='P2b' and ref in {'ref2','ref3','M'} and not (arm=='M' and ref=='M')
        return [s for s in BASE if s.startswith('R')]
    return sorted([*BASE,*flat(spec['mech']),*(flat(spec['param']) if stage=='P2b' else [])])


def timing_suite(stage,arm,lock=None):
    # Latency of the main catalog and each mechanistic contrast, no tuning sweep.
    return suite('P2a' if stage=='P2b' else stage,arm,lock=lock)


def diagnostics(methods):
    aux=catalog()['aux']
    return sorted(m for k in methods for m in aux.get(k,()))


def invariants():
    checked(HERE/'PLAN.md',PLAN_SHA)
    ops=['spectral.py','relational.py','windows.py','catalog.py','integrals.cu','frontend.py','pixels.py']
    return dict(plan=PLAN_SHA, inputs=digest(read(ROOT/'meta/inputs.json')), catalog=catalog(),
                implementation={p:sha(HERE/'signalops'/p) for p in ops},
                backend=sha(ROOT/'build/integrals.so'),env=sha(ROOT/'meta/pip.freeze'), arms=ARMS,
                precision="FP32, TF32 off, CUDA deterministic cuDNN, one CPU thread, torch FFT cache 128 per process",
                calibration="strict > order ceil(0.95*(n+1)), native effective ceil(N/1000) top mean",
                spatial="source raster bilinear pixel centers, two nonoverlap squares at 5,10,20%, fractional top-1% ties",
                robustness="fixed 10% area, permille 1,5,10,20 for 32 bases",
                alpha=0.05,bootstrap=2000,seed=42,random_pair_seeds=list(range(42,62)),batch=1,
                timing="5 warmups per shape/method; 2 forward and 2 reverse passes, sync wall, whole query",
                historical_exposure="E001 P0 metadata and previous experiment overlap disclosed, no confirmation outcomes used at freeze",
                extension="§2.6 separate exploratory program excluded from P0–P3 main study")
