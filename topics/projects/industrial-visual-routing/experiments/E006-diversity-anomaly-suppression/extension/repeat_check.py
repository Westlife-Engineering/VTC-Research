"""Cross-run exact comparison of replayed selections, visual readouts and score witnesses."""
import hashlib
import os
from pathlib import Path
import sys
from collections import Counter, defaultdict

import numpy as np
from common6 import ALL, DS, cohort, digest, hashfile, keyset, load, require, run_dir
from analysis6 import checked_csv

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE/'severity'))
import risk as p3
import experiment as r3
import replay_context as r2
import routing as p2
import policy_run as r1
import policy as p1
from verification.archived import install

STUDIES=(
    ('P1',r1,tuple(p1.ROUTES),tuple(a for a in p1.DIAGNOSTICS if a.startswith('DIRECT_')),p1.ALL_IDS),
    ('P2',r2,p2.ACTIVE,p2.DET,p2.ARM_IDS),
    ('P3',r3,p3.PATHS,p3.DETECTORS,p3.ARM_IDS),
)
SPLITS=r1.SPLITS
SCOPES=(*DS,'all')


def hashes(b):
    t=np.ascontiguousarray(b.T)
    return [hashlib.sha256(v).digest() for v in t]


def read(study,phase,ds):
    name,lib,policy,visual,arms=study
    q,mat,c,*_=lib.data(phase,ds)
    require(keyset(q)==keyset(cohort(ds,phase)[1]) and c.shape==(len(q),len(policy))
            and mat.shape==(len(q),len(arms)),'replay size')
    loc=[arms.index(a) for a in policy]
    require(np.array_equal(np.take_along_axis(mat[:,:len(ALL)],c,axis=1),mat[:,loc]),'selected scores')
    ih=hashes(c.astype('<i2',copy=False))
    sv=hashes(mat[:,loc+[arms.index(a) for a in visual]].astype('<f8',copy=False))
    for i,arm in enumerate(policy+visual):
        yield (name,arm,'selector' if i<len(policy) else 'visual'),(ih[i] if i<len(policy) else sv[i],sv[i])


def run(verify=False):
    require(os.environ['CUDA_VISIBLE_DEVICES']=='','CPU only')
    install()
    rows=defaultdict(list)
    for item in STUDIES:
        for phase,ds in SPLITS:
            for k,value in read(item,phase,ds):
                rows[k].append((phase,ds,value))
    info=[]
    summary=[]
    for scope in SCOPES:
        seen={}
        seen_scores={}
        grouped=defaultdict(list)
        for (exp,arm,kind),sections in rows.items():
            require(len(sections)==7,'missing partition')
            pairs=[v for p,d,v in sections if scope=='all' or (p in ('cal','test') and d==scope)]
            require(len(pairs)==(7 if scope=='all' else 2),'wrong partitions')
            h,s=[hashlib.sha256(b''.join(c)).hexdigest() for c in zip(*pairs)]
            first,other,score=seen.setdefault((kind,h),(exp,arm,s))
            require(score==s,'nonidentical readout for identical decisions')
            sf,sa=seen_scores.setdefault((kind,s),(exp,arm))
            record=dict(scope=scope,stage=exp,kind=kind,arm=arm,first_stage=first,first_arm=other,
                        earlier_stage=int(first!=exp),distinct=int((exp,arm)==(first,other)),
                        first_score_stage=sf,first_score_arm=sa,signature=h if scope=='all' else '')
            info.append(record)
            grouped[exp,kind].append(record)
        for (exp,kind),v in grouped.items():
            summary.append(dict(scope=scope,stage=exp,kind=kind,rows=len(v),
                    equal_prior=sum(row['earlier_stage'] for row in v),
                    additions=sum(row['distinct'] for row in v),
                    distinct_scores=sum((row['stage'],row['arm'])==
                                      (row['first_score_stage'],row['first_score_arm']) for row in v)))
        print(scope,summary[-6:],flush=True)
    for k,rows in (('equivalence',info),('unique_rules',summary)):
        print(k,checked_csv(HERE/'results'/(k+'.csv'),rows,verify))


if __name__=='__main__':
    run('--verify' in sys.argv)
