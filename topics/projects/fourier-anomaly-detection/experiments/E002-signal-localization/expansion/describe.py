"""Isolated follow-up to the sealed §2.6 primary tables. Descriptive support only."""
from __future__ import annotations

import sys
from signalops.provenance import read,sha,checked,write,new_id,t0,elapsed,ARMS
from .catalog import OPS,OUTPUTS,DIAGNOSTIC_PAIRS,contrasts as planned
from .runner import STUDY,require,snapshot
from .interpret import contrasts,read_csv


def main():
    start = t0()
    source = snapshot(new_id())
    cert = require('quality')
    tables = STUDY/'tables'
    record = read(tables/'metrics.json')
    assert record['protocol']==cert['protocol'] and record['input']==sha(STUDY/'scored/score.json')
    for f,h in record['files'].items():
        checked(tables/f,h)
    out = STUDY/'interpretation'
    out.mkdir(exist_ok=True)
    # Use *all* required comparators at once. The primary study admits no new candidate.
    required = {m:list(s['controls']) for m,s in OPS.items() if s['controls']}
    for name in ('paired.csv','class_metrics.csv','weak.csv'):
        (out/name).write_bytes((tables/name).read_bytes())
    p,head = contrasts(out,required)
    assert len(p)==4*(len(list(planned()))+len(DIAGNOSTIC_PAIRS))
    assert len(head)==4*len(required)
    # Read every diagnostic response from the same pre-existing panel regardless of performance.
    db = read_csv(tables/'macro_metrics.csv')
    main = db[(db.area==10)&(db.db=='equal-db')&db.method.isin(OUTPUTS)].copy()
    main['parent'] = main.method.map(OUTPUTS)
    main['role'] = ['auxiliary' if m!=k else ('operator' if m in required else 'control')
                    for m,k in zip(main.method,main.parent)]
    parent = main[main.method==main.parent][['arm','method','coverage','miss']].rename(
             columns=dict(method='parent',coverage='parent_coverage',miss='parent_miss'))
    joined = main.merge(parent,on=['arm','parent'],validate='many_to_one')
    assert len(joined)==len(OUTPUTS)*len(ARMS)
    assert joined.loc[joined.role=='auxiliary','method'].nunique()==len(OUTPUTS)-len(OPS)
    joined['d_coverage'] = joined.coverage-joined.parent_coverage
    joined['d_miss'] = joined.miss-joined.parent_miss
    joined[['arm','method','role','parent','coverage','miss','first','weighted','ap','gated_coverage','gated_actual',
            'false_open','d_coverage','d_miss','tiny_images_scored','tiny_groups_scored','tiny_regions_scored',
            'tiny_regions_covered_50_draws','tiny_complete_miss_draws','empty_images']].to_csv(out/'responses.csv',index=False)
    files = {p.name:sha(p) for p in sorted(out.glob('*.csv'))}
    write(out/'receipt.json',dict(source=source,protocol=cert['protocol'],tables=sha(tables/'metrics.json'),
                                    execution=elapsed(start),cmd=sys.argv,files=files))
    print('diagnostic comparisons',len(p),'families',len(head),'all controls fixed',int(head.fixed_all.sum()))


if __name__=='__main__':
    main()
