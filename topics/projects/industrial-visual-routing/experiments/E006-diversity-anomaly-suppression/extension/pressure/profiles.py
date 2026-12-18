"""Audit the actual normal images shared by the 18 distinct previous-panel winners."""
import argparse
from collections import Counter
from point import VM, REF, OUT, lib, TOL, write, require


def tables(ds):
    def read(table):
        return lib.csv_rows(OUT/ds/(table+'.csv'))
    alerts=read('alerts')
    index=read('alert_index')
    panel=[int(v['index']) for v in index if int(v['prior'])]
    rows=[v for v in read('omission') if int(v['known_winner']) and v['group']=='previous']
    assert len(panel)==18 and all(len(a['marks'])==len(index) for a in alerts)
    assert len({a['key_sha'] for a in alerts})==len(alerts)
    cat=sorted({v['removed'] for v in rows})
    counts=Counter()
    for a in alerts:
        n=sum(int(a['marks'][i]) for i in panel)
        assert n==int(a['winner'])
        counts[a['category'],n]+=1
    summaries=[]
    for c in ['ALL',*cat]:
        sub=[x for x in rows if c=='ALL' or x['removed']==c]
        assert len(sub)==len(panel)*(len(cat) if c=='ALL' else 1)
        def flag(v):
            lost=''.join(k for k,vv in (('M',int(float(v['micro_margin'])<1)),
                  ('F',float(v['fp_margin'])<0),('R',float(v['auroc_margin'])< -TOL)) if vv)
            require(int(not lost)==int(v['passed']),'omission')
            return lost or 'pass'
        r=Counter(flag(v) for v in sub)
        same=[v for v in alerts if (c=='ALL' or v['category']==c) and int(v['winner'])==len(panel)]
        summaries.append(dict(dataset=ds,category=c,trials=len(sub),
            **{k:r[k] for k in ('pass','M','F','R','MF','MR','FR','MFR')},
            shared_fp=len(same),outside_band=sum(v['winner_near']=='0' for v in same),
            shared_with_all_24=sum(int(v['control'])==24 for v in same),
            **{ref:sum(int(a['marks'][next(int(v['index']) for v in index if v['arm']==ref)])
                         for a in same) for ref in REF}))
    return summaries


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--verify',action='store_true')
    verify=ap.parse_args().verify
    write(OUT,'profiles',[r for ds in VM for r in tables(ds)],verify)
