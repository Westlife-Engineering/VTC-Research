"""Bring together full-grid scores, expectations and numerical capacity diagnostics."""
from types import SimpleNamespace
from itertools import product
import argparse

from common6 import DS, csv_rows, hashfile, load, require, run_dir
from analysis6 import keyed
import assess_equal as a
import additional_tables as emit
from policy_run import SPLITS
from authority import AUTH

p=a.study


def bounds(tabs,stamp):
    n=0
    for ph,ds in SPLITS:
        src=p.tag(ph,ds)
        folder=run_dir(src+'-bounds')
        r=load(folder/'accepted.json')
        require(r['stamp']==stamp and r['run']==folder.name and
                load(folder/'config.json')['authorization']==AUTH and
                r['registration']==hashfile(folder/'config.json') and
                r['parent']==hashfile(run_dir(src)/'accepted.json') and
                r['order']==load(run_dir(src)/'accepted.json')['order'] and
                r['bounds']['sha256']==hashfile(folder/'bounds.csv') and
                all(v==hashfile(folder/(k+'.npy')) for k,v in r['arrays'].items()),'bounds receipt')
        n+=r['solved']
        rows=csv_rows(folder/'bounds.csv')
        require(len(rows)==r['bounds']['rows'] and
                all(row['phase']==ph and row['dataset']==ds for row in rows),'bounds rows')
        tabs['bounds'].extend(rows)
        tabs['inputs'].append(dict(phase=ph,dataset=ds,run=run_dir(src).name,accept=r['parent'],
            bounds=folder.name,lp_count=r['solved'],lp_accept=hashfile(folder/'accepted.json')))
    require(n==17030*8,'LP coverage')


def curves(ds,tables,quality):
    analytic=keyed([r for r in tables['expectation'] if r['dataset']==ds],'kind','arm')
    geo=keyed([r for r in tables['geometry'] if r['dataset']==ds],'arm')
    ints=keyed([r for r in tables['direction'] if r['dataset']==ds],'contrast','metric')
    for g,s in p.GRID:
        for first,second in zip(p.SIDE[::2],p.SIDE[1::2],strict=True):
            plus,minus=(a.side(g,s,name) for name in (first,second))
            h,l=plus[0],minus[0]
            out=dict(dataset=ds,group=g,dose=s,direction=first,arm=h,control=l)
            for m in ('micro_tp','fp','tp','auroc','ap'):
                ci=ints[h,m]
                for t in ('delta','joint_low','joint_high'):
                    out['sampled_'+m+'_'+t]=float(ci[t])
                out['high_'+m]=sum(float(quality[k][m]) for k in plus)/len(plus)
                out['low_'+m]=sum(float(quality[k][m]) for k in minus)/len(minus)
                require(abs(out['high_'+m]-out['low_'+m]-float(ci['delta']))<1.e-9,'pair drift')
                if m!='ap':
                    for kind in ('actual','only','removed'):
                        out[kind+'_'+m]=float(analytic[kind,h][m])-float(analytic[kind,l][m])
            for k in geo[h]:
                if k.startswith(('expected_','sampled_')):
                    out[k]=float(geo[h][k])-float(geo[l][k])
            require(abs(out['expected_change'])<1.e-9 and abs(out['expected_change_micro'])<1.e-9,
                    'unmatched replacement')
            tables['curves'].append(out)


def publish(verify):
    p.install()
    stamp=p.check()
    ids=emit.identity(SimpleNamespace(design=p,data=p.data),stamp,'P15',(*emit.PAST,'transmission'))
    selected=[p.POS[g,s,d,p.SEEDS[0]] for g,s,d in product(p.GROUP,(0.,1.),p.SIDE)]
    tabs,scores=emit.standard(a,stamp,ids,selected,('expectation','by_law','geometry'))
    bounds(tabs,stamp)
    for ds in DS:
        curves(ds,tabs,scores[ds])
    require(len(tabs['curves'])==168 and len(tabs['by_law'])==112*3*28,'all curves')
    require(p.check()==stamp,'stamp mismatch')
    emit.save(tabs,p.OUT,verify)


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--verify',action='store_true')
    publish(ap.parse_args().verify)
