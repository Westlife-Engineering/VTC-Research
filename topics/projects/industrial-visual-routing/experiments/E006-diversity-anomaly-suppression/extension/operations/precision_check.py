"""Resolve the small observed gap to the KSDD2 fixed comparator by integer tie counts."""
from argparse import ArgumentParser
from collections import defaultdict
from fractions import Fraction
import numpy as np
from choice import ix,read_peaks,route,ENDPOINTS
from compare_results import rows,table,OV
from common6 import keyset,require
from stages import COMBINED,check,load_scores


def rational(x,y):
    cells=defaultdict(lambda:[0,0])
    for score,target in zip(x,y,strict=True):
        cells[float(score)][int(target)]+=1
    n=p=0
    total=Fraction()
    for score,(neg,pos)in sorted(cells.items(),reverse=True):
        p+=pos
        n+=pos+neg
        total+=Fraction(p*pos,n)
    assert p==110 and n==1004
    return total/p,len(cells)


def main():
    p=ArgumentParser()
    p.add_argument('--verify',action='store_true')
    a=p.parse_args()
    ix.install()
    grid=ix.scan.open_grid()
    axes=ix.u.signed_axes()
    test,scores=ix.u.read_scores('KSDD2','test')
    q,bank=load_scores('test','KSDD2',check())
    assert keyset(q)==keyset(test)
    y=[bool(r['gold']) for r in q]
    raw=np.column_stack([scores[x]for x in ENDPOINTS])
    assert np.array_equal(raw.view('uint64'),bank[:,[COMBINED.index(x)for x in ENDPOINTS]].view('uint64'))
    endpoints={r['arm']:float(r['KSDD2_AP']) for r in rows(OV/'fixed.csv')}
    refs=[r for r in rows(OV/'fixed.csv') if r['kind']=='fixed']
    anchor='X_RM_2_LR'
    require([r['arm']for r in refs if endpoints[r['arm']]>=endpoints[anchor]]==[anchor],'largest fixed AP')
    cases={anchor:bank[:,COMBINED.index(anchor)]}
    for r in read_peaks():
        a_sel=route(r,'KSDD2','test',grid[2],axes)
        cases[r['position']]=raw[np.arange(len(q)),a_sel]
    out=[]
    for name,s in cases.items():
        score,ties=rational(s,y)
        if name==anchor:ref=score
        assert abs(float(score)-endpoints[name])<1.e-13
        gap=score-ref
        out.append(dict(arm=name,distinct_scores=ties,AP=float(score),exact_AP=str(score),
                        difference_pp=float(gap*100),exact_difference_pp=str(gap*100)))
        print(name,ties,float(score),float(gap*100))
    table(OV/'ksdd2_exact.csv',out,a.verify)

if __name__=='__main__':
    main()
