"""Where do the signs point when each question receives only the opposite row?"""
import numpy as np
from common import read_jsonl,parent_file
from scorecard import parents,read,table
from rowlink import mask_score
from binding.panel import CS


def trace(mrun):
    s=read(mrun)
    orig=read_jsonl(parent_file(s['run'],'events.jsonl'))
    rec=read_jsonl(parent_file(mrun,'masks.jsonl'))
    lookup={(t['id'],t['u'],t['v']):t for t in orig}
    rows=[]
    for mode in ['shared','drop-other','drop-target','drop-bg','normal-other','normal-target','normal-bg']:
        for u,v in CS:
            pred=[]
            for t in rec:
                if (u,v)!=(t['u'],t['v']):
                    continue
                z=[]
                for j in (0,1):
                    if mode=='shared':
                        a=lookup[t['id'],u,v]['arms']['both']
                    else:
                        op,which=mode.split('-')
                        tag=dict(other=['lower','upper'],target=['upper','lower'],bg=['bg','bg'])[which][j]
                        a=t['arms'][op+'_'+tag]
                    d=[x-y for x,y in a['pair'][4*j:4*j+4]]
                    z.append([d[0]-d[2],d[1]-d[3]])
                pred.extend(zip(*z))
            q,r=np.asarray(pred).T
            both=(q*u>0)&(r*v>0)
            wrong=(q*u<0)&(r*v<0)
            exchange=(q*v>0)&(r*u>0)
            same=q*r*u*v>0
            assert np.array_equal(same,both|wrong)
            rows.append(dict(model=s['model']+'B',arm=mode,u=u,v=v,n=len(q),
                       located=int(both.sum()),double_wrong=int(wrong.sum()),eq=int(same.sum()),
                       opposite=int(exchange.sum()),tie=int((q*r==0).sum()),
                       upper_red_mean=float(q.mean()),lower_red_mean=float(r.mean())))
    return rows


if __name__=='__main__':
    mask_score.main()
    p=parents()
    table('rowlink-exchange.csv',trace(p[0])+trace(p[2]))
