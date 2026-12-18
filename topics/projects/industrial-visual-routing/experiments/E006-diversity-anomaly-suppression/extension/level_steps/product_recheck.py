"""Audit the 2->1 residual, with the same test normal removed from both AP rankings."""
import argparse
from collections import defaultdict
import numpy as np
from step_assess import s,p,rs,check,install,run_dir,require,load,hashfile,checked_csv,DS,LOCK,read_calibration


def ranking(pos,neg):
    retained=len(pos)-np.searchsorted(np.sort(pos),pos,side='left')
    ahead=neg[None,:]>=pos[:,None]
    total=retained+ahead.sum(1)
    ap=np.mean(retained/total)
    jack=(retained[:,None]/(total[:,None]-ahead)).mean(0)
    return float(ap),jack


def split(y,b,v,high):
    pb,pv=b[y],v[y]
    nb,nv=b[~y],v[~y]
    a,j=ranking(pb,nb)
    z,t=ranking(pv,nv)
    pos,_=ranking(pv,nb)
    neg,_=ranking(pb,nv)
    above=nb>=np.quantile(nb,.95)
    tail,_=ranking(pb,np.where(above,nv,nb))
    body,_=ranking(pb,np.where(above,nb,nv))
    w=t-j
    lo=~high[y]
    require(np.array_equal(pv[~lo],pb[~lo]),'unexpected change to highest level')
    counts=[len(nb),int(above.sum()),len(pb),int(lo.sum())]
    return dict(zip(('normal','tail','positive','lower_pos'),counts,strict=True),
                base=a,changed=z,delta=z-a,positive_only=pos-a,normal_only=neg-a,
                tail_only=tail-a,body_only=body-a,positive_share=.5*(pos-a+z-neg),
                normal_share=.5*(neg-a+z-pos),min_drop=w.min(),max_drop=w.max(),
                max_influence=np.max(abs(w-(z-a))),fragile=int(w.min()<=0<=w.max())),w


def rows(d,stamp):
    name='steps-assess-'+d
    q,x,m=s.data('test',d,load(LOCK)['spec']['parent'])
    folder=run_dir('steps-cal-'+d)
    require(hashfile(folder/'cuts.json')==load(folder/'accepted.json')['cuts'],'cuts')
    cuts=read_calibration(folder/'cuts.json')
    known={(r['category'],r['arm']):r for r in rs.read(name,'by_product',stamp)}
    records=[]
    cat=np.array([v['category'] for v in q])
    for c in sorted(cuts.cuts):
        idx=cat==c
        y=np.array([bool(v['gold']) for v in q])[idx]
        mi=np.array([bool(v.get('micro')) for v in q])[idx]
        z=x[idx]
        for signal in p.SOURCE:
            for prefix in s.PRE:
                series=[]
                start=len(records)
                for t in p.T:
                    if not 1<=t<=3:
                        continue
                    key=signal,'U4',t
                    a,b=(prefix+p.SEEN[(*key,mask)] for mask in (0,4))
                    high=m['base_level'][idx,p.GROUP_INDEX[key]]==3
                    u,v=(z[:,p.ARM_INDEX[arm]] for arm in (a,b))
                    l,r=(cuts.cuts[c][arm] for arm in (a,b))
                    row,w=split(y,u,v,high)
                    series.append(w)
                    require(abs(row['base']-float(known[c,a]['ap']))<1.e-12 and
                            abs(row['changed']-float(known[c,b]['ap']))<1.e-12,'unmatched AP')
                    for k,sub in (('micro_tp',mi),('fp',~y)):
                        ref=(u[sub]>l).sum()
                        row[k+'_fixed']=int((v[sub]>l).sum()-ref)
                        row[k+'_refit']=int((v[sub]>r).sum()-ref)
                        require(row[k+'_refit']==float(known[c,b][k])-float(known[c,a][k]),'unmatched alarm')
                    row['iso_05']=float(known[c,b]['micro_tp_at_05'])-float(known[c,a]['micro_tp_at_05'])
                    records.append(dict(dataset=d,category=c,signal=signal,variant=prefix or 'raw',
                                        threshold=t,arm=b,**row))
                require(len(series)==15,'levels')
                drop=np.mean(series,axis=0)
                for r in records[start:]:
                    r.update(central_drop_min=drop.min(),central_drop_max=drop.max())
    return records


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--verify',action='store_true')
    args=ap.parse_args()
    install()
    stamp=check()
    result=[]
    for d in DS:
        x=rows(d,stamp)
        result.extend(x)
        print(d,len(x))
    require(len(result)==2520,'incomplete audit')
    print(checked_csv(s.OUT/'product_recheck.csv',result,args.verify))
