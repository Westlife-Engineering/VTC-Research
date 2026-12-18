"""P20e. Matched differences between disjoint lower-level changes."""
import itertools
import numpy as np
import level_ops as p
from common6 import DS,ALL,R,require
from authority import AUTH,install as authorize
authorize()
import tier_replay as old
from control_bands import radii,screen
import route_statistics as rs

RUN=R/'extension/level_steps'
OUT=p.HERE/'results'
LOCK=RUN/'protocol.json'
PIS=(.001,.005,.01,.02,.05,.10,.11,.20,.25,.50,.75,.90)
PRE=('', 'ONLY_', 'REM_')


def pairs():
    out={'base':[],'lower':[],'offset':[],'only_10':[],'only_20':[],'only_21':[]}
    for g in p.GROUPS:
        a=[p.SEEN[(*g,m)] for m in p.MASKS]
        out['base'].extend((k,a[0]) for k in a[1:])
        out['lower'].extend((k,a[7]) for k in a[:-1])
        out['offset'].extend((k,'ONLY_'+k) for k in a)
        for mask,name in zip((1,2,4),('only_10','only_20','only_21'),strict=True):
            out[name].extend((a[m],a[m^mask]) for m in p.MASKS if m&mask)
    return out


def interactions():
    out={'pairs':[],'triple':[]}
    for g in p.GROUPS:
        a=[p.SEEN[(*g,m)] for m in p.MASKS]
        out['triple'].append((a[7],[(a[m],1. if m.bit_count()%2 else -1.) for m in p.MASKS]))
        for i,j in itertools.combinations((1,2,4),2):
            for off in (0,7^i^j):
                v=[(a[i^j^off],1.),(a[off],1.),(a[i^off],-1.),(a[j^off],-1.)]
                out['pairs'].append((a[0]+f'_{i}_{j}_{off}',v))
    return out


def data(phase,ds,prev):
    q,x,m=p.data(phase,ds,prev)
    for offset in range(len(ALL),len(p.ARMS),len(p.PATHS)):
        block=x[:,offset:offset+len(p.PATHS)].reshape(len(q),-1,8)
        for k in p.MASKS:
            if k.bit_count()>1:
                expected=block[:,:,0].copy()
                for atom in (1,2,4):
                    if k&atom:
                        expected+=block[:,:,atom]-block[:,:,0]
                require(np.max(abs(block[:,:,k]-expected))<1.e-12,'non-disjoint steps')
    return q,x,m


def credit(y,x,high):
    """Credit at the end of the entire tied block, per positive in original order."""
    idx=np.argsort(-x,axis=0,kind='stable')
    j=np.arange(x.shape[1])
    values=x[idx,j]
    yy=y[idx]
    boundary=np.vstack((values[:-1]!=values[1:],np.ones((1,len(j)),bool)))
    last=np.minimum.accumulate(np.where(boundary,np.arange(len(y))[:,None],len(y))[::-1],axis=0)[::-1]
    value=(yy.cumsum(0)[last,j]/(last+1))*yy/y.sum()
    h=np.take_along_axis(high,idx,axis=0)
    return (value*h).sum(0),(value*~h).sum(0)


def diagnose(ds,q,x,m,cuts,calfile,est,product,cats):
    y=np.array([bool(v['gold']) for v in q])
    cat=np.array([v['category'] for v in q])
    mi=np.array([bool(v.get('micro')) for v in q])
    prev=np.zeros((len(PIS),x.shape[1]))
    h=np.zeros(x.shape[1])
    l=h.copy()
    high=np.repeat(m['base_level']==3,8,axis=1)
    profile=[]
    for j,c in enumerate(cats):
        ix=cat==c
        sub=x[ix]
        weights=p.prior_ap(y[ix],sub,(*PIS,y[ix].mean()))
        np.testing.assert_allclose(weights[-1],product['ap'][j],rtol=0,atol=1.e-12)
        prev+=weights[:-1]/len(cats)
        for prefix in PRE:
            start=p.ARM_INDEX[prefix+p.PATHS[0]]
            sl=slice(start,start+len(p.PATHS))
            u,v=credit(y[ix],sub[:,sl],high[ix])
            np.testing.assert_allclose(u+v,weights[-1,sl],rtol=0,atol=1.e-12)
            h[sl]+=u/len(cats)
            l[sl]+=v/len(cats)
        profile.extend(dict(dataset=ds,category=c,arm=a,**{f'pi_{int(v*1000)}':weights[k,z]
                             for k,v in enumerate(PIS)}) for z,a in enumerate(p.ARMS))
    start=len(ALL)
    np.testing.assert_allclose((h+l)[start:],est['ap'][0,start:],rtol=0,atol=1.e-12)
    flags=rs.alarms(q,x,p.ARMS,cuts)
    changes={}
    for key,sub in (('micro',mi),('normal',~y),('positive',y)):
        sel=flags[sub,start:].reshape(sub.sum(),-1,8)
        changes[key+'_up']=(sel&~sel[:,:,:1]).sum(0).ravel()
        changes[key+'_down']=(~sel&sel[:,:,:1]).sum(0).ravel()
    rows=[]
    for j,a in enumerate(p.ARMS[start:]):
        k=j+start
        supp=p.PATHS[j%len(p.PATHS)]
        base=k-(j%8)
        info=dict(dataset=ds,arm=a,rule=supp,high=h[k],low=l[k],high_delta=h[k]-h[base],low_delta=l[k]-l[base])
        for item,arr in changes.items():
            info[item]=int(arr[j])
        for label,key in (('micro','micro_tp'),('normal','fp'),('positive','tp')):
            require(info[label+'_up']-info[label+'_down']==est[key][0,k]-est[key][0,base],'transfer')
        rows.append(info)
    priors=[dict(dataset=ds,arm=a,**{f'pi_{int(v*1000)}':prev[k,i] for k,v in enumerate(PIS)})
            for i,a in enumerate(p.ARMS)]
    return dict(credit=rows,priors=priors,by_product_priors=profile,
                screens=screen(ds,p.ARMS,p.PATHS,est,calfile,q,x),limits=list(radii(ds,p.ARMS,p.PATHS,est)))
