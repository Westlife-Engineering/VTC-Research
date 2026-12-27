"""OL01. Separate actual greedy matching, order-invariant comparisons and OF field matching."""
import numpy as np

def letter(a,period=False):
    word=a['raw'].strip()
    if period and word in ('A.','B.'):word=word[0]
    if a['stop']=='eos' and word in ('A','B'):return int(word=='B')
    return -1

def match(readings):
    # Require an explicit, consistent binary decision from every image and a unique match.
    if any(len(set(x))!=1 or x[0] not in (0,1) for x in readings):return -1
    q,a,b=[x[0] for x in readings]
    if a==b:return -1
    return int(b==q)

def array(rows,k):
    return np.array([x[k] for x in rows])

def stats(p,gold):
    """Physical reference index. Shape item x order x task; -1 for format failures."""
    valid=p>=0
    h=p==gold[:,None,:]
    pair=h.all(2)
    switches=valid.all(2)&(p[:,:,0]!=p[:,:,1])
    wrong=valid.all(2)&(~h).all(2)
    stable=valid.all(1)&(p[:,0]==p[:,1])
    return dict(comparisons=len(p)*2,valid=int(valid.sum()),type_hit=int(h[:,:,0].sum()),
        place_hit=int(h[:,:,1].sum()),changed=int(switches.sum()),same=int((valid.all(2)&~switches).sum()),
        both=int(pair.sum()),neither=int(wrong.sum()),triples=len(p),stable_fields=int(stable.sum()),
        both_stable=int(pair.all(1).sum()),changed_stable=int(switches.all(1).sum()),
        type_stable=int(h[:,:,0].all(1).sum()),place_stable=int(h[:,:,1].all(1).sum()))

def raw_stats(rows,period):
    p=array(rows,'dot' if period else 'raw')
    gold=array(rows,'gold')
    letters=np.where(p<0,-1,p^np.arange(2)[None,:,None])
    return dict(**stats(p,gold),A_type=int((letters[:,:,0]==0).sum()),A_place=int((letters[:,:,1]==0).sum()),
                B_type=int((letters[:,:,0]==1).sum()),B_place=int((letters[:,:,1]==1).sum()))

def signs(x,k):
    return {k+'_win':int((x>0).sum()),k+'_tie':int((x==0).sum()),k+'_mean':round(float(x.mean()),6)}

def margins(rows):
    # Positive iff the first physical reference is favored, in either order.
    s=array(rows,'margin')
    gold=array(rows,'gold')
    x=s*(1-2*gold[:,None,:])
    m=x.mean(1)
    return dict(orders=len(s)*2,triples=len(s),**signs(x[:,:,0],'type'),**signs(x[:,:,1],'place'),
                correct_both=int((x>0).all(2).sum()),**signs(m[:,0],'type2'),**signs(m[:,1],'place2'),
                both2=int((m>0).all(1).sum()))

def exchange(rows):
    # For each fixed physical reference pair, compare two complementary target photographs.
    pairs=[]
    for g in sorted(set(r['group'] for r in rows)):
        a,b=sorted([r for r in rows if r['group']==g],key=lambda r:r['gold'][0])
        assert a['gold'][0]==0 and b['gold'][0]==1 and a['gold'][1]!=b['gold'][1]
        assert a['kind']==b['kind'] and a['code']^b['code']==3
        pairs.append((a,b))
    a,b=zip(*pairs)
    ma,mb=array(a,'margin'),array(b,'margin')
    sign=1-2*array(a,'gold')
    centered=(ma-mb)*sign[:,None,:]
    delta=centered.sum(2) # split: type minus location; agree: type plus location
    raw=[array(r,'raw') for r in (a,b)]
    moved=(raw[0]!=raw[1])&(raw[0]>=0)&(raw[1]>=0)
    hits=[p==array(r,'gold')[:,None,:] for p,r in zip(raw,(a,b))]
    entire=(hits[0]&hits[1]).all(2)
    return dict(pairs=len(a),orders=2*len(a),type_changed=int(moved[:,:,0].sum()),
        place_changed=int(moved[:,:,1].sum()),all_four=int(entire.sum()),all_eight=int(entire.all(1).sum()),
        **signs(centered[:,:,0],'type'),**signs(centered[:,:,1],'place'),
        **signs(delta,'joint'),**signs(delta.mean(1),'joint2'),
        robust=int((delta>0).all(1).sum()))

def skew(rows):
    arm,={r['arm'] for r in rows}
    h=int(arm[-1])
    p=array(rows,'raw')
    gold=array(rows,'gold')[:,None,:]
    y=np.where(p<0,-1,p==h)
    high=np.broadcast_to(gold==h,p.shape)
    s=array(rows,'margin')*(1-2*h)
    return dict(questions=p.size,valid=int((p>=0).sum()),choose_wide=int((y==1).sum()),
        gold_wide=int(high.sum()),hit_wide=int(((p==gold)&high).sum()),hit_thin=int(((p==gold)&~high).sum()),
        **signs(s,'wide'),first_wide=int((y[:,h,:]==1).sum()),second_wide=int((y[:,1-h,:]==1).sum()))

def decompose(rows):
    """Post-pilot orthogonal contrasts, four queries against a fixed ordered pair."""
    values=[]
    for group in sorted(set(r['group'] for r in rows)):
        g=[r for r in rows if r['group']==group]
        assert len(g)==4
        for j in (0,1):
            # Return from physical-index margins to displayed A versus B.
            scores=array(g,'margin')[:,j,:]*(1-2*j)
            x,y=(1-2*(array(g,'gold')^j)).T
            frame=np.stack([np.ones(4),x,y,x*y],axis=0)
            assert np.array_equal(frame@frame.T,4*np.eye(4))
            coeff=frame@scores/4
            assert np.allclose(frame.T@coeff,scores)
            values.append(coeff)
    v=np.asarray(values)
    out=[]
    for f,task in enumerate(('type','place')):
        for i,term in enumerate(('common','type','place','interaction')):
            z=v[:,i,f]
            out.append(dict(task=task,term=term,pair_orders=len(z),positive=int((z>0).sum()),
                zero=int((z==0).sum()),mean=round(float(z.mean()),7),
                magnitude=round(float(np.abs(z).mean()),7)))
    return out
