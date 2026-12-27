import numpy as np
from normaltray.calibrate import DEN,mix,references,evaluate,summarize

def test_direction_and_shift():
    fit=np.zeros((12,2,15,2),dtype='int64')
    fit[:,:,:,0]=np.arange(15)
    fit[:,1,:,0]+=20
    mask=np.arange(15)%2==0
    r={(k,i):v for k,i,v in references(fit,mask)}
    assert r['slot_mean',0][14,0]==34*DEN
    assert r['shift_mean',1][14,0]==20*DEN
    assert r['shift_max',1][13,0]==14*DEN
    assert r['width_mean',0][0,0]==27*DEN
    assert r['type_mean',0][0]==(105+8*20)*DEN//15
    assert np.array_equal(mix(fit,mask)[0]*DEN,r['slot_mean',0])

def test_threshold_and_tie():
    fit=np.zeros((12,2,15,2),dtype='int64')
    fit[:,:,4,1]=30
    query=fit[:3].copy()
    query[1,:,1,0]=5
    query[2,:,0,1]=10
    truth=np.array([[-1,-1],[1,0],[0,1]])
    res=evaluate(fit,query,truth,np.zeros(15,bool))
    raw=res[0]
    assert raw['fit_fp']==raw['fit_tp']==raw['joint']==0 and raw['auc']==.5
    assert raw['locate0']==1 and raw['locate2']==0
    s=next(t for t in res if t['mode']=='slot_mean')
    assert s['fit_fp']==0 and s['post_joint']==s['fit_joint']==2 and s['auc']==1
    query[1,:,2,0]=5
    tied=summarize(fit[:,0]*0,(query[:,0]-fit[0,0]),truth)
    assert tied['locate0']==0 and tied['joint']==1
