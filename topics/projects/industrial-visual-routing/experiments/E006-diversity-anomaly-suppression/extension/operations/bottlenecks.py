"""Classify the original paired draws for the report. Do not refit or resample."""
from argparse import ArgumentParser
import numpy as np
from choice import ix,rr,st,CONTROL,PICK,read_peaks,STAGE
from common6 import R,load,hashfile
from compare_results import rows,table,X,OV


def counts(stage,arm,group,d,values,base,known):
    facts=dict(stage=stage,arm=arm,group=group,dataset=d,draws=2000)
    mask=ix.draw.compare(values,base)
    assert mask.shape==(2001,)and mask[0] and mask[1:].sum()==int(known)
    facts['passes']=int(known)
    if d=='KSDD2':
        facts['AP_fails']=int((~mask[1:]).sum())
    else:
        bits=(values[0]<=base[0],values[1]>base[1],values[2]-base[2]<-1e-14)
        assert np.array_equal(mask,~np.logical_or.reduce(bits))
        code=sum(x.astype('i2')*(1<<i)for i,x in enumerate(bits))
        labels=('pass','micro','FP','micro_FP','AUROC','micro_AUROC','FP_AUROC','all')
        for name,b in zip(('micro','FP','AUROC'),bits,strict=True):facts[name+'_fails']=int(b[1:].sum())
        for i,name in enumerate(labels[1:],1):facts['only_'+name]=int((code[1:]==i).sum())
        assert sum(facts['only_'+k]for k in labels[1:])+facts['passes']==facts['draws']
    return facts


def p61():
    records=read_peaks()
    known={(r['position'],r['dataset'],r['baseline']):r['joint_success']for r in rows(OV/'choice/paired.csv')}
    for d in ix.DS:
        _,index=ix.read_index(d,('index','static'))
        arrays,den=rr.boot.read(d)
        view=[np.vstack(v)for v in arrays]
        refs=st.pool(view,np.column_stack([index['index'][:,:24],index['static']]),den)
        scores=st.pool(view,index['index'][:,24+np.array(PICK)],den)
        for group,sel in [('AP192',[CONTROL.index('AP192')]),('max24',np.arange(24)),('max30',np.arange(30))]:
            base=ix.draw.extrema(refs,sel)
            for j,r in enumerate(records):
                k=r['position']
                out=counts('P61',k,group,d,tuple(a[j] for a in scores),base,known[k,d,group])
                if d!='KSDD2'and group=='max24':
                    assert out['only_FP']==int(r[d+'_only_fp'])
                yield out


def p25():
    folder=R/'extension/residual_scale/switch-witness'
    light=X/'residual_scale/results/witness'
    receipt=load(folder/'accepted.json')
    known={(r['code'],r['dataset']):r['passing_draws']for r in rows(light/'group_passes.csv')if r['group']=='all24'}
    labels=[r['code']for r in rows(light/'representatives.csv')]
    for d in ix.DS[:2]:
        p=folder/d
        assert hashfile(p/'accepted.json')==receipt['datasets'][d]
        assert hashfile(p/'draws.npy')==load(p/'accepted.json')['files']['draws']
        read=np.load(p/'draws.npy',allow_pickle=False)
        assert read.shape==(6,2001,len(labels)+24)
        data=[read[j].T for j in (0,1,3)]
        base=ix.draw.extrema(data,np.arange(24))
        for j,k in enumerate(labels):
            yield counts('P25',k,'max24',d,tuple(v[24+j]for v in data),base,known[k,d])
    # KSDD2 AP near-ties were already resolved with integer counts in rs_witness.
    for k in labels:
        u=int(known[k,'KSDD2'])
        yield dict(stage='P25',arm=k,group='max24',dataset='KSDD2',draws=2000,passes=u,AP_fails=2000-u)


if __name__=='__main__':
    p=ArgumentParser()
    p.add_argument('--verify',action='store_true')
    args=p.parse_args()
    ix.install()
    report=list(p61())+list(p25())
    table(OV/'failures.csv',report,args.verify)
    for r in report:
        if r['arm']in ('160510','RSW09'):print(r)
