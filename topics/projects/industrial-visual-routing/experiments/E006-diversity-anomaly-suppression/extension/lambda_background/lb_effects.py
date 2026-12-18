"""P29d. Paired replacements of the concentrated action and fixed-threshold checks."""
from argparse import ArgumentParser
import numpy as np
from lb_run import (HERE,ROOT,OUT,cohort,p,s,check,run_dir,source,DS,V,M,K,require,csv_rows,load,
         hashfile,keyset,checked_csv,install,tri)
import ll_mechanism as lm

ALTS=('288','228','all_B')
SCENARIOS=lm.SCENARIOS
DEST=ROOT/'effects'
RULES=lm.RULES
TABLES=OUT/'effects'
FILES=('lb_effects.py','test_lb_effects.py','../lambda_levels/ll_mechanism.py',
       '../tail_reassignment/ta_interval.py','../gate_precision/precision.py')


def list_pairs(rows):
    indices={(r['cell'],r['pattern'],r['background']):i for i,r in enumerate(rows)}
    require(len(indices)==len(rows),'distinct grid positions')
    core=[i for i,r in enumerate(rows)if r['pattern']=='248']
    labels=[]
    for i in core:
        r=rows[i]
        positions=[indices[r['cell'],key,r['background']]for key in ALTS[:2]]+[int(r['all_B'])]
        for j in positions:
            b=rows[j]
            require((b['cell'],b['low'],b['other'])==(r['cell'],r['low'],r['other']),'held arms')
        require(rows[positions[-1]]['upper']==r['other'],'matching B')
        labels.append([i,*positions])
    return np.array(labels,np.int32)


def load_lib(d,stamp):
    base=run_dir(source(d))
    rec=load(base/'accepted.json')
    require(hashfile(base/'readout.npz')==rec['archive']and stamp==rec['stamp'] and
        hashfile(base/'config.json')==rec['config'] and rec['run']==base.name,'P29d scores')
    with np.load(base/'readout.npz',allow_pickle=False)as f:
        x={k:f[k]for k in f.files}
    return rec,x


def derive(rec,x,idx):
    d=rec['dataset']
    c,t=[cohort(d,phase)[1]for phase in ('cal','test')]
    products=rec['products']
    require(keyset(c)==rec['cal']and keyset(t)==rec['test'] and not any(r['gold']for r in c)
        and not {r['group_id']for r in c}&{r['group_id']for r in t},'provenance')
    ci,ti=lm.partition(c,products),lm.partition(t,products)
    category=np.array([products.index(r['category']) for r in t])
    labels=np.array([0 if not r['gold']else 1 if r['micro']else 2 for r in t])
    require(np.array_equal(labels,x['labels']),'labels')
    batch=x['slots'][idx]
    outputs=[]
    for j in range(0,len(batch),lm.BLOCK):
        slot=batch[j:j+lm.BLOCK]
        counts,packed,cuts=lm.score_exchanges(x['cal'].T[slot],x['test'].T[slot],ci,ti,category,labels,
                 x['cuts'].T[slot],x['products'][:,:3,slot].transpose(2,3,0,1),x['quality'][slot])
        outputs.append((counts,packed,cuts))
    total,mask,cuts=[np.concatenate(v)for v in zip(*outputs,strict=True)]
    return dict(counts=total,alarms=mask,cuts=cuts,products=np.array(products),slots=batch,
         indices=idx,quality=x['quality'][batch],micro=labels==1,normal=labels==0,category=category)


def metrics(x,pos):
    b=x['counts'][pos]
    alarms=b[...,0]+b[...,2]
    # opponent / rule / scenario / product / label
    total=alarms.sum(3)
    delta=total-total[:,:,:1]
    keep=alarms[:,:,3,:,1]-alarms[:,:,0,:,1]
    return total,delta,keep


def build(d,rows,idx,x):
    items=[]
    for i,slots in enumerate(idx):
        r=rows[slots[0]]
        total,diff,per=metrics(x,i)
        q=x['quality'][i]
        for j,role in enumerate(ALTS):
            other=rows[slots[j+1]]
            record=dict(dataset=d,case=r['case'],cell=r['cell'],background=r['background'],
                common=r['common'],reference=role,alternative=other['case'],same_action=int(other['upper']==other['other']),
                auc_delta=q[0,7]-q[j+1,7],ap_delta=q[0,8]-q[j+1,8],
                rounded_auc_delta=q[0,10]-q[j+1,10],rounded_ap_delta=q[0,11]-q[j+1,11])
            for k,level in enumerate(('raw','rounded')):
                for col,name in enumerate(('fp','micro','other')):
                    v=diff[j,k,:,col]
                    prefix=level+'_'+name
                    record[prefix+'_control']=int(total[j,k,0,col])
                    for s0,label in enumerate(('cal','test','both'),1):
                        record[prefix+'_'+label]=int(v[s0])
                    record[prefix+'_interaction']=int(v[3]-v[1]-v[2])
                v=per[j,k]
                record[level+'_improve']=int(v.sum()>0 and diff[j,k,3,0]<=0)
                record[level+'_micro_drop_min']=int(v.sum()-v.max())
                record[level+'_contributing_products']=int((v>0).sum())
                record[level+'_regressing_products']=int((v<0).sum())
                if d==M:
                    record[level+'_no_screw']=int(v.sum()-v[list(x['products']).index('screw')])
            items.append(record)
    return items


def main(verify):
    stamp=check()
    rows=csv_rows(OUT/'cases.csv')
    idx=list_pairs(rows)
    require(idx.shape==(500,4)and sum(rows[j]['common']=='1'for j in idx[:,0])==20,'group size')
    proofs={}
    tables={}
    for d in DS:
        rec,x=load_lib(d,stamp)
        a=derive(rec,x,idx)
        proofs[d]=dict(source=hashfile(run_dir(source(d))/'accepted.json'),archive=p.compress(DEST/(d+'.npz'),a,verify))
        data=build(d,rows,idx,a)
        tables[d]=checked_csv(TABLES/(d+'.csv'),data,verify)
        print(d,len(data),'improve both',sum(r['raw_improve']*r['rounded_improve']for r in data if r['reference']=='288'),flush=True)
        del a,x
    doc=dict(stamp=stamp,files={k:hashfile(HERE/k)for k in FILES},tables=tables,proofs=proofs,
             order=['248',*ALTS],scenarios=list(SCENARIOS),rules=list(RULES),labels=list(lm.LABELS))
    s.rs.fixed(DEST/'accepted.json',doc,verify)
    print('accepted',verify,stamp,flush=True)


if __name__=='__main__':
    args=ArgumentParser()
    args.add_argument('--verify',action='store_true')
    install()
    main(args.parse_args().verify)
