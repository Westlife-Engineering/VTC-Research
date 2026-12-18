"""P26b. Report curves, interval averages, directions and support intersections."""
from argparse import ArgumentParser
from collections import Counter
import numpy as np
import oc_compute as oc
from oc_compute import (DATASETS,OUT,TAG,install,load,hashfile,require,run_dir,csv_rows,
                        om,hd,checked_csv,REF)
SPLIT=('forward','reverse')
MODE=('raw','rounded')
FOCUS=('HP00467','HP00474','HP00629','HP01271','HP01365')
KEYS=('case','signal','t','arm','low','high','rules','spare','held','KSDD2_ap','KSDD2_micro')


def receive():
    stamp=oc.check()
    folder=run_dir(TAG)
    rec=load(folder/'accepted.json')
    require(rec['stamp']==stamp and rec['config']==hashfile(folder/'config.json')
           and rec['run']==folder.name and tuple(rec['controls'])==REF,'P26b receipt')
    for j,h in enumerate(rec['pieces']):
        require(hashfile(folder/'products'/f'{j:02d}.npz')==h,'product curves')
    data=[]
    for k in DATASETS:
        path=folder/(k+'.npz')
        require(hashfile(path)==rec['outputs'][k],'pooled curves')
        with np.load(path,allow_pickle=False)as f:
            data.append({c:f[c]for c in f.files})
    for key in ('eligible','qualify','ks_stage'):
        require(np.array_equal(data[0][key],data[1][key]),'dataset alignment '+key)
    rows=csv_rows(hd.OUT/'cases.csv')
    require(len(rows)==1506,'cases')
    return rows,rec,data


def export(k,rows,verify):
    record=checked_csv(OUT/(k+'.csv'),rows,verify)
    require(record['bytes']<5_000_000,'split table '+k)
    print(k,len(rows),flush=True)


def make(data,dir_index):
    def by(key,paired=False):
        return np.stack([f[key][:,dir_index]if paired else f[key][idx,dir_index]for f in data])
    idx=data[0]['eligible']
    score=by('w_read')
    ref=np.stack([f['ref_read']for f in data])
    ap=ref[:,:,REF.index('AP192')]
    w=by('ref_win')
    gaps=dict(AP192=score-ap[:,None],best24=score-ref.max(2)[:,None],Bm=score-by('bm_read',True),
              drop1=by('drop1',True),drop2=by('drop2',True))
    require(np.array_equal(gaps['best24']>om.EPS,w==24) or
            np.max(np.abs(gaps['best24'][(gaps['best24']>om.EPS)!=(w==24)]))<1.001e-12,'best controls')
    floors=dict(AP192=by('ap_min'),best24=by('ref_min'),Bm=by('bm_min',True))
    bands=dict(AP192=by('ap_width'),Bm=by('bm_width',True))
    checks={}
    for k,x in gaps.items():
        checks[k]=x>om.EPS
    return gaps,floors,bands,checks


def masks(f):
    idx=f['eligible']
    return dict(paired=np.ones(len(idx),bool),stable=f['qualify'][idx,0].all(1),
                stable_delete=f['qualify'][idx,0].all(1)&f['ks_stage'][:,0,-1].astype(bool))


def aggregate(data):
    panels=[]
    count=[]
    for di,dr in enumerate(SPLIT):
        gains,floors,bands,checks=make(data,di)
        for family,mask in masks(data[0]).items():
            for mode,keep in (('raw',[0]),('rounded',[1]),('both',[0,1])):
                for j,m in enumerate(om.NAMES):
                    gap={k:v[:,mask][:,:,keep,j].min(2)for k,v in gains.items()}
                    floor={k:v[:,mask][:,:,keep,j-6].min(2) for k,v in floors.items()}if j>=6 else {}
                    for key,val in gap.items():
                        row=dict(group=family,direction=dr,precision=mode,measure=m,comparator=key,
                                 n=int(mask.sum()),VisA=int((val[0]>om.EPS).sum()),
                                 MVTec=int((val[1]>om.EPS).sum()),both=int((val>om.EPS).all(0).sum()),
                                 median_VisA=np.median(val[0]),median_MVTec=np.median(val[1]))
                        if key in floor:
                            strict=floor[key]>om.EPS
                            row.update(through_VisA=int(strict[0].sum()),through_MVTec=int(strict[1].sum()),
                                  through_both=int(strict.all(0).sum()))
                        if j>=6 and key in bands:
                            cover=bands[key][:,mask][:,:,keep,j-6].min(2)
                            row.update(width_VisA=np.median(cover[0]),width_MVTec=np.median(cover[1]))
                        panels.append(row)
                    joint=np.ones(mask.sum(),bool)
                    levels={}
                    for key in ('best24','Bm','drop1','drop2'):
                        joint&=(gap[key]>om.EPS).all(0)
                        levels[key]=int(joint.sum())
                    if j>=6:
                        joint&=(floor['Bm']>om.EPS).all(0)
                        levels['whole_Bm']=int(joint.sum())
                    count.append(dict(group=family,direction=dr,precision=mode,measure=m,
                                      n=int(mask.sum()),**levels))
    return panels,count


def individual(rows,data):
    idx=data[0]['eligible']
    bm=masks(data[0])
    summary=[]
    sources=[]
    for di,dr in enumerate(SPLIT):
        gaps,floors,bands,checks=make(data,di)
        selected=bm['stable_delete'].copy()
        for k in ('best24','Bm','drop1','drop2'):
            selected&=checks[k][:,:,:,6].all((0,2))
        selected&=(floors['Bm'][...,0]>om.EPS).all((0,2))
        narrow=bm['stable']&(floors['best24'][...,1]>om.EPS).all((0,2))
        for j,i in enumerate(idx):
            row={k:rows[i][k]for k in KEYS}
            row.update(direction=dr,stable=int(bm['stable'][j]),ks_delete=int(data[0]['ks_stage'][j,0,-1]),
                       main_joint=int(selected[j]),narrow=int(narrow[j]))
            for dskey,d in enumerate(('V','M')):
                for m,name in enumerate(MODE):
                    base=d+'_'+name+'_'
                    for k,x in gaps.items():
                        row[base+k]=x[dskey,j,m,6]
                    row[base+'floor_Bm']=floors['Bm'][dskey,j,m,0]
                    row[base+'width_Bm']=bands['Bm'][dskey,j,m,0]
                    row[base+'floor_24']=floors['best24'][dskey,j,m,0]
                    row[base+'floor_24_narrow']=floors['best24'][dskey,j,m,1]
            summary.append(row)
            if selected[j]or narrow[j]:
                sources.append(row)
    return summary,sources


def export_dataset(d,f,rec,rows,watch,verify):
    refs=[]
    pts=[]
    focus=[]
    narrow=[]
    for j,mode in enumerate(MODE):
        for a,k in enumerate(REF):
            for b,name in enumerate(om.NAMES):
                best=f['ref_read'][j,:,b].max()
                value=f['ref_read'][j,a,b]
                refs.append(dict(precision=mode,method=k,measure=name,recall=value,
                              maximum=best,at_maximum=int(abs(best-value)<=om.EPS)))
    ids={i:j for j,i in enumerate(f['eligible'])}
    labels=[rec['inputs'][i]['product']for i in f['products']]
    for di,dr in enumerate(SPLIT):
        for j,mode in enumerate(MODE):
            lines=[]
            for i,r in enumerate(rows):
                c=r['case']
                z=ids.get(i)
                score=f['w_read'][i,di,j]
                best=f['ref_read'][j].max(0)
                ap=f['ref_read'][j,REF.index('AP192')]
                x=dict(case=c,eligible=int(i in ids),direction=dr,precision=mode)
                x.update({name:v for name,v in zip(om.NAMES,score,strict=True)})
                x.update({'wins_'+k:v for k,v in zip(om.NAMES,f['ref_win'][i,di,j],strict=True)})
                x.update({'min24_'+k:v for k,v in zip(om.AREAS,f['ref_min'][i,di,j],strict=True)})
                if z is not None:
                    gap=score-f['bm_read'][z,di,j]
                    x.update({'gap_'+k:v for k,v in zip(om.NAMES,gap,strict=True)})
                    for key in ('drop1','drop2','bm_width','bm_min'):
                        x.update({key+'_'+k:v for k,v in zip(om.NAMES if key.startswith('drop')
                                  else om.AREAS,f[key][z,di,j],strict=True)})
                lines.append(x)
                if c not in watch:
                    continue
                for b,name in enumerate(om.NAMES):
                    q=dict(case=c,direction=dr,precision=mode,measure=name,recall=score[b],
                         vs_AP192=score[b]-ap[b],best=REF[f['ref_index'][j,b]],vs_best=score[b]-best[b],
                         wins=int(f['ref_win'][i,di,j,b]),vs_Bm=gap[b])
                    for k in (1,2):
                        q['drop'+str(k)]=f['drop'+str(k)][z,di,j,b]
                        q['absent'+str(k)]='/'.join(labels[t]for t in f['arg'+str(k)][z,di,j,b])
                    if b>=6:
                        q.update(min_Bm=f['bm_min'][z,di,j,b-6],width_Bm=f['bm_width'][z,di,j,b-6],
                             min_24=f['ref_min'][i,di,j,b-6],min_AP192=f['ap_min'][i,di,j,b-6])
                    focus.append(q)
                if di or j:
                    continue
                for b,v in enumerate(labels):
                    part=f['product_gap'][b,z,di,j]
                    pts.append(dict(case=c,product=v,micro=int(f['micro'][b]),
                                    **dict(zip(om.NAMES,part,strict=True))))
                for b,(n,t) in enumerate(zip(f['num'],f['den'],strict=True)):
                    for si,side in enumerate(('left','right')):
                        y=f['ref'][0,:,b,si]
                        narrow.append(dict(case=c,num=n,den=t,x=n/t,limit=side,
                                  W=f['w'][i,0,0,b,si],Bm=f['bm'][z,0,0,b,si],
                                  AP192=y[REF.index('AP192')],best24=y.max(),method=REF[y.argmax()]))
            export(f'{d}/{dr}_{mode}',lines,verify)
    for tag,x in [('controls',refs),('focus',focus),('contributions',pts),('curves',narrow)]:
        export(d+'/'+tag,x,verify)


def run(verify):
    install()
    rows,rec,data=receive()
    panels,counts=aggregate(data)
    summary,sources=individual(rows,data)
    focus=tuple(dict.fromkeys((*FOCUS,*(r['case']for r in sources))))
    export('cases',[{k:r[k]for k in KEYS}for r in rows],verify)
    export('products',rec['inputs'],verify)
    export('summary',panels,verify)
    export('joint',counts,verify)
    export('diagnosis',summary,verify)
    export('intersections',sources,verify)
    for d,f in zip(DATASETS,data,strict=True):
        export_dataset(d,f,rec,rows,focus,verify)
    for r in sources:
        print(r['case'],r['direction'],r['main_joint'],r['narrow'],flush=True)


if __name__=='__main__':
    ap=ArgumentParser()
    ap.add_argument('--verify',action='store_true')
    run(ap.parse_args().verify)
