"""NO00. Recover original pixel codes before any union. Retain all test queries."""
from collections import Counter,defaultdict
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile
from zlib import crc32
import json,re
import numpy as np
from PIL import Image
from common import expired,OUT,read_jsonl,save,sha
from identical.freeze import restore
from multitask.panel import panel,key
from multitask.release import D,BOX,MMAD_SHA,AUDIT,load,unique
from locofields.data import SOURCE,VERSION,index,SAFE,ticket
from scorecard import parents,read,table

ZIP_SHA='e2bbcb234fcb7478199dde32a861642eadade7c10ea762958bc7d762f3cd82e9'
CATS=('breakfast_box','juice_bottle','screw_bag','splicing_connectors','pushpins')
SPLITS=('good','logical_anomalies','structural_anomalies')
def archive(p):
    from hashlib import sha256
    h=sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(2**22),b''):
            expired()
            h.update(b)
    return h.hexdigest()

def attributes(name):
    if not name:return {}
    m=re.fullmatch(r'(\d+)_nectarines?_(\d+)_tangerines?',name)
    if m:
        a,b=map(int,m.groups())
        return dict(nectarines=a,tangerines=b,total=a+b)
    if name in ('empty_bottle','wrong_fill_level_too_much','wrong_fill_level_not_enough'):
        return dict(fill={'empty_bottle':'empty','wrong_fill_level_too_much':'high','wrong_fill_level_not_enough':'low'}[name])
    m=re.fullmatch(r'(\d+)_(additional|missing)_(nut|washer|short_screw|long_screw|pushpin)s?',name)
    if m:
        n,sign,part=m.groups()
        return dict(part=part,delta=int(n)*(1 if sign=='additional' else -1))
    if name=='missing_pushpin':return dict(part='pushpin',direction='missing')
    if name in ('missing_top_label','missing_bottom_label'):return dict(missing=name.split('_')[1]+'_label')
    if name in ('missing_cable','extra_cable','missing_connector'):return dict(missing=name[8:]) if name.startswith('missing_') else dict(extra='cable')
    return {}

def raw_file(z,name):
    p=(D/'images'/name).resolve()
    assert p.is_relative_to((D/'images'/SOURCE).resolve())
    b=z.read(name)
    assert p.read_bytes()==b
    return b

def mask(z,name,shape,config):
    b=raw_file(z,name)
    with Image.open(BytesIO(b)) as im:
        assert im.format=='PNG' and im.size==shape
        mode=im.mode
        a=np.asarray(im)
        if a.ndim==3:
            assert a.shape[2]==3 and (a==a[:,:,:1]).all()
            a=a[:,:,0]
        assert a.ndim==2 and a.dtype==np.uint8 and mode in ('L','RGB')
        counts=np.bincount(a.reshape(-1),minlength=256)
        present=np.flatnonzero(counts[1:])+1
        labels=[]
        for j in present.tolist():
            assert j in config,(name,j)
            y,x=np.nonzero(a==j)
            labels.append(dict(value=j,name=config[j],pixels=int(counts[j]),
                box=[int(x.min()),int(y.min()),int(x.max())+1,int(y.max())+1]))
        return dict(id=name,sha256=sha(b),mode=mode,labels=labels),a>0

def overlap(g,r):
    return bool(r['id'] in g['id'] or key(r) in g['key'] or r['sha256'] in g['sha'])

def membership(rs):
    return dict(id={q['id'] for q in rs},key={key(q) for q in rs},sha={q['sha256'] for q in rs},
                ref={q['reference_sha256'] for q in rs})

def build(z,rows,boxes,configs,group):
    out=[]
    archive_masks=defaultdict(set)
    for name in z.namelist():
        if '/ground_truth/' in name and name.lower().endswith('.png'):
            archive_masks[name.rsplit('/',1)[0]].add(name)
    for i,ref in enumerate(sorted(rows)):
        expired()
        r=rows[ref]
        src,cat,split,kind,img=r['id'].split('/')
        assert src==SOURCE and cat in CATS and split=='test' and kind in SPLITS
        assert (kind=='good')==(r['status']=='normal')==(r['id'] not in boxes)
        p=D/'images'/r['id']
        assert str(p)==r['image']
        blob=p.read_bytes()
        ji=z.getinfo(r['id'])
        assert ji.file_size==len(blob) and ji.CRC==crc32(blob) and sha(blob)==r['sha256']
        with Image.open(BytesIO(blob)) as im:
            w,h=im.size
            im.verify()
        b=boxes.get(r['id'])
        files=[];names=[]
        directory=r['id'].replace('/test/','/ground_truth/').rsplit('.',1)[0]
        cover=0
        if b:
            assert (w,h)==(b['width'],b['height']) and b['mask_path']==directory and b['category']==cat
            assert sorted(archive_masks[directory])==sorted(b['mask_files']) and b['mask_files']
            u=np.zeros((h,w),bool)
            for name in b['mask_files']:
                info,m=mask(z,name,(w,h),configs[cat])
                files.append(info)
                u|=m
                names.extend(l['name'] for l in info['labels'])
            cover=int(u.sum())
            assert names and cover
        else:assert directory not in archive_masks
        names=sorted(set(names))
        label=names[0] if len(names)==1 else None
        flags={k:overlap(g,r) for k,g in group.items()}
        x=dict(ticket=ref,id=r['id'],sha256=r['sha256'],width=w,height=h,category=cat,status=r['status'],
            kind=kind,mf=flags['mf'],mu=flags['mu'],mf_pilot=flags['mfp'],mu_pilot=flags['mup'],
            mf_ref_shared=r['reference_sha256'] in group['mf']['ref'],mu_ref_shared=r['reference_sha256'] in group['mu']['ref'],
            names=names,name=label,attributes=attributes(label),masks=files,area=cover)
        out.append(x)
        if i%200==0:print(i,cat,flush=True)
    return out

def dump(name,rows):
    path=OUT/(name+'.jsonl')
    with path.open('x') as f:
        for r in rows:print(json.dumps(r,ensure_ascii=False,sort_keys=True,allow_nan=False),file=f)
    return sha(path.read_bytes())

def split_rows(rows):
    for c,k in sorted({(r['category'],r['kind']) for r in rows}):
        p=[r for r in rows if r['category']==c and r['kind']==k]
        yield dict(category=c,kind=k,n=len(p),masks=sum(len(x['masks']) for x in p),
            single=sum(len(x['names'])==1 for x in p),multi=sum(len(x['names'])>1 for x in p),
            mf=sum(x['mf'] for x in p),mu=sum(x['mu'] for x in p),
            outside=sum(not (x['mf'] or x['mu']) for x in p),
            ref_mf=sum(x['mf_ref_shared'] for x in p),ref_mu=sum(x['mu_ref_shared'] for x in p))

def main():
    ids=parents()
    rows=index()
    assert read(ids[2])['manifest']==MMAD_SHA and read(ids[1])['inputs'][0]==ids[0]
    mf=[r for r in panel(ids[0]) if r['source']==SOURCE]
    mfp=[r for r in panel(ids[0],'pilot') if r['source']==SOURCE]
    paired=restore(ids[1])
    mu=[r for pair,rs in paired for r in rs if r['source']==SOURCE]
    mup=[r for pair,rs in paired if pair['pilot'] for r in rs if r['source']==SOURCE]
    group={k:membership(v) for k,v in [('mf',mf),('mfp',mfp),('mu',mu),('mup',mup)]}
    assert not group['mf']['key']&group['mu']['key'] and not group['mf']['sha']&group['mu']['sha']
    boxes=load('mmad_bbox.json',BOX)
    assert load('.verification/asset_audit.json',AUDIT)['archives_sha256'][SOURCE+'.zip']==ZIP_SHA
    path=D/(SOURCE+'.zip')
    assert archive(path)==ZIP_SHA
    print('archive checked',flush=True)
    configs={}
    cfg_hash={}
    with ZipFile(path) as z:
        assert len(z.NameToInfo)==len(z.infolist())
        for c in CATS:
            b=raw_file(z,SOURCE+'/'+c+'/defects_config.json')
            cfg_hash[c]=sha(b)
            cfg=json.loads(b,object_pairs_hook=unique)
            d={v['pixel_value']:v['defect_name'] for v in cfg}
            assert len(d)==len(cfg)==len(set(d.values())) and all(0<i<256 for i in d)
            configs[c]=d
        records=build(z,rows,boxes,configs,group)
    assert len(records)==1566 and sum(r['name'] is not None or bool(r['names']) for r in records)==993
    assert sum(r['mf'] for r in records)==len(mf) and sum(r['mu'] for r in records)==len(mu)
    table('cohorts.csv',list(split_rows(records)))
    cats=[]
    for c in CATS:
        for code,n in configs[c].items():
            p=[r for r in records if r['category']==c and n in r['names']]
            one=[r for r in p if r['name']==n]
            cats.append(dict(category=c,value=code,name=n,n=len(p),single=len(one),
                logical=sum(r['kind']=='logical_anomalies' for r in p),structural=sum(r['kind']=='structural_anomalies' for r in p),
                single_mf=sum(r['mf'] for r in one),single_mu=sum(r['mu'] for r in one),
                single_outside=sum(not(r['mf'] or r['mu']) for r in one)))
    table('classes.csv',cats)
    for v in cats:
        if attributes(v['name']):print(v['category'],v['name'],v['single'],v['single_outside'],flush=True)
    fv=dump('fields',records)
    qv=dump('queries',[{k:r[k] for k in SAFE} for r in records])
    masks=[m for r in records for m in r['masks']]
    save('summary.json',dict(version=VERSION,inputs=ids,n=len(records),manifest=MMAD_SHA,archive=ZIP_SHA,configs=cfg_hash,
        fields=fv,queries=qv,classes=len(cats),counts=dict(Counter(len(r['names']) for r in records)),
        modes=dict(Counter(m['mode'] for m in masks)),per_file=dict(Counter(len(m['labels']) for m in masks)),
        exposures={k:len(g['id']) for k,g in group.items()}))
if __name__=='__main__':main()
