"""Only synthetic rasters. Replace both CUDA primitives with explicit CPU oracles."""
from hashlib import sha256
import json

import numpy as np
from PIL import Image
import pytest
import torch

from signalops.provenance import canonical, digest, read, sha, write
from transfer import pixels as px


def store(path, req, preds):
    write(path/'request.json',req)
    (path/'pred.jsonl').write_bytes(b''.join(canonical(p)+b'\n' for p in preds))
    write(path/'seal.json',dict(request=digest(req),methods=req['methods'],support=len(req['support']),
        queries=len(req['queries']),files={'pred.jsonl':sha(path/'pred.jsonl')}))


def fake_restore(image,h,w,out):
    assert image.dtype==torch.float32 and image.device.type=='cpu' and out.shape==(h,w)
    a,b = image.shape
    assert h%a==w%b==0
    return out.copy_(image.repeat_interleave(h//a,0).repeat_interleave(w//b,1))


def ap_oracle(packed,n):
    # Global ranks at each distinct score. No ordering of positives inside a tie.
    assert packed.ndim==1 and packed.dtype==torch.int32 and packed.device.type=='cpu'
    items = packed.numpy().view(np.uint32)
    positive = items & 1
    levels = (items>>1).view(np.float32)
    assert int(positive.sum())==n
    return sum(int(positive[levels>=v].sum())/int((levels>=v).sum())
               for v in levels[positive.astype(bool)])/n


@pytest.fixture
def packet(tmp_path,monkeypatch):
    monkeypatch.setattr(px,'ROOT',tmp_path)
    monkeypatch.setattr(px,'DB',tmp_path)
    monkeypatch.setattr(px,'to_native',fake_restore)
    monkeypatch.setattr(px,'gpu_ap',ap_oracle)
    path,scratch = tmp_path/'sealed',tmp_path/'scratch'
    path.mkdir()
    scratch.mkdir()
    roster,frames,preds = {},{},[]
    req = dict(arm='M',round='C',methods=['example','flat'],size=[21,22],support=[],queries=[])
    # Each frame has its own native and effective shape. The first frame is calibration.
    for i,(w,h,factor,positives) in enumerate([(7,9,1,[]),(17,19,1,[]),(40,32,2,[0,1279]),(5,7,1,[5])]):
        uid = '%064x'%i
        mask = np.zeros((h,w),np.uint8)
        mask.flat[positives] = 1
        file = tmp_path/(uid+'.png')
        if i==2:
            indexed = Image.fromarray(mask,mode='P')
            indexed.putpalette([0]*768)
            indexed.save(file)
        else:
            Image.fromarray(mask).save(file)
        base = dict(uid=uid,width=w,height=h,sha256=digest(uid))
        row = dict(**base,db='ksdd2',category='KSDD2',fold='C',group='group'+uid,
                   role='query' if i else 'cal',split='test' if i else 'train',
                   mask=file.name,mask_sha=sha(file),pixels=len(positives),positive=bool(positives),tiny=i==2)
        roster[uid] = row
        ew,eh = w//factor,h//factor
        tag = dict(size=[ew,eh],effective=digest([uid,'M']))
        frames[uid] = dict(**base,rgb=digest([uid,'rgb']),arms={'M':tag})
        req['queries' if i else 'support'].append(dict(**base,rgb=frames[uid]['rgb'],**tag))
        pred = dict(uid=uid,effective=tag['effective'],failed=False)
        if i:
            pred['methods'] = {}
            for method in req['methods']:
                data = np.zeros((eh,ew),dtype=np.float32)
                if method=='example':
                    data.fill(.25 if i==1 else 0)
                    if i==2:
                        data.flat[0] = data.flat[-1] = .75
                    if i==3:
                        data.flat[5] = 1.
                else:
                    data.flat[::2] = -0.
                buf = data.tobytes()
                with (scratch/(method+'.f32')).open('ab') as stream:
                    stream.write(buf)
                pred['methods'][method] = dict(map_sha256=sha256(buf).hexdigest())
        else:
            pred['scores'] = dict(example=1.,flat=0.)
        preds.append(pred)
    write(tmp_path/'private/roster.json',roster)
    write(tmp_path/'blind/frames.json',frames)
    write(tmp_path/'meta/cohort.json',dict(roster=sha(tmp_path/'private/roster.json'),
                                           frames=sha(tmp_path/'blind/frames.json')))
    store(path,req,preds)
    return path,scratch,req,preds


def test_whole_class_and_exact_ties(packet):
    path,scratch,req,_ = packet
    result = px._evaluate(path,scratch,'cpu')
    assert read(path/'pixel.json')==result
    assert result['seal']==sha(path/'seal.json') and result['ranking']==sha(path/'ranking.jsonl')
    assert result['n']==3 and result['positive']==3 and result['pixels']==1638
    assert result['ap']['flat']==pytest.approx(3/1638,abs=1.e-15,rel=0)
    assert result['ap']['example']==pytest.approx((1+2*3/9)/3,abs=1.e-15,rel=0)
    records = [json.loads(line) for line in (path/'ranking.jsonl').read_text().splitlines()]
    assert [p['method'] for p in records]==req['methods']
    assert result['tiny']==1 and result['regions']==2
    for p in records:
        assert p['uid']==req['queries'][1]['uid'] and len(p['regions'])==2
        for v in p['regions']:
            assert v['pixels']==1 and v['background']==1278
            if p['method']=='flat':
                assert v['auc']==.5 and v['top01']==.01
            else:
                assert v['ties']==6 and v['top01']==1
    with pytest.raises(ValueError,match='already'):
        px._evaluate(path,scratch,'cpu')


@pytest.mark.parametrize('problem',['class','round','role','repeat','frame','size','rgb','effective','raw','roster','labels'])
def test_invalid_cohort(packet,problem):
    path,scratch,req,preds = packet
    if problem=='class':
        req['queries'].pop()
        preds.pop()
    elif problem=='round':
        req['round']='A1'
    elif problem=='role':
        req['support'].append(req['queries'].pop(0))
    elif problem=='repeat':
        req['queries'][-1] = req['queries'][0]
        preds[-1] = preds[1]
    elif problem in ('frame','roster'):
        f = px.ROOT/('blind/frames.json' if problem=='frame' else 'private/roster.json')
        f.write_bytes(f.read_bytes()+b' ')
    elif problem=='labels':
        f = px.ROOT/'private/roster.json'
        metadata = read(f)
        metadata[preds[1]['uid']]['category'] = 'wrong subject'
        write(f,metadata)
        manifest = read(px.ROOT/'meta/cohort.json')
        write(px.ROOT/'meta/cohort.json',dict(manifest,roster=sha(f)))
    else:
        key = 'sha256' if problem=='raw' else problem
        req['queries'][0][key] = [1,1] if key=='size' else 'tampered'
        if key=='effective':
            preds[1]['effective']='tampered'
    store(path,req,preds)
    with pytest.raises((ValueError,AssertionError)):
        px._evaluate(path,scratch,'cpu')
    assert not (path/'pixel.json').exists() and not (path/'ranking.jsonl').exists()


@pytest.mark.parametrize('problem',['mask','scratch','length','pred','negative','nan'])
def test_hashes_and_bounds(packet,problem):
    path,scratch,req,preds = packet
    heatmap = scratch/'flat.f32'
    if problem=='mask':
        (px.ROOT/(preds[1]['uid']+'.png')).write_bytes(b'changed')
    elif problem=='pred':
        (path/'pred.jsonl').write_bytes(b'')
    elif problem=='length':
        with heatmap.open('ab') as stream:
            stream.write(b'calibration')
    else:
        x = np.fromfile(heatmap,dtype=np.float32)
        x[-1] = {'scratch':.5,'negative':-1.,'nan':np.nan}[problem]
        x.tofile(heatmap)
        if problem!='scratch':
            preds[-1]['methods']['flat']['map_sha256']=sha256(x[-35:].tobytes()).hexdigest()
            store(path,req,preds)
    with pytest.raises(ValueError):
        px._evaluate(path,scratch,'cpu')
    assert not (path/'pixel.json').exists() and not (path/'ranking.jsonl').exists()


def test_class_without_tiny_components(packet):
    path,scratch,req,preds = packet
    # Retain all query images but make the tiny anomaly larger than the tiny threshold.
    manifest = read(px.ROOT/'meta/cohort.json')
    roster_path = px.ROOT/'private/roster.json'
    roster = read(roster_path)
    row = roster[preds[2]['uid']]
    mask = np.zeros((row['height'],row['width']),np.uint8)
    mask.flat[:4] = 255
    file = px.ROOT/row['mask']
    Image.fromarray(mask).save(file)
    row.update(tiny=False,pixels=4,mask_sha=sha(file))
    write(roster_path,roster)
    write(px.ROOT/'meta/cohort.json',dict(manifest,roster=sha(roster_path)))
    result = px._evaluate(path,scratch,'cpu')
    assert result['positive']==5 and result['tiny']==result['regions']==0
    assert result['ap']['flat']==pytest.approx(5/1638,abs=1.e-15,rel=0)
    assert (path/'ranking.jsonl').read_bytes()==b''
    assert result['ranking']==sha256(b'').hexdigest()
