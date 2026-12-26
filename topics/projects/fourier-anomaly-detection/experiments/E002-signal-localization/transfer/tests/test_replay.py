"""Native AP cases with hand-counted foreground and cross-image tie groups."""
from hashlib import sha256
import json

import numpy as np
from PIL import Image
import pytest

from signalops.provenance import canonical, digest, read, sha, write
from transfer import replay


def seal(folder, req, preds, pixel):
    write(folder/'request.json',req)
    (folder/'pred.jsonl').write_bytes(b''.join(canonical(row)+b'\n' for row in preds))
    write(folder/'seal.json',dict(request=digest(req),files={'pred.jsonl':sha(folder/'pred.jsonl')}))
    write(folder/'pixel.json',dict(pixel,seal=sha(folder/'seal.json')))


@pytest.fixture
def packet(tmp_path,monkeypatch):
    monkeypatch.setattr(replay,'DB',tmp_path)
    monkeypatch.setattr(replay,'ROOT',tmp_path)
    folder,scratch = tmp_path/'job',tmp_path/'scratch'
    folder.mkdir()
    scratch.mkdir()
    req = dict(arm='N',round='C',methods=['Q01','Q11'],support=[],queries=[],size=[30,30])
    gt = sha256()
    preds,roster,frames = [],{},{}
    # One calibration entry, three mixed native shapes. The last image is normal.
    for i,(w,h,score,fg) in enumerate([(4,4,[],[]),(3,2,[.5,-0.,1.,.5,0,0],[0,1]),
                                       (2,2,[-0.,.5,0,0],[1]),(3,1,[.5,.5,.25],[])]):
        uid = '%064x'%i
        base = dict(uid=uid,width=w,height=h,sha256=digest(i))
        size = [w,h]
        rgb = digest([uid,w,h])
        key = dict(base,size=size,rgb=rgb,effective=rgb)
        req['queries' if i else 'support'].append(key)
        frames[uid] = dict(base,rgb=rgb,arms={'N':dict(size=size,effective=rgb)})
        pred = dict(uid=uid,effective=rgb,failed=False)
        mask = mask_sha = None
        if fg:
            mask = uid+'.png'
            y = np.zeros((h,w),dtype=np.uint8)
            y.flat[fg] = 1
            Image.fromarray(y).save(tmp_path/mask)
            mask_sha = sha(tmp_path/mask)
        if i:
            gt.update(f'{uid}/{mask_sha}/{len(fg)}\n'.encode())
            pred['methods'] = {}
            for name in req['methods']:
                values = np.array(score,dtype=np.float32)
                if name=='Q11':
                    values.fill(0)
                with (scratch/(name+'.f32')).open('ab') as f:
                    f.write(values.tobytes())
                pred['methods'][name] = dict(map_sha256=sha256(values.tobytes()).hexdigest())
        preds.append(pred)
        roster[uid] = dict(base,db='ad',category='synthetic',fold='C',role='query' if i else 'cal',
                           split='test' if i else 'train',mask=mask,mask_sha=mask_sha,
                           pixels=len(fg),positive=bool(fg))
    write(tmp_path/'private/roster.json',roster)
    write(tmp_path/'blind/frames.json',frames)
    write(tmp_path/'meta/cohort.json',dict(roster=sha(tmp_path/'private/roster.json'),
                                          frames=sha(tmp_path/'blind/frames.json')))
    (folder/'ranking.jsonl').touch()
    # Six scores >= .5 give two TP. Thirteen >= 0 give three TP.
    ap = dict(Q01=(2*2/6+3/13)/3,Q11=3/13)
    pix = dict(n=3,pixels=13,positive=3,gt=gt.hexdigest(),ap=ap,ranking=sha(folder/'ranking.jsonl'))
    seal(folder,req,preds,pix)
    return folder,scratch,req,preds,pix


def test_independent_check_read_only(packet):
    folder,scratch,_,_,pix = packet
    def inventory():
        return {f:sha(f) for f in folder.parent.rglob('*') if f.is_file()}
    before = inventory()
    for name in ('Q01','Q11'):
        got = replay.check(folder,scratch,name)
        cpu = got['cpu']
        assert cpu['ap']==pytest.approx(pix['ap'][name],abs=1e-15,rel=0)
        assert all(cpu[k]==pix[k] for k in ('pixels','positive','n','gt'))
        assert cpu['positive_levels']==(2 if name=='Q01' else 1)
        assert cpu['tied_positive_levels']==1
        assert got['status']=='passed' and got['method']==name and got['abs_error']<=1e-12
        json.dumps(got,allow_nan=False)
    assert inventory()==before


@pytest.mark.parametrize('case',['order','duplicate','omitted','role','fold','size','arm','rgb','bad_pred',
                                 'fingerprint','short','mask','gt','count','ap','nan','nonfinite','negative'])
def test_reject_invalid_receipt(packet,case):
    folder,scratch,req,preds,pix = packet
    source = scratch/'Q01.f32'
    if case=='order':
        preds[1],preds[2] = preds[2],preds[1]
    elif case=='duplicate':
        preds[2] = preds[1]
        req['queries'][1] = req['queries'][0]
    elif case=='omitted':
        preds.pop()
        req['queries'].pop()
    elif case=='role':
        req['support'].append(req['queries'].pop(0))
    elif case=='fold':
        req['round']='B'
    elif case=='size':
        req['queries'][0]['size']=[2,3]
    elif case=='arm':
        req['arm']='M'
    elif case=='rgb':
        req['queries'][0]['rgb']='different'
    elif case=='bad_pred':
        preds[2]['failed']=True
    elif case=='fingerprint':
        source.write_bytes(source.read_bytes()[::-1])
    elif case=='short':
        source.write_bytes(source.read_bytes()[:-1])
    elif case=='mask':
        (folder.parent/(preds[1]['uid']+'.png')).write_bytes(b'invalid')
    elif case=='gt':
        pix['gt']='incorrect'
    elif case=='count':
        pix['positive']=2
    elif case=='ap':
        pix['ap']['Q01'] += 2e-12
    elif case in ('nonfinite','negative'):
        data = np.fromfile(source,dtype=np.float32)
        data[-1] = np.inf if case=='nonfinite' else -.5
        data.tofile(source)
        preds[-1]['methods']['Q01']['map_sha256']=sha256(data[-3:].tobytes()).hexdigest()
    seal(folder,req,preds,pix)
    if case=='nan':
        # Simulate a damaged receipt from outside the canonical writer.
        p = read(folder/'pixel.json')
        p['ap']['Q01'] = float('nan')
        (folder/'pixel.json').write_text(json.dumps(p))
    with pytest.raises(ValueError):
        replay.check(folder,scratch)
