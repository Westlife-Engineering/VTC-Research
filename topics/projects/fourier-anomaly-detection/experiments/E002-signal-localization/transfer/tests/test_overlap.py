"""Auditor controls only. No industrial files or model predictions in these tests."""
import csv
from itertools import combinations

import numpy as np
from PIL import Image

from transfer import overlap as o


def texture():
    y,x = np.mgrid[:768,:768]
    z = (115+38*np.sin(x/15)+27*np.cos(y/10)+21*np.sin((x+3*y)/27)).astype(np.uint8)
    return Image.fromarray(np.stack([z,z+7,z+18],axis=-1))


def test_inventory(tmp_path):
    for name in ('MVTec-AD/c/test/good/1.png','MVTec-AD/c/ground_truth/bad/2.png',
                 'MVTec-AD-2/d/test_private/3.png','MVTec-AD-2/d/test_private_mixed/4.png',
                 'MVTec-AD-2/d/test_public/ground_truth/bad/4.png',
                 'VisA/c/Data/Images/Anomaly/5.JPG','VisA/c/Data/Masks/Anomaly/5.png',
                 'KSDD2/train/10301 (copy).png','KSDD2/train/10301_GT (copy).png'):
        p = tmp_path/name
        p.parent.mkdir(parents=True,exist_ok=True)
        p.touch()
    p = tmp_path/'VisA/split_csv/1cls.csv'
    p.parent.mkdir()
    with p.open('w',newline='') as f:
        csv.writer(f).writerows([['object','split','image'],['c','test','c/Data/Images/Anomaly/5.JPG']])
    rows,masks = o.inventory(tmp_path)
    assert masks == dict.fromkeys(o.DBS,1) and len(rows)==5
    assert sorted(x['split'] for x in rows)==['test','test','test_private','test_private_mixed','train']


def test_exact():
    rows = [dict(width=20,height=10,sha256=h,rgb_sha256='same') for h in ('a','a','b')]
    rows.append(dict(width=10,height=20,sha256='z',rgb_sha256='same'))
    assert o.exact(rows)=={(0,1):'bytes',(0,2):'rgb',(1,2):'rgb'}


def test_pair_retrieval_and_partition():
    rng = np.random.default_rng(13)
    gray = rng.integers(256,size=(12,128,128),dtype=np.uint8)
    low = o.means(gray,8)
    h = rng.integers(2**62,size=len(gray),dtype=np.uint64)
    hd,sq = o.pair_masks(h,h,low,low)
    for i,j in combinations(range(len(gray)),2):
        assert hd[i,j] == int(h[i]^h[j]).bit_count()
        assert sq[i,j] == sum(int(z)**2 for z in low[i]-low[j])
    gray[4] = gray[1]
    rows = [dict(db=db,phash=f'{int(h[k]):016x}',width=100,height=100,sha256=str(k),rgb_sha256=str(k))
            for k,db in enumerate(sorted(o.DBS*3))]
    counts,pairs = o.coarse(rows,gray,{})
    assert len(counts)==10 and sum(x['pairs'] for x in counts.values())==66
    assert len(pairs)==1 and pairs[0][:2]==(1,4)


def test_controls():
    x = texture()
    for kind in ('jpeg75','half','half_jpeg85'):
        record = o.audit_pair(x, o.transcode(x,kind))
        assert record['candidate'] and record['isolate']
    altered = np.array(x)
    altered[320:352,320:352] = 0
    result = o.audit_pair(x,Image.fromarray(altered))
    assert result['candidate'] and not result['isolate'] and result['tile']>8
    rotated = x.transpose(Image.Transpose.ROTATE_90)
    assert not o.audit_pair(x,rotated)['isolate']
    assert not o.audit_pair(Image.new('RGB',(128,128)),Image.new('RGB',(128,128)))['isolate']
