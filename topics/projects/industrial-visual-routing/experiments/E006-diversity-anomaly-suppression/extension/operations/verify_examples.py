"""Reproduce the reported P25 2x2 and P61 window intersections from frozen audit packets."""
import argparse
import csv
from pathlib import Path
import numpy as np

from compare_results import DS,OV,rows,table
from evidence_audit import PACKETS,sha


def reader(label):
    base=PACKETS/label
    digests={r['file']:r['sha256'] for r in rows(base/'manifest.csv')}
    def member(name):
        path=base/name
        if sha(path)!=digests[name]:raise ValueError(path)
        return path
    return member,digests


def interaction():
    get,_=reader('P25')
    pairs=rows(get('results/switch/directions.csv'))
    cuts=np.load(get('detail/switch/axes.npz'))['mean4']
    shard=np.load(get('detail/switch/mean4/02688.npz'))
    line,state=shard['line'],shard['state']
    out=[]
    for code,lam,mode in [(2765,6,'ZO'),(2767,6,'FR'),(2770,8,'ZO'),(2772,8,'FR')]:
        p=pairs[code]
        assert (int(p['pair']),p['low'],float(p['lam_high']),p['mode_high'])==(code,'X_RO_2_FO',lam,mode)
        mask=(line==code)&(state>=12219)&(state<=12234)
        assert np.array_equal(state[mask],np.arange(12219,12235))
        data={d:shard[d+'_counts'][mask,:2]for d in DS[:2]}
        ap=shard['KSDD2_rank'][mask,1]
        for j,t in enumerate(state[mask]):
            out.append(dict(signal='mean4',line=code,state=int(t),lower_open=cuts[t-1],upper_closed=cuts[t],
                low=p['low'],high=p['high'],high_lambda=lam,high_mode=mode,
                VisA_micro=data['VisA'][j,0],VisA_fp=data['VisA'][j,1],
                MVTec_micro=data['MVTec'][j,0],MVTec_fp=data['MVTec'][j,1],KSDD2_AP=ap[j]))
    for key,expected in [('VisA_micro',[325,322,329,324]),('VisA_fp',[36,40,38,34]),
                         ('MVTec_micro',[86,83,85,83]),('MVTec_fp',[10,12,10,9])]:
        assert [r[key]for r in out]==np.repeat(expected,16).tolist()
    diff=np.diff(np.array([r['KSDD2_AP']for r in out]).reshape(2,2,16),axis=1)[:,0]*100
    print('P25 paired differences (percentage points)',list(zip(diff.min(1),diff.max(1))))
    return out


def windows():
    get,digests=reader('P61')
    blocks=sorted(k for k in digests if k.startswith('results/comparison/joint_majority-'))
    assert len(blocks)==51
    keep=[]
    for name in blocks:
        with get(name).open() as f:
            for r in csv.DictReader(f):
                if r['low_id']!='16' or r['choose_fo']!='ge':continue
                k,h=int(r['k']),int(r['h'])
                if (178<=k<=180 and h==4)or (183<=k<=185 and h==5):
                    keep.append(r)
    keep.sort(key=lambda r:(int(r['k']),float(r['t']),float(r['u'])))
    scope={(k,t,u)for k in [178,179,180,183,184,185]for t in (1.255,1.26)for u in (.435,.435696935861624,.44)}
    assert len(keep)==36 and {(int(x['k']),float(x['t']),float(x['u']))for x in keep}==scope
    assert all(r['drop_both']=='1' and r['signal']=='PKB0131' for r in keep)
    columns=['position','score_code','signal','t','u','low_id','choose_fo','k','h','drop_both','minimum','public_min']
    for d in DS:
        columns.extend(d+'_'+m for m in ('micro','fp','tp','AUROC','AP','best24','public'))
    evidence=[{k:r[k] for k in columns}for r in keep]
    points=np.array([int(x['position'])for x in keep])
    summary=[dict(window=tag,points=n)for tag,n in [('178-180_ge_4',18),('183-185_ge_5',18),('both',36)]]
    for d in DS:
        slot=np.load(get('detail/index/'+d+'/slots.npy'))[points]
        assert slot.min()>=0
        bits=np.load(get('detail/summaries/common/'+d+'/bits.npy'),mmap_mode='r')[slot]
        assert np.array_equal(np.unpackbits(bits,axis=1).sum(1),[int(x[d+'_public'])for x in keep])
        for r,sub in zip(summary,[bits[:18],bits[18:],bits],strict=True):
            r[d]=int(np.unpackbits(np.bitwise_and.reduce(sub,axis=0)).sum())
    for row,expected in zip(summary,[(1191,1190,1199),(1201,1190,1229),(1160,1151,1171)],strict=True):
        assert tuple(row[d]for d in DS)==expected
        row['min_public']=min(expected)
        row['draws']=2000
    return evidence,summary


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--verify',action='store_true')
    args=p.parse_args()
    table(OV/'P25_interaction.csv',interaction(),args.verify)
    details,summary=windows()
    table(OV/'P61_neighbors.csv',details,args.verify)
    table(OV/'P61_intersections.csv',summary,args.verify)
