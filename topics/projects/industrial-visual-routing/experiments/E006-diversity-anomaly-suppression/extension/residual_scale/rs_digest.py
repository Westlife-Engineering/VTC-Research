"""Publish P25 support totals and the previously defined contrasts from signed inputs."""
import argparse
import csv
import hashlib
import io
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
SOURCE = HERE.parents[6]/'.tmp/e006/extension/residual_scale'
DATASETS = ('VisA','MVTec','KSDD2')
DEST = HERE/'results/support'
LEVELS = (0,.00390625,.0625,.25,.5,1,1.5,2,3,4,6,8,12,16,32,128,1024,16384)


def signed(path,rec,hash_key='sha256'):
    data=path.read_bytes()
    assert len(data)==int(rec['bytes']) and hashlib.sha256(data).hexdigest()==rec[hash_key],path
    reader=csv.DictReader(io.StringIO(data.decode('utf8'),newline=''))
    for row in reader:
        yield row
    assert reader.line_num==int(rec['rows'])+1,path


def digest(ds):
    base=SOURCE/'support-v1'/('test-'+ds)
    a=json.loads((base/'accepted.json').read_bytes())
    assert a['dataset']==ds and a['phase']=='test' and a['scientific_endpoints']==86
    def support(n):
        return signed(base/n,a['files'][n])
    lookup={r['pair']:r for r in support('comparisons.csv')}
    output=[]
    for r in support('paired.csv'):
        if r['grouping']!='dataset' or r['stratum']!='all':continue
        p=lookup[r['pair']]
        assert all(p[key]==r[key] for key in ('left','right','family'))
        n=int(r['images'])
        assert n==a['images']==sum(int(r['alarm_'+k])for k in ('neither','both','gain','loss'))
        assert int(r['score_same'])+int(r['score_up'])+int(r['score_down'])==n
        assert n-int(r['score_same'])<=int(r['full_reply_changed'])<=int(r['set_changed'])<=int(r['order_changed'])
        output.append(dict(**r,**{k:p[k] for k in p if k not in r},score_changed=n-int(r['score_same'])))
    assert len(set(r['pair']for r in output))==len(output)==490
    folder=HERE/'results/evaluation'/ds
    with (folder/'index.csv').open() as f:
        rec,=[r for r in csv.DictReader(f) if r['table']=='quality']
    qualities={r['arm']:r for r in signed(folder/'quality.csv',rec,'shard_sha256')}
    assert len(qualities)==302
    drift=[]
    for r in support('cal_test_normal.csv'):
        if r['product']!='ALL':continue
        q=qualities[r['arm']]
        assert int(r['test_normal_alarms'])==float(q['fp'])
        drift.append(dict(**r,**{k:q[k]for k in ('role','lam','b','c','micro_tp','tp','auroc','ap','micro_at_05')}))
    assert len(drift)==87
    edges=[]
    for r in output:
        l,p=qualities[r['left']],qualities[r['right']]
        assert float(l['tp'])-float(p['tp'])+float(l['fp'])-float(p['fp'])==int(r['alarm_gain'])-int(r['alarm_loss'])
        if r['family']=='adjacent' and float(r['left_lam'])>float(r['right_lam']):
            assert LEVELS.index(float(r['left_lam']))==1+LEVELS.index(float(r['right_lam']))
            edges.append({k:r[k]for k in ('dataset','left_b','left_c','right_lam','left_lam','left','right',
                'images','order_changed','set_changed','replaced_cells_mean','score_changed','first_id_changed',
                'text_changed','full_reply_changed','alarm_gain','alarm_loss')})
    assert len(edges)==85
    return output,drift,edges


def publish(path,rows,verify):
    fp=io.StringIO(newline='')
    w=csv.DictWriter(fp,fieldnames=list(rows[0]),lineterminator='\n')
    w.writeheader()
    w.writerows(rows)
    data=fp.getvalue().encode()
    if not path.exists() and not verify:
        path.parent.mkdir(parents=True,exist_ok=True)
        with path.open('xb')as f:f.write(data)
    assert path.read_bytes()==data
    print(path.name,len(rows),hashlib.sha256(data).hexdigest())


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--verify',action='store_true')
    parser.add_argument('--output',type=Path,default=DEST)
    a=parser.parse_args()
    for groups,name in zip(zip(*(digest(d)for d in DATASETS)),('all_pairs','normal_drift','ascending')):
        publish(a.output/(name+'.csv'),[r for g in groups for r in g],a.verify)
    root=SOURCE/'static-summary'
    spec=json.loads((root/'accepted.json').read_bytes())
    for d in DATASETS:
        with (HERE/'results/evaluation'/d/'index.csv').open() as f:
            assert {r['receipt_sha256']for r in csv.DictReader(f)}=={spec['inputs'][d]}
    for name,rec in spec['files'].items():
        src=root/(name+'.csv')
        target=a.output/src.name
        assert len(list(signed(src,rec)))==rec['rows']
        if not a.verify and not target.exists():
            with target.open('xb') as f:f.write(src.read_bytes())
        assert target.read_bytes()==src.read_bytes()
        print(name,rec['rows'],rec['sha256'])
if __name__=='__main__':
    main()
