"""Verify the E006 extension's review, headline numbers and human-readable release."""
import argparse
from collections import Counter
import csv
from fractions import Fraction
import json
import math
from pathlib import Path
import xml.etree.ElementTree as ET

from compare_results import X,OV,DS,rows,table
from source_inventory import ROOT_EXCLUSIONS
from evidence_audit import PACKETS,CACHE,sha,check


def packets(verify):
    data=[]
    for manifest in sorted(PACKETS.glob('*/manifest.csv')):
        tag=manifest.parent.name
        row=json.loads((CACHE/(tag+'.json')).read_text())
        assert row['packet']==tag and row['manifest']==sha(manifest) and row['failures']==[],tag
        data.append(row)
    check(data)
    mapping=next(r for r in data if r['packet']=='P46-mapping')
    assert mapping['digest'].startswith('a03378318541975c') and mapping['evidence_files']==24
    public=[{**{k:r[k] for k in ('packet','files','bytes','evidence_files','evidence_bytes','manifest','digest')},
             'formats':json.dumps(r['formats'],sort_keys=True,separators=(',',':')),
             'failed':len(r['failures']),'path':'.tmp/e006/tmp/rounds/'+r['packet']+'/manifest.csv'} for r in data]
    table(OV/'resources/packets.csv',public,verify)
    for field in ('files','bytes','evidence_files','evidence_bytes'):
        print(field,'all',sum(x[field]for x in data),'100 studies',sum(x[field]for x in data)-mapping[field])
    print('CSV',sum(x['formats'].get('.csv',0)for x in data))


def close(a,b):
    if not math.isclose(float(a),float(b),rel_tol=0,abs_tol=1e-13):raise ValueError((a,b))


def numerical():
    fixed=rows(OV/'fixed.csv')
    controls=[r for r in fixed if r['kind']=='fixed']
    assert len(fixed)==422 and len(controls)==415
    assert sum(int(r['control24'])for r in controls)==24 and sum(int(r['extra6'])for r in controls)==6
    assert all(r['rows']=='192'for r in controls)
    assert [sum(int(r[d+'_beats_AP192'])for r in controls)for d in DS]==[1,164,266]
    assert not any(int(r['all_AP192'])for r in controls)
    by={r['arm']:r for r in fixed}
    assert len(by)==len(fixed)
    candidate=by['160510']
    assert candidate['all_fixed415']=='1' and by['160690']['all_fixed415']=='1'
    assert all(by[r]['KSDD2_beats_fixed415']=='414' for r in ('36231','36096'))
    for d in DS:
        if d=='KSDD2':
            assert float(candidate[d+'_AP'])>max(float(r[d+'_AP'])for r in controls)
        else:
            for m,w in [('micro',1),('fp',-1),('AUROC',1)]:
                key=d+'_'+m
                assert w*float(candidate[key])>max(w*float(r[key])for r in controls)
    exact={r['arm']:Fraction(r['exact_AP']) for r in rows(OV/'ksdd2_exact.csv')}
    close(100*(exact['160510']-exact['X_RM_2_LR']),0.0009086412582825233)
    values=[(337,33,646,82.61,85.18),(87,7,895,92.14,96.17),(1,40,58,83.59,53.85)]
    products=rows(OV/'choice/products.csv')
    metrics=('micro','fp','tp','AUROC','AP')
    assert len(products)==34*28
    for row in rows(OV/'choice/endpoints.csv'):
        d=row['dataset']
        selected=[r for r in products if r['dataset']==d and r['arm']==row['arm']]
        assert len(selected)==dict(VisA=12,MVTec=15,KSDD2=1)[d]
        for m in metrics:
            close(row[m],by[row['arm']][d+'_'+m])
            close(row[m],math.fsum(float(v[m])for v in selected)/(len(selected)if m in ('AUROC','AP')else 1))
    for d,truth in zip(DS,values,strict=True):
        for m,val in zip(metrics,truth,strict=True):
            scale=100 if m in ('AUROC','AP')else 1
            close(round(scale*float(candidate[d+'_'+m]),2),val)
    failures={(r['arm'],r['group'],r['dataset']):r for r in rows(OV/'failures.csv')}
    for name,group,counts in [('160510','max24',(1444,1290,1510)),('160510','max30',(1273,1245,1474)),
                              ('160510','AP192',(1990,1961,2000)),('36231','max24',(1409,1291,1384)),
                              ('36231','max30',(1254,1237,1334)),('RSW09','max24',(714,592,1573))]:
        assert tuple(int(failures[name,group,d]['passes'])for d in DS)==counts
    for row in failures.values():
        loss=sum(int(n or 0)for k,n in row.items()if k.startswith('only_')or k=='AP_fails')
        assert loss+int(row['passes'])==2000
    for r in rows(OV/'choice/transfers.csv'):
        a,b,c,n=[int(r[k])for k in ('only_choice','only_reference','both','neither')]
        assert a+b+c+n==int(r['n'])
        key=r['dataset']+'_'+{'normal':'fp','micro':'micro','anomaly':'tp'}[r['subset']]
        assert a+c==int(by[r['position']][key])and b+c==int(by[r['reference']][key])
    panels=rows(OV/'panels.csv')
    assert len(panels)==16
    assert max(int(r['primary_peak'])for r in panels)==1291
    assert max(int(r['public_peak'])for r in panels)==1245
    assert len(rows(OV/'P61_neighbors.csv'))==36 and len(rows(OV/'P25_interaction.csv'))==64
    cpu=rows(OV/'resources/cpu_samples.csv')
    assert sum(int(r['count'])for r in cpu)==96068 and len(set(r['packet']for r in cpu))==57
    close(math.fsum(float(r['cpu_hours'])for r in cpu),296.6093766612903)
    gpu=rows(OV/'resources/gpu_processes.csv')
    assert len(gpu)==221 and len(set(g['uuid']for g in gpu))==8 and all(g['end']for g in gpu)
    assert abs(math.fsum(float(g['seconds'])for g in gpu)/3600-308.60417158212925)<1.e-8
    print('Verified endpoint counts, products, exact AP, margins, 2000-draw counts, paired transfers, CPU and GPU totals.')


def resolve_copies(verify):
    """Content alone cannot distinguish the same signal list reused in several rounds."""
    inventory=OV/'inventory'
    catalog=rows(inventory/'files.csv')
    roots={r['stage']:Path(r['report']).parent for r in rows(OV/'rounds.csv')}
    resolved=[]
    for u in rows(inventory/'unmatched.csv'):
        if u['status']!='ambiguous_content':continue
        stage=u['packet']
        label=u['member_or_group']
        name=Path(label).name
        assert label=='detail/summaries/results/'+name and name in ('signals.csv','endpoints.csv')
        target=roots[stage]/'results/paired'/name
        copies=[r['path']for r in catalog if r['sha256']==u['sha256'] and r['bytes']==u['bytes']]
        assert len(copies)>1 and target.as_posix()in copies
        assert sha(PACKETS/stage/label)==u['sha256']==sha(X/target)
        assert (PACKETS/stage/label).read_bytes()==(X/target).read_bytes()
        resolved.append(dict(stage=stage,member=label,same_round_path=target.as_posix(),
                        sha256=u['sha256'],all_copies=' '.join(copies)))
    assert len(resolved)==13
    table(OV/'matched_copies.csv',resolved,verify)


def coverage():
    index=rows(OV/'rounds.csv')
    assert len(index)==100 and len(set(x['stage']for x in index))==100
    text=(X/'INDEX.md').read_text()
    for r in index:
        assert f"[{r['stage']}]({r['report']})" in text
        for key in ('report','protocol','data'):assert (X/r[key]).exists()
    for f in ('nodes.csv','edges.csv'):
        for row in rows(OV/f):
            for key in ('source','evidence','test'):
                if key in row:assert (X/row[key]).is_file()
    catalog=rows(OV/'inventory/files.csv')
    assert len(catalog)>5000 and all(r['read_status']=='read' and not int(r['width_anomalies']or 0) for r in catalog)
    assert rows(OV/'inventory/discrepancies.csv')==[]
    assert len(rows(OV/'resources/packets.csv'))==101
    items=[r for r in rows(OV/'inventory/unmatched.csv') if r['direction']=='source']
    assert len(items)==32 and all('('+r['path']+')' in text for r in items)
    print('Reports',len(index),'source files',len(catalog),'supplements',len(items))
    print('Source types',dict(Counter(r['format'] for r in catalog)))
    print('Source bytes',sum(int(r['bytes'])for r in catalog),'CSV rows including headers',
          sum(int(r['rows'])for r in catalog if r['format']=='csv'))
    return catalog


def final(verify):
    numerical()
    resolve_copies(True)
    catalog=coverage()
    digest=OV/'manifest.csv'
    additional=[p for p in OV.rglob('*')if p.is_file() and p!=digest] + [X/name for name in ROOT_EXCLUSIONS]
    for path in additional:
        if path.suffix=='.csv':
            with path.open(encoding='utf-8-sig',newline='')as f:
                data=csv.reader(f,strict=True)
                width=len(next(data))
                assert all(len(row)==width for row in data),path
        elif path.suffix=='.md':
            for line in path.read_text().splitlines():assert line.rstrip()==line,path
        elif path.suffix=='.svg':ET.parse(path)
        elif path.suffix=='.json':json.loads(path.read_bytes())
        else:raise ValueError(path)
    files=[dict(path=p.relative_to(X).as_posix(),bytes=p.stat().st_size,sha256=sha(p))for p in sorted(additional)]
    table(digest,files,verify)
    published=set(r['path']for r in catalog+files)|{digest.relative_to(X).as_posix()}
    on_disk={p.relative_to(X).as_posix()for p in X.rglob('*')if p.is_file() and '__pycache__'not in p.parts}
    if on_disk!=published:raise ValueError(sorted(on_disk^published))
    print('Extension coverage',len(published),'files. Overview manifest (excluding itself)',len(files),sha(digest))


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--mode',choices=('numbers','packets','copies','final'),default='final')
    parser.add_argument('--verify',action='store_true')
    options=parser.parse_args()
    if not __debug__:raise ValueError('Do not run the audit with -O')
    if options.mode=='numbers':numerical()
    elif options.mode=='packets':packets(options.verify)
    elif options.mode=='copies':resolve_copies(options.verify)
    else:final(options.verify)
