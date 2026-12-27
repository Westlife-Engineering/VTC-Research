"""NO00. Inspect all dual-count annotations and q004 in context. No references."""
from collections import Counter
from common import OUT,expired,save
from identical.count import split
from locofields.data import fields,queries,index,load_rgb
from locofields.freeze import dump
from scorecard import parents,table

def main():
    ids=parents()
    f=ids[3]
    rows=sorted([r for r in fields(f) if r['category']=='breakfast_box' and 'nectarines' in r['attributes']],key=lambda r:r['id'])
    qs={r['ticket']:r for r in queries(f)}
    assert len(rows)==19 and all(r['kind']=='logical_anomalies' for r in rows)
    details=[]
    for r in rows:
        expired()
        n=r['id'].split('/')[-1].split('.')[0]
        src=index()[r['ticket']]
        q=src['questions'][3]
        assert q['id']==src['id']+'#q004' and q['task']=='Defect Description'
        stem,_,answer=split(q)
        assert len(r['masks'])==1
        m,=r['masks'][0]['labels']
        assert m['name']==r['name']
        print(n,r['attributes']['nectarines'],r['attributes']['tangerines'],m['value'],m['box'],
              'mf' if r['mf'] else 'mu' if r['mu'] else '-',stem.strip(),'=>',answer,flush=True)
        details.append(dict(ticket=r['ticket'],id=r['id'],sha256=r['sha256'],code=m['value'],name=m['name'],
                box=m['box'],pixels=m['pixels'],mf=r['mf'],mu=r['mu'],stem=stem,answer=answer,**r['attributes']))
        # Locally inspect only the 19 query images. No annotation, crop, reference or overlaid model response.
        with load_rgb(qs[r['ticket']]) as im:
            im.thumbnail((410,320))
            im.save(OUT/(n+'.png'))
    groups=[]
    for code in sorted({d['code'] for d in details},reverse=True):
        subset=[r for r in details if r['code']==code]
        h=subset[0]
        groups.append({**{k:h[k] for k in ('code','name','nectarines','tangerines','total')},'images':len(subset),
                       'mf':sum(d['mf'] for d in subset),'mu':sum(d['mu'] for d in subset)})
    table('fruit.csv',groups)
    save('summary.json',dict(inputs=ids,images=len(details),digest=dump('context',details),
         groups=len(groups),totals=dict(Counter(d['total'] for d in details))))
if __name__=='__main__':main()
