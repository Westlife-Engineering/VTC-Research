"""MH02. Exact three-factor decomposition of the original minus reflected option margin."""
import csv
from itertools import product
import numpy as np
from common import parent_file,read_jsonl,save
from scorecard import parents,read,table,metric,dump_metrics
from mirrorqa.score import candidates,letters,scopes,grouped

NAMES=('constant','L','S','SL','E','EL','ES','ESL')
BITS=np.array(list(product(range(2),repeat=3)))
W=(-1)**(BITS@BITS.T)
np.testing.assert_array_equal(W@W.T,8*np.eye(8))

def gather(par,src):
    data=read_jsonl(parent_file(src,'cross.jsonl'))
    d={(r['index'],r['reference'],r['axis'],r['E'],r['S'],r['L']):r for r in data}
    assert len(d)==len(data)==400
    with parent_file(par[5],'pairs.csv').open() as f:
        anchors={(int(r['index']),r['axis']):r for r in csv.DictReader(f)}
    dense=read(src).get('size',196)==196
    detail=[]; raw=[]
    for t in candidates(par[3]):
        i=int(t['index']); axis=t['axis']; a=int(t['answer']); b=int(t['alt'])
        terms=[]
        for ref in (False,True):
            z=[]; orig=[]
            for e,s,l in BITS:
                item=d[i,ref,axis,e,s,l]
                assert (item['P'],item['C'],item['R'])==(e,e^s,s^l)
                v,y=letters(item)
                z.append(v[:,a]-v[:,b])
                orig.append(y[0])
            z=np.stack(z)
            coeff=W@z/8
            np.testing.assert_allclose(W@coeff,z,atol=1e-12)
            delta=(z[0]-z[-1])/2
            np.testing.assert_allclose(coeff[[1,2,4,7]].sum(0),delta,atol=1e-12)
            if dense:
                np.testing.assert_allclose(delta.mean(),float(anchors[i,axis]['ref_shift' if ref else 'shift']),atol=1.e-12)
            effect={k:v for k,v in zip(NAMES,coeff)}
            effect['physical']=delta
            for k,j in [('E',4),('S',2),('L',1)]:
                effect[k+'_at_base']=(z[0]-z[j])/2
                effect[k+'_at_mirror']=(z[-1-j]-z[-1])/2
            terms.append(effect)
            for ix,(e,s,l) in enumerate(BITS):
                raw.append(dict(index=i,axis=axis,ref=int(ref),E=e,S=s,L=l,score=z[ix].mean(),
                       pickA=int(orig[ix]==a),pickB=int(orig[ix]==b),answer=orig[ix]))
        for tag,record in [('query',terms[0]),('reference',terms[1]),
                       ('net',{k:terms[0][k]-terms[1][k] for k in terms[0]})]:
            for mode in ('mean','first'):
                entry=dict(index=i,axis=axis,source=t['source'],kind=t['kind'],tag=tag,mode=mode,
                           **{k:int(t[k]) for k in ('full_menu','clean','single','grid')})
                detail.append(dict(**entry,**{k:(float(v.mean()) if mode=='mean' else float(v[0])) for k,v in record.items()}))
    return detail,raw

def summarize(detail):
    out=[]
    for mode in ('mean','first'):
        for tag in ('query','reference','net','delta'):
            rows=[r for r in detail if r['mode']==mode and r['tag']==tag]
            if not rows: continue
            for scope,group in scopes(rows):
                for k in list(NAMES)+['physical','E_at_base','E_at_mirror','S_at_base','S_at_mirror','L_at_base','L_at_mirror']:
                    out.append(dict(mode=mode,tag=tag,scope=scope,term=k,**grouped(group,k)))
    return out

def main():
    par=parents()
    src=par[6]
    detail,raw=gather(par,src)
    out=summarize(detail)
    table('effects.csv',out)
    table('per_axis.csv',detail)
    table('states.csv',raw)
    save('summary.json',dict(inputs=par,n=19,axes=25,checks=read(src)['checks'],isometry=True))
    dump_metrics([metric('reflect','mmad-frame',r['tag']+'.'+r['term'],'weight',r['mean'],'logit','effects.csv')
         for r in out if r['mode']=='mean' and r['scope']=='all'])
if __name__=='__main__':main()
