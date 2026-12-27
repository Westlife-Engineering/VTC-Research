"""ON02. Check endpoint replay, representation and position controls, then score all variants."""
import runpy
from pathlib import Path
import numpy as np
from common import save
from scorecard import parents,read,table
from temporalqa.freeze import restore
from temporalqa.audit import one
from temporalqa.design import SLOTS,COLORS,WORDS,CAP
from temporalqa.layout import VARIANTS
from temporalqa.measure import ordinary,extract,swaps,paired_summary
from temporalqa.score import work

def audit(panel,previous,uid):
    summary=read(uid)
    width=summary['width']
    assert width in (392,784)
    short=width==392
    if short:
        from temporalqa.transfer import TRANSFER
        arms=TRANSFER
    else:arms=tuple(VARIANTS)
    blocks=[1,2] if short else [0]
    s=read(previous)
    assert summary['inputs'][2]==previous and summary['inputs'][0]==panel==s['inputs'][0]
    assert s['tokens']==summary['tokens'] and summary['words']==list(WORDS) and summary['cap']==CAP
    assert summary['arms']==list(arms)
    src=restore(uid,'decisions')
    assert len(src)==8*len(blocks) and summary['calls']==len(src)*len(arms)*6
    old=restore(previous,'orders')
    data=[r for r in restore(panel,'targets') if r['block'] in blocks]
    checks=[]
    for a,b,d in zip(src,old,data,strict=True):
        assert d['key']==a['key']==b['key']
        assert a['pre']==b['arms']['images']['visual']==b['arms']['split']['visual']
        assert a['visual']==b['arms']['space' if short else 'split']['visual']
        out=a['arms']
        assert list(out)==list(arms)
        assert set(a['checks'])==({'split'} if short else {'split','images'})
        for arm,c in a['checks'].items():
            alias='space' if short else arm
            oldans=b['arms'][alias]['answers']
            newans=out[arm]['answers']
            assert c['n']==12
            assert c['paths']==sum(x['tokens']==y['tokens'] for r,t in zip(oldans,newans) for x,y in zip(r,t))
            assert c['exact']==sum(x==y for r,t in zip(oldans,newans) for x,y in zip(r,t))
            checks.append(dict(arm=arm,**c))
        for arm,r in out.items():
            one(r)
            boundary,axes,late=VARIANTS[arm]
            assert len(r['answers'])==4 and r['rows']==width
            assert [v+(0 if boundary=='none' else 6) for v in out['split']['text']]==r['text']
            def same(x,y,field):
                return all(i[field]==j[field] for i,j in zip(out[x]['sig'],out[y]['sig'],strict=True))
            if axes in ('v','i'):
                assert same(arm,'split' if axes=='v' else 'images','visual')
            if boundary!='none':
                assert same(arm,'images','nonvisual')
                assert same(arm,'images','body')==(boundary!='blank')
            else:assert same(arm,'split','body')
        if 'stack_i' in out:
            assert all(same('stack_i','images',k) for k in ('visual','body','nonvisual'))
            assert not same('stack_i','images','pos')
        d['arms']=out
        if short:d['prior']=b['arms']
    report=[]
    for arm in sorted(set(r['arm'] for r in checks)):
        g=[r for r in checks if r['arm']==arm]
        report.append(dict(arm=arm,orders=len(g),n=sum(r['n'] for r in g),same=sum(r['paths'] for r in g),
                           exact=sum(r['exact'] for r in g),error=max(r['max_error'] for r in g)))
    return arms,data,blocks,report

def main():
    ids=parents()
    tests=runpy.run_path(str(Path(__file__).resolve().parents[1]/'tests/test_temporalqa.py'))
    names=[k for k in tests if k.startswith('test_')]
    assert len(names)==4
    for k in names:tests[k]()
    arms,data,blocks,report=audit(*ids[:3])
    namesets=[(COLORS[b],[b]) for b in blocks]
    if len(blocks)>1:namesets.append(('rest',blocks))
    tabs=dict(check=report,answers=[],swaps=[],position=[],cost=[],delta=[])
    for label,group in namesets:
        sample=[r for r in data if r['block'] in group]
        for arm in arms:
            rows=[r['arms'][arm] for r in sample]
            items=[dict(grid=4,times=[],fps=None,**r) for r in rows]
            w=work(items)
            del w['time_steps'],w['fps']
            tabs['cost'].append(dict(group=label,arm=arm,**w))
        for period in (False,True):
            meta=dict(group=label,rule='period' if period else 'strict')
            outcomes={}
            for arm in arms:
                preds=[extract(r['arms'][arm]['answers'],r['targets'],period) for r in sample]
                out=ordinary(preds)
                outcomes[arm]=np.concatenate([d['pred']==d['gold'] for d in preds])
                tabs['answers'].append(dict(meta,arm=arm,**out))
                obs=[]
                for block in group:
                    src={(r['inner'],r['outer'],r['within']):d for r,d in zip(sample,preds) if r['block']==block}
                    obs+=swaps(src)
                for kind in ('within','across'):
                    for task in ('all',*SLOTS):
                        v=[r for r in obs if r['kind']==kind and (task=='all' or r['task']==task)]
                        tabs['swaps'].append(dict(meta,arm=arm,kind=kind,task=task,**paired_summary(v)))
                for j in range(4):
                    pos=[{k:v[j:j+1] for k,v in d.items()} for d in preds]
                    tabs['position'].append(dict(meta,arm=arm,position=j+1,**ordinary(pos)))
            if 'prior' in sample[0]:
                for arm in ('split','images','paired'):
                    data0=[extract(r['prior'][arm]['answers'],r['targets'],period) for r in sample]
                    ref=np.concatenate([d['pred']==d['gold'] for d in data0])
                    for name in ('split','images'):
                        cur=outcomes[name]
                        f=cur&~ref
                        m=ref&~cur
                        tabs.setdefault('compression',[]).append(dict(meta,arm=name,reference=arm,yn_gain=int(f[:,:2].sum()),yn_loss=int(m[:,:2].sum()),count_gain=int(f[:,2].sum()),count_loss=int(m[:,2].sum())))
            for arm,v in outcomes.items():
                for ref in (('split','images','mark') if 'prior' in sample[0] else ('split','images')):
                    if arm==ref:continue
                    base=outcomes[ref]
                    f=v&~base
                    r=base&~v
                    tabs['delta'].append(dict(meta,arm=arm,ref=ref,yn_gain=int(f[:,:2].sum()),yn_loss=int(r[:,:2].sum()),
                                              count_gain=int(f[:,2].sum()),count_loss=int(r[:,2].sum())))
    for k,v in tabs.items():table(k+'.csv',v)
    save('summary.json',dict(inputs=ids,tests=names,arms=arms,blocks=blocks,tables={k:len(v) for k,v in tabs.items()}))
if __name__=='__main__':main()
