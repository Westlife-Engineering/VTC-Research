"""ON01. Validate swaps at the same prompt and ordinal, and separate fields from counts."""
import runpy,sys
from pathlib import Path
import numpy as np
from common import save
from scorecard import parents,table
from temporalqa.design import COLORS,ARMS,SLOTS
from temporalqa.measure import ordinary,extract,swaps,paired_summary
from temporalqa.audit import audit

def first(rows):
    blocks=sorted(set(s['block'] for s in rows))
    assert blocks==list(range(len(blocks)))
    yield 'Y',[0]
    if len(blocks)>1:
        yield 'W',[1]
        yield 'R',[2]
        yield 'rest',[1,2]
        yield 'all',blocks

def work(items):
    assert items
    base=items[0]
    for k in ('text','grid','rows','times','fps'):
        assert all(d[k]==base[k] for d in items)
    z=[x for d in items for row in d['answers'] for x in row]
    text=sum(sum(d['text'])*len(d['answers']) for d in items)
    return dict(panels=len(items),questions=len(z),grid_steps=base['grid'],fps=base['fps'],
                time_steps='/'.join(map(str,base['times'])),tower_output=196*base['grid'],
                rows=base['rows'],text_per_three=sum(base['text']),text=text,visual=len(z)*base['rows'],
                generated=sum(len(a['tokens']) for a in z),capped=sum(a['stop']=='cap' for a in z))

def shift(src):
    return [(r['inner'],r['outer'],r['within']) for r in src]

def main():
    ids=parents()
    n=int(sys.argv[1])
    assert n in (1,2)
    tests=runpy.run_path(str(Path(__file__).resolve().parents[1]/'tests/test_temporalqa.py'))
    names=['test_frames','test_parse','test_exchanges']
    assert all(k in tests for k in names)
    for k in names:tests[k]()
    rows,alone,checks,frozen=audit(ids,n)
    tabs=dict(check=checks,collision=frozen,answers=[],swaps=[],position=[],comparison=[],cost=[])
    if n==2:tabs.update(position_period=[],comparison_period=[],matched=[])
    for label,blocks in first(rows):
        sample=[r for r in rows if r['block'] in blocks]
        single=[r for r in alone if r['block'] in blocks]
        for arm in (*ARMS,'single'):
            items=[r['a'] for r in single] if arm=='single' else [r['arms'][arm] for r in sample]
            tabs['cost'].append(dict(group=label,arm=arm,**work(items)))
        for period in (False,True):
            meta=dict(group=label,rule='period' if period else 'strict')
            a=[extract(r['a']['answers'],r['targets'],period) for r in single]
            tabs['answers'].append(dict(meta,arm='single',**ordinary(a)))
            stats={};hits={}
            for arm in ARMS:
                data=[extract(r['arms'][arm]['answers'],r['targets'],period) for r in sample]
                tabs['answers'].append(dict(meta,arm=arm,**ordinary(data)))
                hits[arm]=np.concatenate([d['pred']==d['gold'] for d in data])
                obs=[]
                for block in blocks:
                    group=[(r,d) for r,d in zip(sample,data) if r['block']==block]
                    src=dict(zip(shift([r for r,d in group]),[d for r,d in group]))
                    obs+=swaps(src)
                for kind in ('within','across'):
                    for task in ('all',*SLOTS):
                        values=[r for r in obs if r['kind']==kind and (task=='all' or r['task']==task)]
                        tabs['swaps'].append(dict(meta,arm=arm,kind=kind,task=task,**paired_summary(values)))
                if n==1 and period:continue
                for j in range(4):
                    pos=[{k:v[j:j+1] for k,v in d.items()} for d in data]
                    tabs['position_period' if period else 'position'].append(dict(group=label,arm=arm,position=j+1,**ordinary(pos)))
                stats[arm]=obs
            if n==1 and period:continue
            for x,y in [('space','paired'),('space','tied'),('tied','paired'),('split','space'),('images','split')]:
                if n==2:
                    add=hits[x]&~hits[y]
                    sub=hits[y]&~hits[x]
                    tabs['matched'].append(dict(meta,left=x,right=y,yn_gain=int(add[:,:2].sum()),yn_loss=int(sub[:,:2].sum()),count_gain=int(add[:,2].sum()),count_loss=int(sub[:,2].sum())))
                for kind in ('within','across'):
                    r=dict(group=label,left=x,right=y,kind=kind)
                    for k in ('both','all_four','diff_win'):
                        ab=np.asarray([(a[k],b[k]) for a,b in zip(stats[x],stats[y]) if a['kind']==b['kind']==kind])
                        diff=ab[:,0]-ab[:,1]
                        r.update({k+'_up':int((diff>0).sum()),k+'_down':int((diff<0).sum()),k+'_net':int(diff.sum())})
                    tabs['comparison_period' if period else 'comparison'].append(r)
    for name,items in tabs.items():table(name+'.csv',items)
    save('summary.json',dict(inputs=ids,tests=names,n=n,orders=len(rows),single=len(alone),
                            tables={k:len(v) for k,v in tabs.items()}))
if __name__=='__main__':main()
