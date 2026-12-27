"""NP01. Select solely from pre-existing NO00 single-class fields."""
from collections import Counter
from PIL import Image
from common import OUT,save,parent_file,read_jsonl,sha,expired
from locofields.data import fields,queries,load_rgb,SAFE
from locofields.freeze import dump
from scorecard import read,parents

def build(run):
    targets=[dict(ticket=r['ticket'],fill=r['attributes']['fill'],mf=r['mf'],mu=r['mu'])
        for r in fields(run) if r['category']=='juice_bottle' and 'fill' in r['attributes']]
    assert Counter(r['fill'] for r in targets)==dict(high=12,low=24,empty=12)
    q={r['ticket']:r for r in queries(run)}
    return [q[r['ticket']] for r in targets],targets

def load(run):
    meta=read(run)
    p=parent_file(run,'inputs.jsonl')
    assert sha(p.read_bytes())==meta['inputs_digest']
    rows=read_jsonl(p)
    assert len(rows)==len({r['ticket'] for r in rows})==48
    assert all(set(r)==set(SAFE) and r['category']=='juice_bottle' for r in rows)
    return rows

def main():
    ids=parents()
    rows,t=build(ids[0])
    frame=Image.new('RGB',(12*100,4*200))
    for i,r in enumerate(rows):
        expired()
        with load_rgb(r) as im:
            assert im.size==(800,1600)
            im.thumbnail((100,200))
            frame.paste(im,(i%12*100,i//12*200))
    frame.save(OUT/'panel.png')
    print(' '.join(r['fill'][0] for r in t))
    save('summary.json',dict(inputs=ids,inputs_digest=dump('inputs',rows),targets=dump('targets',t),
             size=[800,1600],mf=sum(r['mf'] for r in t),mu=sum(r['mu'] for r in t),n=len(rows)))
if __name__=='__main__':main()
