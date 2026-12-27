"""OI00. Order all wrong-cable-location LOCO queries by anonymous ticket before image inspection."""
from io import BytesIO
from PIL import Image
import numpy as np
from common import OUT,save,sha,expired,parent_file,read_jsonl
from locofields.data import fields,queries,load_rgb
from locofields.freeze import dump
from multitask.release import D
from scorecard import parents,read

def main():
    ids=parents()
    assert read(ids[1])['inputs'][3]==ids[0]
    ff=[r for r in fields(ids[0]) if r['category']=='splicing_connectors' and r['name']=='wrong_cable_location']
    qs={r['ticket']:r for r in queries(ids[0])}
    fourth={r['id']:r['answer'] for r in read_jsonl(parent_file(ids[1],'q004.jsonl'))}
    assert len(ff)==25 and [x['ticket'] for x in ff]==sorted(r['ticket'] for r in ff)
    context=[]
    for i,r in enumerate(ff):
        expired()
        assert r['kind']=='logical_anomalies'
        m,=r['masks']
        l,=m['labels']
        assert l['name']==r['name'] and l['value']==240
        b=(D/'images'/m['id']).read_bytes()
        assert sha(b)==m['sha256']
        with Image.open(BytesIO(b)) as lb:
            a=np.asarray(lb)
            assert lb.size==(1700,850) and (a==240).sum()==l['pixels']==(a>0).sum()
        with load_rgb(qs[r['ticket']]) as im:
            assert im.size==(1700,850)
            if i%5==0:page=Image.new('RGB',(680,5*344))
            page.paste(im.resize((680,340),Image.Resampling.LANCZOS),(0,(i%5)*344))
            if i%5==4:page.save(OUT/f'sheet{i//5}.jpg',quality=95)
        context.append(dict(i=i+1,ticket=r['ticket'],id=r['id'],mf=r['mf'],mu=r['mu'],box=l['box'],q004=fourth.get(r['id'])))
    save('summary.json',dict(inputs=ids,n=len(ff),context=dump('context',context),queries=dump('queries',[qs[r['ticket']] for r in ff])))
if __name__=='__main__':main()
