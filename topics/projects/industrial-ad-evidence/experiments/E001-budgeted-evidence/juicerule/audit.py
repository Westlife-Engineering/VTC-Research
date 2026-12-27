"""After locking blind readings: inspect overlap and pixel medians in both liquid windows."""
from PIL import Image
import numpy as np
from common import parent_file, save
from juicerule.review import panel
from liquidqa.panel import load as np_rows
from locofields.data import fields
from scorecard import parents, read, table

def main():
    ids=parents()
    run=ids[0]
    atlas=read(run)['inputs'][0]
    source,_,oc,npanel=read(atlas)['inputs']
    src={r['ticket']:r for r in fields(source)}
    ocset={r['ticket'] for r in panel(oc,'queries')}
    npset={r['ticket'] for r in np_rows(npanel)}
    allrows=panel(run,'review')
    selected={r['ticket'] for r in panel(run,'bottles')}
    liquid=Image.open(parent_file(atlas,'liquid.png'))
    stats=[];exposure=[]
    for name,rows in [('review',allrows),('selected',[r for r in allrows if r['ticket'] in selected])]:
        keys={r['ticket'] for r in rows}
        exposure.append(dict(group=name,n=len(keys),oc=len(keys&ocset),np=len(keys&npset),
            mf=sum(src[t]['mf'] for t in keys),mu=sum(src[t]['mu'] for t in keys),
            good=sum(src[t]['kind']=='good' for t in keys)))
    for c in 'WRY':
        group=[r for r in allrows if r['liquid']==c]
        for region,bbox in [('neck',(40,17,120,77)),('base',(0,79,160,135))]:
            z=[]
            for r in group:
                idx=r['liquid_index']-1
                x,y=idx%8*172,idx//8*140
                a,b,d,e=bbox
                z.append(np.median(np.asarray(liquid.crop((x+a,y+b,x+d,y+e))),axis=(0,1)))
            stats.append(dict(color=c,region=region,n=len(z),**{
                k+op:float(f(z,axis=0)[i]) for op,f in [('min',np.min),('max',np.max)] for i,k in enumerate('rgb')}))
    table('exposure.csv',exposure)
    table('liquid.csv',stats)
    save('summary.json',dict(inputs=ids,exposure=exposure))
if __name__=='__main__':
    main()
