"""OC00. Review the five sheets in displayed order. This is not blind reannotation."""
from collections import Counter
from common import sha,parent_file,read_jsonl,save
from locofields.freeze import dump
from scorecard import parents,read,table

ATLAS='54cc800a70d0c60694091622dc19235f9efaa97d9618f1be11505c97f9c3cb78'
MANUAL={
    'normal':('FT','YYWWRRYYWRYW',[]),
    'top':('ET','YRYRWRRWYYWW',[255]),
    'bottom':('FE','YWRWYRRWWYYR',[254]),
    'both':('EE','WWRYRYWYYRRW',[254,255]),
    'swap':('TF','YYYWWWYWRRRR',[253])}

def main():
    ids=parents()
    p=parent_file(ids[0],'atlas.jsonl')
    assert sha(p.read_bytes())==read(ids[0])['atlas']==ATLAS
    rr=read_jsonl(p)
    fields=[];stats=[]
    for k,(slots,colors,codes) in MANUAL.items():
        photo=parent_file(ids[0],k+'.png')
        group=[r for r in rr if r['group']==k]
        assert len(group)==len(colors)==12
        centers=[]
        for i,(r,col) in enumerate(zip(group,colors,strict=True)):
            assert r['index']==i+1 and (r['width'],r['height'])==(800,1600)
            assert sorted(x['code'] for x in r['masks'])==codes
            boxes=[b for x in r['masks'] for b in x['regions']]
            yy=sorted((b[1]+b[3])/3200 for b in boxes)
            assert len(yy)==dict(normal=0,top=1,bottom=1,both=2,swap=2)[k]
            assert all(.40<c<.90 for c in yy)
            assert sum(c<.66 for c in yy)==int(k in ('top','both','swap'))
            assert sum(c>=.66 for c in yy)==int(k in ('bottom','both','swap'))
            centers+=yy
            fields.append(dict(ticket=r['ticket'],group=k,index=i+1,slots=slots,color=col,centers=yy))
        cnt=Counter(colors)
        stats.append(dict(group=k,slots=slots,n=len(group),yellow=cnt['Y'],cream=cnt['W'],red=cnt['R'],
                min_upper=min((x for x in centers if x<.66),default=None),max_upper=max((x for x in centers if x<.66),default=None),
                min_lower=min((x for x in centers if x>=.66),default=None),max_lower=max((x for x in centers if x>=.66),default=None)))
    table('colors.csv',stats)
    save('summary.json',dict(inputs=ids,labels=dump('labels',sorted(fields,key=lambda x:x['ticket']))))
if __name__=='__main__':main()
