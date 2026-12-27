"""Pair changes under the same two alternatives. Check old totals exactly after shared refactor."""
import csv
from common import save,parent_file
from scorecard import read,table,parents
from describepair.check import grade
from describepair.score import locked,ARMS,GROUPS,member

def main():
    d,pairs,notes=locked()
    r=parents()
    old,new=r[5],r[7]
    assert read(new)['inputs'][:7]==r[:7] and read(new)['repairs']==read(r[4])['repair']
    prev,prior,switch=grade(d,pairs,read(old,'responses.json'),[*ARMS,'gold','blank'])
    for key,rows in [('total',prior),('change',switch),('by_pair',prev)]:
        with parent_file(r[6],key+'.csv').open() as f:
            saved=list(csv.DictReader(f))
        assert saved==[{k:str(v) for k,v in row.items()} for row in rows]
    px,total,move=grade(d,pairs,read(new,'responses.json'),ARMS)
    compare=[]
    for src in GROUPS:
        for arm in ARMS:
            def get(rows):return [q for q in rows if member(src,q['source']) and q['arm']==arm]
            z=list(zip(get(prev),get(px),strict=True))
            assert all((u['a'],u['b'])==(v['a'],v['b']) for u,v in z)
            for key in ['both','win','double']:
                compare.append(dict(source=src,arm=arm,n=len(z),metric=key,**{
                   f'note{i}_pixel{j}':sum(x[key]==i and y[key]==j for x,y in z) for i in (0,1) for j in (0,1)}))
    table('by_pair.csv',px);table('total.csv',total);table('change.csv',move);table('contrast.csv',compare)
    save('summary.json',dict(inputs=r,n=len(px),pairs=len(pairs),totals=total[:2],old_reproduced=True))
if __name__=='__main__':main()
