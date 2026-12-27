"""OI00. Map the second visual transcription to filenames only after writing it in presentation order."""
from common import save,parent_file,sha,read_jsonl
from scorecard import parents,read,table
from locofields.freeze import dump

SECOND='22 32 33 53 21 21 31 32 22 32 54 21 22 21 33 54 21 52 22 52 22 32 21 33 53 53 22 21 31 31 32 33 33 31 31 54 54 22 22 33 54 52 33 52 51 52 52 21 53 32'.split()
LOCK='137ca9fa1205406c7ac8fbce35fde7bf50986bd5e82ed94f66246f661ffe2f7d'
def main():
    ids=parents()
    uid,vid=ids[:2]
    p=parent_file(uid,'order.jsonl')
    assert sha(p.read_bytes())==read(uid)['order']==LOCK
    for k in range(5):parent_file(uid,f'ends{k}.jpg')
    labels={r['ticket']:r for r in read_jsonl(parent_file(vid,'labels.jsonl'))}
    pairs=[]
    for i,(key,entry) in enumerate(zip(SECOND,read_jsonl(p),strict=True)):
        lab=labels[entry['ticket']]
        side=entry['side']
        n,j=map(int,key)
        pairs.append(dict(**entry,index=i+1,n=n,j=j,n_ok=int(n==lab[side[0].upper()]),j_ok=int(j==lab[side])))
    assert len({(a['ticket'],a['side']) for a in pairs})==50
    table('cross.csv',[dict(side=s,n=25,count_agree=sum(r['n_ok'] for r in pairs if r['side']==s),
           position_agree=sum(r['j_ok'] for r in pairs if r['side']==s)) for s in ('left','right')])
    save('summary.json',dict(inputs=ids,digest=dump('pairs',pairs),
                  diff=[x['index'] for x in pairs if not x['n_ok'] or not x['j_ok']]))
if __name__=='__main__':main()
