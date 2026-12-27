"""ON00. Reuse verified OC00 identifiers. Store query order separately from evaluation labels."""
from collections import Counter
from PIL import Image
from common import expired,save,sha,parent_file,read_jsonl
from locofields.data import load_rgb
from locofields.freeze import dump
from scorecard import parents,read,table
from slotqa.design import panel
from temporalqa.design import COLORS,STATES,answer,orders,mean_frames,pixel_digest,questions

def restore(uid,k):
    p=parent_file(uid,k+'.jsonl')
    assert sha(p.read_bytes())==read(uid)[k]
    return read_jsonl(p)

def image(r):
    with load_rgb(r) as im:
        assert im.size==(800,1600)
        return im.resize((392,392),Image.Resampling.BICUBIC)

def build(atlas,verify):
    assert read(verify)['inputs'][0]==atlas
    rows=restore(verify,'labels')
    questions_by_id={r['ticket']:r for r in panel(atlas)}
    jobs=[];keys=[];summary=[]
    for j,color in enumerate(COLORS):
        expired()
        items={}
        for s in STATES:
            group=[r['ticket'] for r in rows if r['color']==color and r['slots']==s]
            assert len(group)>=3
            items[s]=questions_by_id[min(group)]
        frames={k:image(r) for k,r in items.items()}
        seen=set();blurs=[]
        for i,v in enumerate(orders()):
            seq=v['states']
            seen.add(tuple(seq))
            src=[frames[k] for k in seq]
            targets=[answer(k) for k in seq]
            for start in (0,2):
                assert targets[start][v['inner']]!=targets[start+1][v['inner']]
                assert targets[start][1-v['inner']]==targets[start+1][1-v['inner']]
            key=sha(('ON00/'+','.join(items[k]['ticket'] for k in seq)).encode())
            jobs.append(dict(block=j,key=key,frames=[items[k] for k in seq]))
            keys.append(dict(block=j,key=key,targets=targets,rgb=pixel_digest(src),blur=pixel_digest(mean_frames(src)),**v))
            blurs.append(keys[-1]['blur'])
        assert len(seen)==8 and Counter(blurs).most_common()[0][1]==2 and len(set(blurs))==4
        assert all(blurs[i]==blurs[i+1] for i in range(0,8,2))
        assert all(Counter(r[k] for r in seen)==Counter({s:2 for s in STATES}) for k in range(4))
        summary.append(dict(block=j,color=color,photos=len(set(r['sha256'] for r in items.values())),orders=len(seen),
                            distinct_blur=len(set(blurs)),positions_per_photo=4,repeats_per_position=2))
    assert len({q['sha256'] for x in jobs for q in x['frames']})==12
    sort=lambda r:r['key']
    return sorted(jobs,key=sort),sorted(keys,key=sort),summary

def main():
    ids=parents()
    jobs,keys,summary=build(*ids[:2])
    table('groups.csv',summary)
    save('summary.json',dict(inputs=ids,n=len(jobs),queries=dump('queries',jobs),targets=dump('targets',keys),
         questions=[questions(i) for i in (0,1,2,3,None)]))
if __name__=='__main__':main()
