"""MW02. X and Y are answer names in the prompt, not image labels."""
import json,time
import torch
from common import OUT,expired,parent_file,read_jsonl,save
from contrast.language import Sharded
from engine import tensor_hash
from identical.freeze import restore
from multitask.vqa import Answer
from pairingqa.design import ARMS,SETUPS,derive,mapped
from pairingqa.run_pair import check,compress,decode,encode,render
from scorecard import read,parents

@torch.inference_mode()
def main():
    ids=parents()
    jobs=restore(ids[2],'pilot')
    old=read_jsonl(parent_file(ids[3],'cases.jsonl'))
    prev=read_jsonl(parent_file(ids[4],'pairs.jsonl'))
    e=Sharded(read(ids[1])['source'])
    rd=Answer(e)
    assert read(ids[4])['tokens']==rd.ids and read(ids[4])['lock']==e.lock
    checks=[];start=time.monotonic()
    with (OUT/'pairs.jsonl').open('x') as f:
        for i,((d,rs),ref,pilot) in enumerate(zip(jobs,old,prev,strict=True)):
            expired()
            assert d['uid']==ref['uid']==pilot['uid']
            stem,words=derive(d,rs)
            p={k:encode(e,r,z) for k,r,z in zip('XY',rs,ref['cases'],strict=True)}
            record=dict(uid=d['uid'],questions=d['questions'],visual=[tensor_hash(p[c]['visual']) for c in 'XY'],cases={})
            assert record['visual']==pilot['visual']
            signatures={}
            for key in SETUPS[2:]:
                images=[p[c] for c in key]
                ts=[render(e,images,mapped(stem,words,k),True) for k in [0,1]]
                cases={}
                for arm in ARMS:
                    batch=[compress(t,images,arm) for t in ts]
                    sig=[dict(prompt=t['text_hash'],ids=tensor_hash(t['ids']),pos=tensor_hash(b['pos']),
                             text=t['text'],n=b['text']) for t,b in zip(ts,batch)]
                    assert sig==signatures.setdefault(arm,sig)
                    ans=decode(rd,batch)
                    if not i:
                        for k,(t,b,y) in enumerate(zip(ts,batch,ans)):
                            audit=check(e,rd,t,b,y,arm=='full' and key=='XY' and k==0)
                            checks.append(dict(case=key,arm=arm,k=k,**audit))
                    cases[arm]=dict(signatures=sig,answers=ans)
                record['cases'][key]=cases
            print(json.dumps(record,allow_nan=False),file=f,flush=True)
            if i%4==0:print(i+1,len(jobs),round(time.monotonic()-start,2),flush=True)
    save('summary.json',dict(inputs=ids,panel=ids[2],model='7B',lock=e.lock,tokens=rd.ids,n=len(jobs),part='pilot',
               arms=ARMS,keys=SETUPS[2:],checks=checks,calls=rd.calls,cap=8,side=392))
if __name__=='__main__':main()
