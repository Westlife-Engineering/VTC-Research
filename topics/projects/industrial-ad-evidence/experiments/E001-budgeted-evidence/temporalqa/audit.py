"""Check the full call schedule and metadata from the frozen intake and official controls."""
from common import parent_file,read_jsonl
from scorecard import read
from temporalqa.freeze import restore,build,image
from temporalqa.design import ARMS,WIDTH,WORDS,CAP,pixel_digest

def one(a):
    for row in a['answers']:
        assert len(row)==3
        for z in row:
            assert 1<=len(z['tokens'])<=CAP and z['stop'] in ('cap','eos')
            assert (z['tokens'][-1] in (151643,151645))==(z['stop']=='eos')

def audit(ids,parts):
    panel,atlas,review,origin=ids[:4]
    jobs,keys,_=build(atlas,review)
    assert jobs==restore(panel,'queries') and keys==restore(panel,'targets')
    assert read(origin)['inputs'][0]==atlas
    old={r['ticket']:r for r in read_jsonl(parent_file(origin,'read.jsonl'))}
    imgs={};gold={};block={}
    for job,k in zip(jobs,keys):
        assert k['key']==job['key'] and k['block']==job['block']
        for i,r in enumerate(job['frames']):
            a=r['ticket']
            if a not in imgs:
                imgs[a]=image(r)
                gold[a]=[k['targets'][i]]
                block[a]=k['block']
            assert old[a]['sha256']==r['sha256'] and gold[a]==[k['targets'][i]] and block[a]==k['block']
    assert len(imgs)==12
    checks=[];orders=[];alone=[];times=dict(paired=[0,2],blur=[0,2],split=[0,1,2,3],space=[0,1,2,3],tied=[0,0,2,2])
    for i,uid in enumerate(ids[4:4+parts]):
        groups=[0] if i==0 else [1,2]
        s=read(uid)
        assert s['part']==('pilot' if i==0 else 'rest') and s['inputs'][0]==panel
        assert s['words']==list(WORDS) and s['cap']==CAP and len(set(s['tokens']))==5
        assert s['tokens']==read(ids[4])['tokens']
        tests=s['checks']
        assert len(tests)==7 and {t['arm'] for t in tests}==set(ARMS)|{'single'}
        check=dict(part=s['part'],calls=s['calls'],checks=len(tests),top=sum(t['top'] for t in tests),
                   natives=sum(t.get('native',0) for t in tests),paths=sum(t.get('path_same',0) for t in tests),
                   max_error=max(t['err'] for t in tests))
        seq=restore(uid,'orders')
        sing=read(uid,'single.json')
        assert len(seq)==s['n']==8*len(groups)
        assert set(sing)=={a for a in imgs if block[a] in groups}
        assert s['calls']==len(seq)*6*6+len(sing)*3+5
        check.update(single=len(sing),old_equal=0,seq=len(seq),same_visual=0)
        for a,r in sing.items():
            one(r)
            assert r['rgb']==pixel_digest([imgs[a]]) and r['pixels']==old[a]['pixels'] and r['rows']==196
            check['old_equal']+=r['visual']==old[a]['arms']['full']['visual']
            alone.append(dict(block=block[a],targets=gold[a],a=r))
        take=[(q,k) for q,k in zip(jobs,keys) if k['block'] in groups]
        for d,(job,k) in zip(seq,take,strict=True):
            assert d['key']==k['key'] and set(d['arms'])==set(ARMS)
            rr=d['arms']
            frames=[imgs[f['ticket']] for f in job['frames']]
            dup=pixel_digest([x for x in frames for j in range(2)])
            assert rr['split']['pixels']==rr['images']['pixels']
            check['same_visual']+=rr['split']['visual']==rr['images']['visual']
            assert rr['space']['visual']==rr['tied']['visual']
            assert rr['space']['sig']!=rr['tied']['sig']
            for arm,r in rr.items():
                one(r)
                assert len(r['answers'])==4 and r['rows']==WIDTH[arm]
                src=dup if arm in ('split','space','tied') else k['blur'] if arm=='blur' else k['rgb']
                assert r['rgb']==src
                if arm in times:
                    assert r['times']==times[arm] and r['grid']==len(times[arm])==r['fps']
                    assert [z['nonvisual'] for z in r['sig']]==[z['nonvisual'] for z in rr['paired']['sig']]
                    assert r['text']==rr['paired']['text']
            orders.append(dict(k,arms=rr))
        checks.append(check)
    frozen=[]
    for j in range(len(orders)//8):
        src={(d['inner'],d['outer'],d['within']):d for d in orders if d['block']==j}
        assert len(src)==8
        for arm in ARMS:
            twins=[(a['arms'][arm],src[u,v,1]['arms'][arm]) for (u,v,w),a in src.items() if not w]
            equal=lambda field:sum(a[field]==b[field] for a,b in twins)
            if arm=='blur':
                assert all(a==b for a,b in twins)
            else:
                assert equal('pixels')==0
            frozen.append(dict(block=j,arm=arm,pairs=len(twins),pixels=equal('pixels'),visual=equal('visual'),
                               output=equal('answers')))
    return orders,alone,checks,frozen
