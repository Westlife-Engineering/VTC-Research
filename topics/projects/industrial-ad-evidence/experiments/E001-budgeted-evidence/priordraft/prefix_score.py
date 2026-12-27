"""PN02. Keep Yes. fixed, compare paired locations and the contribution of new alarms."""
from collections import Counter

from common import parent_file,read_jsonl,save
from priordraft.design import ARMS,KEYS,parse
from priordraft.score import collect,outcomes,paired
from scorecard import parents,read,table


def main():
    ids=parents()
    old,uid=ids[:2]
    p=read(old)['inputs'][0]
    h=read(uid)
    assert h['inputs'][2]==old and h['inputs'][0]==p and h['prefix']=='Yes.'
    free,_=collect(old)
    gold=read(p,'truth.json')
    a,b=[read_jsonl(parent_file(src,'responses.jsonl')) for src in (old,uid)]
    assert [q['sha256'] for q in a]==[q['sha256'] for q in b]
    changes=Counter()
    paired_out=[]
    summary=[]
    for r,x,y in zip(free,a,b,strict=True):
        c=x['category']
        assert c==y['category']==r['product']
        truth=gold[x['sha256']]
        z=dict(group=r['group'])
        for arm in ARMS:
            answers={}
            assert x['arms'][arm]['content']==y['arms'][arm]['content']
            for k in KEYS:
                prev=x['arms'][arm]['answers'][k]
                suffix=y['arms'][arm]['answers'][k]
                assert 0<len(suffix['tokens'])<=h['cap']
                now=dict(raw=h['prefix']+suffix['raw'],stop=suffix['stop'])
                changes['cap']+=now['stop']!='eos'
                changes['no_side']+=parse(c,now)[1]<0
                answers[k]=now
                if parse(c,prev)[0]==1:
                    assert prev['tokens'][:2]==[9454,13]
                    changes['original_yes']+=1
                    changes['suffix_same']+=prev['tokens'][2:]==suffix['tokens']
                    changes['field_same']+=parse(c,prev)==parse(c,now)
            scores=outcomes(c,truth,answers)
            z[arm]={k:v for k,v in scores.items() if k.endswith('_joint') or k in
                    ('follow_side','oppose_side','side_both_clear','wrong_harm','wrong_rescue')}
        paired_out.append(z)
    for group in ('normal','defect'):
        for product in ('all',*sorted({r['product'] for r in free})):
            sub=[(r,z) for r,z in zip(free,paired_out,strict=True) if r['group']==group and product in ('all',r['product'])]
            for arm in ARMS:
                summary.append(dict(group=group,product=product,arm=arm,n=len(sub),
                    free_alarm=sum(r[arm]['side_both_alarm'] for r,z in sub),
                    free_follow=sum(r[arm]['follow_side'] for r,z in sub),
                    forced_follow=sum(z[arm]['follow_side'] for r,z in sub),
                    follow_new_from_silent=sum(r['mean']['follow_side'] and not r['full']['follow_side']
                        and not r['full']['side_both_alarm'] and z[arm]['follow_side'] for r,z in sub),
                    follow_among_joint=sum(r['full']['side_both_alarm'] and r['mean']['side_both_alarm']
                        and r[arm]['follow_side'] for r,z in sub)))
    table('forced.csv',paired(paired_out,*ARMS))
    table('where.csv',summary)
    audit=[]
    for mode,src,data in [('free',old,a),('forced',uid,b)]:
        f=read(src)
        audit.append(dict(mode=mode,n=f['n'],repair=sum(r['repair'] is not None for r in data),
                b1=len(f['checks']),argmax_agree=sum(t['top_match'] for t in f['checks']),
                max_logit_error=max(t['diff'] for t in f['checks']),
                native_generate=int(f['native'][0]['same'])))
    table('audit.csv',audit)
    save('summary.json',dict(inputs=ids,n=len(a),checks=dict(changes),audit=audit))


if __name__=='__main__':
    main()
