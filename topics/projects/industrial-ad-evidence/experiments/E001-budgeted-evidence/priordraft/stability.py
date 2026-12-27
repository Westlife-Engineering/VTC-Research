"""PN02a. Hold all observed positive suffixes exactly fixed in a sensitivity analysis."""
from common import parent_file,read_jsonl,save
from priordraft.design import ARMS,KEYS,parse
from priordraft.score import paired,outcomes
from scorecard import parents,read,table


def main():
    ids=parents()
    assert read(ids[2])['inputs'][:2]==ids[:2] and read(ids[1])['inputs'][2]==ids[0]
    a,b=[read_jsonl(parent_file(src,'responses.jsonl')) for src in ids[:2]]
    gold=read(read(ids[0])['inputs'][0],'truth.json')
    assert [q['sha256'] for q in a]==[q['sha256'] for q in b] and len(a)==len(gold)
    rows=[]
    diff=[]
    for x,y in zip(a,b,strict=True):
        c=x['category']
        truth=gold[x['sha256']]
        group=('normal','defect')[truth['defect']]
        z=dict(group=group)
        for arm in ARMS:
            answers={}
            for k in KEYS:
                prev=x['arms'][arm]['answers'][k]
                suffix=y['arms'][arm]['answers'][k]
                now=dict(raw='Yes.'+suffix['raw'],stop=suffix['stop'])
                if parse(c,prev)[0]==1:
                    if prev['tokens'][2:]!=suffix['tokens']:
                        diff.append(dict(product=c,group=group,arm=arm,key=k,
                            field_changed=int(parse(c,prev)!=parse(c,now))))
                    answers[k]=prev
                else:
                    answers[k]=now
            scores=outcomes(c,truth,answers)
            z[arm]={k:v for k,v in scores.items() if k.endswith('_joint') or k=='follow_side'}
        rows.append(z)
    table('stable.csv',paired(rows,*ARMS))
    save('summary.json',dict(inputs=ids,n=len(a),changes=diff))


if __name__=='__main__':
    main()
