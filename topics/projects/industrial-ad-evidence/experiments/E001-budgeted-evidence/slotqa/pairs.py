"""OC01 post-hoc. Which field subsets uniquely encode these five visible states?"""
from itertools import combinations
from collections import Counter
from pathlib import Path
import runpy
from common import parent_file,read_jsonl,save,sha
from slotqa.measure import gold,derive
from slotqa.design import STATES,METHODS
from scorecard import read,parents,table
from locofields.freeze import dump

ATTRS=('count','upper','lower','above')

def resolve(obs,keys):
    possible=[s for s in STATES if all(obs[k]==gold(s)[k] for k in keys)]
    if len(possible)==1:return derive(possible[0])
    return 'multiple' if possible else 'conflict'

def main():
    ids=parents()
    suite=runpy.run_path(str(Path(__file__).resolve().parents[1]/'tests/test_slotqa_pairs.py'))
    tests=[k for k in suite if k.startswith('test_')]
    for k in tests:suite[k]()
    p=parent_file(ids[0],'decisions.jsonl')
    assert sha(p.read_bytes())==read(ids[0])['records'] and read(ids[0])['inputs'][2]==ids[1]
    assert read(ids[1],'blind.json')['answers']['count']['raw'].strip()=='3'
    d=read_jsonl(p)
    results=[];detail=[]
    for keys in (*combinations(ATTRS,2),ATTRS):
        identifiable=sum(resolve(gold(s),keys)==derive(s) for s in STATES)
        for m in (*METHODS,'blind'):
            g=[x for x in d if x['method']==m]
            assert len(g)==60 and all(sum(x['slots']==k for x in g)==12 for k in STATES)
            right=Counter()
            pred=Counter()
            for x in g:
                op=resolve(x['pred'],keys)
                pred[op]+=1
                if op==derive(x['slots']):right[x['slots']]+=1
                detail.append(dict(ticket=x['ticket'],method=m,keys=keys,action=op))
            ok=sum(right.values())
            clash=pred['conflict']
            amb=pred['multiple']
            results.append(dict(fields='+'.join(keys),method=m,identifiable=identifiable,
                right=ok,wrong=60-clash-amb-ok,conflict=clash,multiple=amb,
                **{k:right[k] for k in STATES}))
    table('subsets.csv',results)
    save('summary.json',dict(inputs=ids,tests=tests,details=dump('pairs',detail)))
if __name__=='__main__':main()
