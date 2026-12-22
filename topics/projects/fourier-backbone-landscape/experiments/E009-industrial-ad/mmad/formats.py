"""Count answer forms without modifying either of the two prespecified scores."""
import csv
import json
from collections import Counter
from pathlib import Path

from run import CFG, lines
from data import TASKS
from stats import parse_strict


def main():
    cfg=json.loads(CFG.read_bytes())
    root=Path(cfg['root'])
    questions=[q for row in lines(root/'manifest.jsonl') for q in row['questions']]
    counts=Counter()
    for arm in cfg['visual_rows']:
        with (root/'predictions'/(arm+'.jsonl')).open() as f:
            for q,r in zip(questions,map(json.loads,f),strict=True):
                assert r['id']==q['id']
                text=r['raw_response'].strip()
                if parse_strict(text,q['options']):
                    kind='single_letter'
                elif r['parsed'] and text==r['parsed']+'.':
                    kind='letter_period'
                elif r['parsed']:
                    kind='other_valid_fixed'
                else:
                    kind='invalid_fixed'
                counts[arm,q['task'],kind]+=1
    names=['single_letter','letter_period','other_valid_fixed','invalid_fixed']
    with Path('../results/mmad/answer_format.csv').open('w',newline='') as f:
        writer=csv.writer(f,lineterminator='\n')
        writer.writerow(['arm','task','n',*names])
        for arm in cfg['visual_rows']:
            for task in TASKS:
                row=[counts[arm,task,k] for k in names]
                assert sum(row)==cfg['counts'][task]
                writer.writerow([arm,task,sum(row),*row])


if __name__=='__main__':
    main()
