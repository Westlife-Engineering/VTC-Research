"""Score preserved raw generations with the original MMAD parser and summary functions.

Never pass unparseable records into the release's fuzzy matching
or in-place deletion paths. A failed guard halts this parity check with a question ID.
"""
from collections import Counter
import csv
import json
from pathlib import Path
import re
import sys

from data import DATASET, ANNOTATION_SHA, E001_RUN, TASKS, SOURCES
from run import CFG, dump, sha

OUT=Path('../results/mmad')


def unique_letter(text, options, parse):
    # Calling without options first ensures the official fallback can never participate.
    hits=parse(None,text,None)
    if len(hits)!=1 or hits[0] not in options:
        raise ValueError('No unique offered option')
    if hits != parse(None,text,options):
        raise ValueError('Unexpected fallback')
    return hits[0]


def last_offered(raw, options, parse):
    """Official Qwen uses the last match, even when the option text mentions letters."""
    hits=parse(None,raw,None)
    if not hits or hits[-1] not in options or hits!=parse(None,raw,options):
        raise ValueError('Unparseable or unoffered answer')
    return hits


def normalized(name):
    return 'Object Analysis' if name in ('Object Structure','Object Details') else name


def original_questions(tasks=TASKS):
    file=DATASET/'mmad.json'
    assert sha(file)==ANNOTATION_SHA
    source=json.loads(file.read_bytes())
    for image, obj in source.items():
        for ordinal, q in enumerate(obj['conversation'],1):
            if normalized(q['type']) in tasks:
                yield image, f'{image}#q{ordinal:03d}', q


def score(seven=False):
    info=json.loads(Path('official.json').read_bytes())
    if seven:
        from seven import ROOT, FULL, CFG7, ALL, AVERAGE, COLUMNS, OUT as output
        cfg, root, dest = CFG7, FULL, ROOT
        tasks, average, columns, n = ALL, AVERAGE, COLUMNS, 39670
        assert info['parent']==cfg['parent']
    else:
        cfg=json.loads(CFG.read_bytes())
        root=Path(cfg['root'])
        dest=root.parent/info['run_id']
        tasks, average, output, n = TASKS, 'MMAD three-task mean', OUT, 17863
        columns=('detection_pct','classification_pct','localization_pct','three_task_mean_pct')
        assert info['parent']==root.name
    assert cfg['evaluator']==info['revision']
    src=E001_RUN/'upstream'/info['revision']/'evaluation/examples'
    for name,h in info['source_sha256'].items():
        assert sha(src/name)==h
    deps=dest.parent/info['run_id']
    wheel=deps/info['seaborn_wheel']
    assert sha(wheel)==info['seaborn_sha256']
    sys.path[:0]=[str(src),str(wheel),str(deps)]
    from GPT4.gpt4v import GPT4Query
    from helper.summary import caculate_accuracy_mmad, normalize_dataset_name
    import matplotlib.pyplot as plt
    assert Path(sys.modules['GPT4.gpt4v'].__file__)==src/'GPT4/gpt4v.py'
    assert Path(sys.modules['helper.summary'].__file__)==src/'helper/summary.py'
    for raw in ('','A or B','E.','unknown'):
        try:
            unique_letter(raw,{'A':'Yes','B':'No'},GPT4Query.parse_answer)
        except ValueError:
            continue
        raise AssertionError(raw)
    for raw in ('A','A.',' A. Yes. '):
        assert unique_letter(raw,{'A':'Yes','B':'No'},GPT4Query.parse_answer)=='A'
    orig=list(original_questions(tasks))
    assert len(orig)==len(set(qid for _,qid,_ in orig))==n
    assert Counter(normalized(q['type']) for _,_,q in orig)==cfg.get('combined_counts',cfg['counts'])
    assert sum(q['type']==TASKS[0] and len(q['Options'])>2 for _,_,q in orig)==27
    accepted=json.loads((root/'accepted.json').read_bytes())
    work=dest/'upstream-output'
    work.mkdir(exist_ok=False)
    official=[]
    checks=[]
    comparisons=[]
    embedded=[]
    for arm,budget in cfg['visual_rows'].items():
        path=root/'predictions'/(arm+'.jsonl')
        assert sha(path)==accepted['sha256'][path.name]
        items=[]
        forms=Counter()
        with path.open() as f:
            for (image,qid,q),pred in zip(orig,map(json.loads,f),strict=True):
                assert (pred['image_id'],pred['id'],pred['arm'],pred['rows'])==(image,qid,arm,budget)
                raw=pred['raw_response']
                options=q['Options']
                assert q['Answer'] in options
                try:
                    hits=(last_offered(raw,options,GPT4Query.parse_answer) if seven else
                          [unique_letter(raw,options,GPT4Query.parse_answer)])
                    letter=hits[-1]
                except ValueError as e:
                    raise ValueError((arm,qid)) from e
                # Independent anchored extraction catches embedded option letters in explanations.
                m=re.fullmatch(r'([A-E])(?:\.(?:\s+.+)?)?',raw.strip(),flags=re.S)
                assert m and m[1] in options and m[1]==hits[0],(arm,qid)
                if len(hits)>1:
                    forms['multiple']+=1
                    forms['different']+=int(m[1]!=letter)
                    embedded.append(dict(arm=arm,id=qid,raw=raw,official=letter,initial=m[1],
                                         option_echo=raw.strip()[2:].strip()==options[m[1]]))
                forms['letter' if raw.strip()==letter else 'period' if raw.strip()==letter+'.' else 'with_text']+=1
                comparisons.append(letter==pred['parsed'])
                items.append(dict(image=image,question_id=qid,question_type=q['type'],
                                  correct_answer=q['Answer'],gpt_answer=letter))
        target=work/(arm+'.json')
        dump(target,items)
        stats=caculate_accuracy_mmad(str(target))
        plt.close('all')
        csvpath=work/(arm+'_accuracy.csv')
        with csvpath.open() as f:
            result={r['']:r for r in csv.DictReader(f)}
        assert set(result)==set(SOURCES)|{'Average'}
        for source in SOURCES:
            for t in tasks:
                part=[i for i in items if normalized(i['question_type'])==t and normalize_dataset_name(i['image'].split('/')[0])==source]
                assert stats[source][t]['total']==len(part)
                assert stats[source][t]['correct']==sum(i['correct_answer']==i['gpt_answer'] for i in part)
        for source in [*SOURCES,'Average']:
            scores=[float(result[source][t]) for t in tasks]
            assert abs(sum(scores)/len(tasks)-float(result[source]['Average']))<1e-10
            official.append(dict(arm=arm,source='ALL' if source=='Average' else source,
                                 **dict(zip(columns, [*scores,float(result[source]['Average'])],strict=True))))
        checks.append(dict(arm=arm,questions=len(items),correct=sum(i['gpt_answer']==i['correct_answer'] for i in items),
                           **{k:forms[k] for k in ('letter','period','with_text')},unoffered=0,
                           **(dict(multiple_matches=forms['multiple'],initial_different=forms['different'])
                              if seven else dict(ambiguous=0)),
                           fuzzy_matches=0,dropped=0,raw_sha256=sha(path),upstream_csv_sha256=sha(csvpath)))
    # Only now compare published scores, without using them to generate any official answers.
    with (output/'task_results.csv').open() as f:
        previous={(r['arm'],r['source'],r['task']):float(r['estimate']) for r in csv.DictReader(f) if r['parser']=='fixed'}
    errors=[abs(r[col]-previous[r['arm'],r['source'],name]) for r in official
            for col,name in zip(list(r)[2:],(*tasks,average),strict=True)]
    summary=dict(parent=cfg['parent'] if seven else root.name,score_id=dest.name,official_requests=len(comparisons),
                 label_disagreements=comparisons.count(False),compared_scores=len(errors),
                 max_absolute_difference_pp=max(errors),forms={k:sum(c[k] for c in checks)
                 for k in ('letter','period','with_text','unoffered','fuzzy_matches','dropped')})
    if seven:
        dump(dest/'multiple.json',embedded)
        summary.update(multiple=len(embedded),exact_option_echo=sum(r['option_echo'] for r in embedded),
                       initial_different=sum(r['official']!=r['initial'] for r in embedded))
    else:
        summary['forms']['ambiguous']=0
    dump(dest/'comparison.json',summary)
    print(summary)
    assert len(comparisons)==11*n and all(comparisons) and len(errors)==55*len(columns) and max(errors)<1e-10
    for name,records in [('official_scores',official),('official_checks',checks)]:
        with (output/(name+'.csv')).open('w',newline='') as f:
            out=csv.DictWriter(f,list(records[0]),lineterminator='\n')
            out.writeheader()
            out.writerows(records)


if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser()
    parser.add_argument('--seven',action='store_true')
    score(parser.parse_args().seven)
