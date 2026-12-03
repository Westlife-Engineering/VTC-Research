"""Audit a deadline-interrupted native DocVQA run using persisted native DEBUG responses."""
import argparse
import json
import re
from collections import defaultdict
from pathlib import Path
from statistics import mean

import stage2_diagnose as d

TASK = 'docvqa_val'
BASE = d.ROOT/'logs'
ansi = re.compile(r'\x1b\[[0-9;]*[A-Za-z]')
marker = re.compile(r'\d{4}-\d\d-\d\d \d\d:\d\d:\d\d(?:\.\d+)?\s*\|\s*DEBUG\s*\|\s*[^\n]*?qwen2_5_vl:generate_until:\d+\s*-\s*(Question|Model Raw Response|Model Clean Response): ')

def parse(log):
    text=ansi.sub('',log.read_text(errors='replace'))
    markers=list(marker.finditer(text))
    events=[]
    for i in range(0,len(markers)-2,3):
        a,b,c=markers[i:i+3]
        assert [m[1] for m in (a,b,c)]==['Question','Model Raw Response','Model Clean Response']
        question=text[a.end():b.start()].rstrip('\n')
        raw=text[b.end():c.start()].rstrip('\n')
        stop=markers[i+3].start() if i+3<len(markers) else len(text)
        cleaned=text[c.end():stop].split('\nModel Responding:')[0].rstrip('\n')
        events.append((question,raw,cleaned))
    return events

def prepared_sources(cache, files, count):
    if cache.exists():
        with cache.open() as stream:
            for line in stream:
                yield json.loads(line)
        return
    with cache.with_suffix('.tmp').open('x') as stream:
        for source in d.dataset_rows(files,count):
            image=source.pop('image')
            width,height,sha,grid,_=d.image_identity(image,*d.PIXELS)
            source['measured_image']=[width,height,sha,grid]
            print(json.dumps(source,ensure_ascii=False),file=stream)
            yield source
    cache.with_suffix('.tmp').replace(cache)

def main(out):
    src=BASE/'s2a-full-docvqa_val-W1'
    events=parse(src/'cli.log')
    trace=[r for s in (src/'trace.jsonl').open() if (r:=json.loads(s)).get('image')]
    w0,samples,w0trace=d.load_arm(TASK,'full','W0',5349,'validation','anls','answers')
    assert 0 < len(events) <= len(trace) <= len(samples)
    order=sorted(samples,key=lambda r:r['input'])
    partial={sample['doc_id']:(triple,img) for sample,triple,img in zip(order,events,trace)}
    rows=[]; dedup={}; full_w0={}
    repo,rev,split,n,metric,target=d.RUNS[TASK]
    files=sorted((d.ROOT/'datasets'/repo).glob('validation-*.parquet'))
    for i,source in enumerate(prepared_sources(d.ROOT/"tmp/s2a-docvqa-source-cache.jsonl",files,n)):
        sample=samples[i]; v0=w0trace[i]; sid=(source['ucsf_document_id'],source['ucsf_document_page_no'])
        assert full_w0.setdefault(sid,v0['actual'])==v0['actual']
        if i not in partial: continue
        (formatted,raw,clean),v1=partial[i]
        gold=source['answers']
        assert sample['input']==source['question']+d.DOC_PROMPT_SUFFIX
        assert sample['input'] in formatted and sample['target']==str(gold)
        width,height,sha,grid=source["measured_image"]
        assert v1['image']==v0['image'] and v1['grid']==v0['grid']==grid
        t,h,w=grid
        tok0,tok1=v0['actual'],v1['actual']
        assert tok0==v0['original']==v1['original']==t*h*w//4
        assert tok1==t*max(1,(h//2)*2//3)*max(1,(w//2)*2//3)
        assert dedup.setdefault(sid,(tok0,tok1))==(tok0,tok1)
        arm0=d.scored_output(TASK,source,sample,'anls',gold)
        arm0['visual_tokens']=tok0
        arm1=dict(response=clean,raw_response=raw,score=d.doc_anls(clean,gold),visual_tokens=tok1)
        rows.append(dict(doc_id=i,question_id=source['questionId'],question=source['question'],
                         answers=gold,question_types=source['question_types'] or ['unspecified'],dataset=None,
                         source_image_id=sid,source_image_sha256=sha,pixel_tensor_sha256=v0['image'],
                         original_grid_thw=grid,original_tokens=tok0,W0=arm0,W1=arm1,
                         source_width=width,source_height=height,
                         original_token_bin=d.upper_bin(tok0,d.TOKEN_BINS),
                         resolution_bin_pixels=d.upper_bin(width*height,d.RESOLUTION_BINS)))
    assert len(rows)==len(partial)
    s=dict(status='deadline-interrupted; paired prefix in native prompt-sort order',total=n,
           completed_responses=len(rows),trace_rows=len(trace),complete_W0=w0,
           W0_full_unique_pages=len(full_w0),W0_full_mean_visual_tokens=mean(full_w0.values()),
           W0_full_question_weighted_tokens=mean(v['actual'] for v in w0trace.values()),
           source_unique_pages=len(dedup),source_weighted=[mean(x[j] for x in dedup.values()) for j in (0,1)],
           question_weighted=[mean(x[a]['visual_tokens'] for x in rows) for a in ('W0','W1')],
           overall=d.score_stats(rows,'anls'),anls_difference_distribution=d.anls_difference_distribution(rows),
           strata=d.strata(rows,'anls'))
    out.mkdir(exist_ok=True,parents=True)
    for name,obj in [('summary',s),('examples',d.typical_drops(rows))]:
        (out/(name+'.json')).write_text(json.dumps(obj,ensure_ascii=False,indent=2))
    with (out/'paired.jsonl').open('w') as f:
        for row in rows: print(json.dumps(row,ensure_ascii=False),file=f)
    d.write_strata(out/'strata.csv',{TASK:(s,rows,None)})
    print(s['completed_responses'],s['overall'],s['source_weighted'])

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('out',type=Path)
    main(parser.parse_args().out)
