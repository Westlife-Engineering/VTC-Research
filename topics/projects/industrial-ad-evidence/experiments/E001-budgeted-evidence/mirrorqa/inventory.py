"""MH00. MMAD localization choices and box geometry, frozen MF00b panel only."""
from collections import Counter
from common import save
from multitask.panel import panel
from multitask.release import load,BOX,TASKS,MMAD_SHA,geometry
from scorecard import parents,read,table

def rows():
    p=parents()
    assert read(p[1])['manifest']==MMAD_SHA
    subset=panel(p[0])
    assert len(subset)==144 and sum(len(r['questions']) for r in subset)==712
    boxes=load('mmad_bbox.json',BOX)
    for i,r in enumerate(subset):
        for q in r['questions']:
            if q['task']!=TASKS[2]:continue
            b=boxes[r['id']]
            assert b['image_path']==r['id'] and b['category']==r['category']
            geometry(b)
            w,h=b['width'],b['height']
            coords=[[x/w,y/h,u/w,v/h] for x,y,u,v in b['gt_boxes']]
            j=ord(q['answer'])-65
            yield dict(index=i,id=r['id'],source=r['source'],category=r['category'],qid=q['id'],
                       prompt=q['prompt'].splitlines()[0][10:].strip(),answer=j,
                       correct=q['options'][j],options=q['options'],width=w,height=h,rects=coords)

def main():
    cohort=list(rows())
    save('questions.json',cohort)
    def report(k,v):
        table(k+'.csv',[dict(n=n,text=t) for t,n in Counter(v).most_common()])
    report('prompts',[r['prompt'] for r in cohort])
    report('options',[x for r in cohort for x in r['options']])
    report('answers',[r['correct'] for r in cohort])
    table('ordered.csv',[dict(index=r['index'],source=r['source'],rects=len(r['rects']),stem=r['prompt'],
                    correct=r['correct'],choices=' | '.join(r['options'])) for r in cohort])
    save('summary.json',dict(inputs=parents(),images=len({r['id'] for r in cohort}),n=len(cohort),
         by_source=Counter(r['source'] for r in cohort),option_counts=Counter(len(r['options']) for r in cohort),
         boxes=Counter(len(r['rects']) for r in cohort)))
if __name__=='__main__':main()
