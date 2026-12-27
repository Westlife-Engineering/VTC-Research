"""NO00 manual review log. Locked to the one 19-image set. Not a new language scorer."""
from collections import Counter
from common import parent_file,read_jsonl,save,sha
from locofields.freeze import dump
from scorecard import parents,read,table

# In sequence of assistant visual inspection of complete frames and unmodified fourth answers.
# The same reviewer has seen the codes: this checks consistency with visible labels.
REASONS=(
    'generic_wrong_fruit','generic_mismatch','generic_mismatch','relative_citrus_claim',
    'generic_mix','size_and_color','unspecified_item','unspecified_type',
    'nectarine_absent','one_variety','unspecified_selection','skin_only',
    'tangerines_only','empty_compartment','peach_unspecified_alias',
    'unspecified_expected_content','skin_only','both_present','template_difference',
)
def judge(reason,n,t):
    compatible={'nectarine_absent':n==0,'one_variety':(n>0)+(t>0)==1,'tangerines_only':n==0<t,
                'empty_compartment':n==t==0,'both_present':n>0 and t>0}
    if reason not in compatible:return 'insufficient'
    return 'compatible' if compatible[reason] else 'conflict'

def main():
    ids=parents()
    assert judge("one_variety",1,1)=="conflict" and judge("nectarine_absent",0,2)=="compatible" and judge("skin_only",0,0)=="insufficient"
    fruit=ids[4]
    path=parent_file(fruit,'context.jsonl')
    assert sha(path.read_bytes())==read(fruit)['digest']=='732bb0c4f87e5f1392e2f2dceae3c0f1a7653ff2eca79239cfc745efe1844968'
    assert read(fruit)['inputs']==ids[:4]
    rows=read_jsonl(path)
    assert len({r['stem'] for r in rows})==1
    for r,reason in zip(rows,REASONS,strict=True):
        r.update(q004_reason=reason,q004_review=judge(reason,r['nectarines'],r['tangerines']),
                 whole_frame_visual_check='consistent_unblinded',explicit_joint_numbers=False)
    groups=[]
    for k in sorted({r['code'] for r in rows},reverse=True):
        g=[r for r in rows if r['code']==k]
        groups.append(dict(code=k,images=len(g),**{v:sum(r['q004_review']==v for r in g)
                          for v in ('compatible','insufficient','conflict')}))
    table('review.csv',groups)
    save('summary.json',dict(inputs=ids,manual=dump('review',rows),verdict=dict(Counter(r['q004_review'] for r in rows))))
if __name__=='__main__':main()
