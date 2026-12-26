"""Build an offline review of frozen measurements without thumbnails or raw identifiers."""
from __future__ import annotations
import argparse
import json
from pathlib import Path

if __package__:
    from .recheck import HERE,rows,validate
else:
    from recheck import HERE,rows,validate

TARGET=HERE/'results/value-review.html'
TEMPLATE=HERE/'value/review.html'
TR=HERE/'results/transfer'


def compact(records,names):
    fields=names.split()
    def number(x):
        if x in ('',None):
            return None
        try:
            v=float(x)
        except ValueError:
            return x
        return int(v) if v.is_integer() else round(v,11)
    return [fields,[[number(r[k]) for k in fields] for r in records]]


def payload():
    _,value=validate()
    confirm=json.loads((TR/'decisions.json').read_bytes())['C']
    panels={
        'primary':'method control candidate_mean opponent_mean delta simultaneous_low simultaneous_high group_increased group_decreased group_tied worst_omission',
        'products':'sample metric method control increased decreased tied delta median product_low product_high',
        'classes':'fold db category method coverage miss tiny_groups',
        'paired':'method control opponent_mean delta ci_low ci_high group_increased group_decreased',
        'means':'fold db arm method coverage miss gated_coverage false_open tiny_open ap empty actual gated_actual',
        'ties':'fold db method random_coverage random_miss ceiling',
        'timing':'fold db arm method gpu groups p50_ms p95_ms',
        'atlas':'study cohort query family normal_refs reference_arm arm method coverage miss gated_coverage false_open a2_coverage real_coverage without_vial_coverage timing_block gpu p50_ms p95_ms',
        'headroom':'pool method_count fixed by_product by_image union all_zero_contact all_uncovered',
        'alternatives':'method control left right gained lost tied positive negative tied_products delta',
        'exclusive':'pool method unique unique_macro coverage high high_without_half high_repaired',
        'structure':'attribute level products images regions shared_gap no_contact Q01 Q06 Q11 Q19 Harmonic',
        'fusion':'method arm strong_parent coverage delta_vs_strong ci_low ci_high miss_delta_vs_strong',
        'fusion_changes':'method arm parent parent_exclusive exclusive_lost other_exclusive_gained fusion_only_hit parent_only_hit delta_p50_ms delta_p95_ms',
        'model':'stage arm method signal_coverage model_coverage regions regions_signal_only regions_model_only regions_both regions_neither exclusive_regions_low exclusive_regions_high extra_tiny_low extra_tiny_high extra_false_opens normal_images extra_false_groups normal_groups model_exclusive_low model_exclusive_high uncovered_low uncovered_high model_missed_images model_tiny_missed',
        'missed':'stage arm method model_missed_images contact_images eligible_classes eligible_groups equal_half',
        'concordance':'target method control cue requires calibration_normals min_each products above below equal average omit_low omit_high left right tied',
        'calibration_trends':'method control cue rho omit_low omit_high',
        'geometry':'stage method coverage miss'
    }
    out={}
    for k,s in panels.items():
        table=value[k] if k in value else rows(TR,k)
        if k=='classes':
            table=[r for r in table if r['arm']=='M' and r['method'] in ('Q01','Q11','Harmonic','Q19','Q06')]
        if k=='products':
            table=[r for r in table if r['metric']=='coverage']
        if k=='paired':
            table=[r for r in table if r['fold']=='C' and r['db']=='main' and r['arm']=='M' and
                   r['metric']=='coverage' and r['formal']=='False']
            assert len(table)==28
        if k=='ties':
            table=[r for r in table if r['method']=='Q01']
        out[k]=compact(table,s)
    out['decisions']=confirm['confirm']
    return out


def render():
    raw=json.dumps(payload(),ensure_ascii=False,allow_nan=False,separators=(',',':')).replace('<',r'\u003c')
    template=TEMPLATE.read_text(encoding='utf-8')
    assert template.count('@@DATA@@')==1
    html=template.replace('@@DATA@@',raw)
    assert all(x not in html for x in ('/home/','/tmp/','<script src=','file://','http://','https://','uid_a',
                                      'private/roster','<iframe','<img '))
    return html.encode()


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--check',action='store_true')
    args=parser.parse_args()
    page=render()
    if not args.check:
        TARGET.write_bytes(page)
    assert TARGET.read_bytes()==page
    print('Verified',TARGET.name,len(page),'bytes')
