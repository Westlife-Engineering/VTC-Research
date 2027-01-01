"""Same-image replay summary for R3. Validate the source before exporting any counts."""
import argparse
from pathlib import Path

from publish import digest,read,table
from run_record import store


def export(source,out):
    doc=read(source/'summary.json')
    for f,sha in doc['outputs'].items():
        if digest(source/f)!=sha:
            raise ValueError('R3 verification drift')
    rows=[]
    for split,result in doc['split'].items():
        for mode,stats in result['modes'].items():
            cells=stats['cells']
            common=dict(split=split,images=result['images'],mode=mode,
                        **{'loss_'+k:x for k,x in stats['mean_image_pair_loss'].items()},
                        loss_improved=stats['final_vs_equal']['decreased'],
                        weight_mean_abs=cells['weight_abs_minus_half']['mean'],
                        weight_p95_abs=cells['weight_abs_minus_half']['p95'],
                        score_mean_abs=cells['score_abs_delta']['mean'])
            for budget,r in stats['top_k'].items():
                rows.append(dict(**common,k=budget,positive_total=r['positive_denominator'],
                       **{'selected_'+k:x for k,x in r['positive'].items()},
                       **{k:r[k] for k in ('exchanged_slots','images_changed',
                                          'final_added_positive','final_removed_positive')}))
    out.mkdir(exist_ok=False)
    table(out/'effects.csv',rows)
    store(out/'source.json',dict(source=str(source),summary=digest(source/'summary.json'),
        raw=doc['outputs'],source_hashes=doc['source'],wall_s=doc['wall_s'],threads=doc['threads'],
        publisher=digest(Path(__file__)),outputs={'effects.csv':digest(out/'effects.csv')}))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('source',type=Path)
    p.add_argument('out',type=Path)
    args=p.parse_args()
    export(args.source,args.out)
