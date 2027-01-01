"""Extract paired routing summaries and deterministic counterexamples, leaving raw predictions off Git."""
import argparse
from pathlib import Path
import shutil
from xml.etree import ElementTree as ET

from publish import digest, read, table
from run_record import store


def export(source, bridge, dest):
    raw=source/'routing-mechanism.json'
    data=read(raw)
    replay=read(bridge)
    if data['split']!='dev1' or data['support_seed']!=42 or data['reorder'] or not replay['exact_b3_match']:
        raise ValueError('requires original exact-replay dev1 condition')
    route=replay['routing']
    if digest(Path(route['path']))!=route['sha256'] or data['missing_default_contrasts']:
        raise ValueError('unverified mechanism data')
    dest.mkdir(exist_ok=False,parents=True)
    cases=[]
    summaries=[]
    for pair in data['contrasts']:
        for name,r in pair['strata'].items():
            visible=name.startswith('visible')
            row=dict(base=pair['base'],other=pair['other'],k=pair['k'],stratum=name,
                     boundary_delta=r['boundary_slots_delta'],cells_exchanged=r['exchanged_cells'],
                     mean_jaccard=r['mean_jaccard'],added_positive=r.get('entered_positive'),
                     removed_positive=r.get('dropped_positive'),pixel_delta=r.get('pixel_coverage_delta'))
            for change,events in r['answer_events'].items():
                row[change]=events['n']
                for event in ('added','removed'):
                    row[f'{change}_alarm_{event}']=events.get('alarm',{}).get(event)
                for field in ('vis','type','loc','joint'):
                    for measure in ('rescued','lost','both_covered_still_wrong'):
                        row[f'{change}_{field}_{measure}']=events.get(field,{}).get(measure) if visible else None
            summaries.append(row)
        for item in pair['examples'].values():
            choice=item['example']
            if 'figure' not in choice:
                continue
            source_svg=source/choice['figure']
            groups=ET.parse(source_svg).findall('.//{http://www.w3.org/2000/svg}g[@data-arm]')
            if [g.get('data-arm') for g in groups]!=[choice['base'],choice['other']] or not all(
                    g.get('data-group')==choice['group_id'] for g in groups):
                raise ValueError('illustration source drift')
            shutil.copyfile(source_svg,dest/choice['figure'])
            cases.append(dict(matching_rule_in_pair=item['n'],**choice))
    table(dest/'exchanged.csv',summaries)
    store(dest/'examples.json',sorted(cases,key=lambda x:x['figure']))
    store(dest/'nearest.json',{k:route[k] for k in ('objects','r3_weights','all_grid','means','top_k')})
    store(dest/'source.json',dict(source=str(raw),source_sha256=digest(raw),replay=str(bridge),replay_sha256=digest(bridge),
        run_ids=sorted({Path(s['path']).parents[1].name for s in data['quality_sources']}|
                       {Path(route['path']).parents[2].name}),
        code=digest(Path(__file__)),outputs={f.name:digest(f) for f in sorted(dest.iterdir())}))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    for key in ('source','bridge','dest'):
        p.add_argument(key,type=Path)
    args=p.parse_args()
    export(**vars(args))
