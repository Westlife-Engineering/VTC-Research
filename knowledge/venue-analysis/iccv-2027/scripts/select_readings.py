"""Reconstruct WP2 selection before coding any paper features."""
import hashlib
import json
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'data'
SEED = 'ICCV27-WP2-v1'
# Explicit inclusions requested by the brief or used as a named failure-analysis anchor.
ANCHORS = ('Beyond Text-Visual Attention:', 'Feather the Throttle:')
CVPR_CONTROLS = {'R2-CVPR-36210', 'R2-CVPR-38934', 'R2-CVPR-39497', 'R2-CVPR-39704'}


def read(name):
    return [json.loads(s) for s in (DATA/name).read_text(encoding='utf-8-sig').splitlines()]


def priority(r):
    return hashlib.sha256((SEED+'|'+r['paper_id']).encode()).hexdigest()


def select():
    papers = read('iccv2025-vtc.jsonl')
    upper = [r for r in papers if r['tier'] in {'Highlight','Oral'}]
    posters = [r for r in papers if r['tier']=='Poster']
    strata = defaultdict(list)
    for r in posters:
        strata[r['modality_scope'],r['primary_operator_bucket']].append(r)
    # Hamilton proportional allocation, with reproducible lexical tie-break.
    n = 18
    quota = {key:n*len(g)//len(posters) for key,g in strata.items()}
    rest = sorted(strata,key=lambda k:(-(n*len(strata[k])%len(posters)),k))
    for k in rest[:n-sum(quota.values())]:
        quota[k] += 1
    random_posters = [r for k,g in strata.items() for r in sorted(g,key=priority)[:quota[k]]]
    anchors = [r for r in posters if any(s.lower() in r['title'].lower() for s in ANCHORS)
               and r not in random_posters]
    if any(sum(r['title'].startswith(s) for r in posters)!=1 for s in ANCHORS):
        raise ValueError('Verify the two anchor titles in the proceedings')
    adjacent = read('iccv2025_wp2_adjacent.jsonl')
    cv = [r for r in read('cvpr-high-tiers.jsonl') if r['paper_id'] in CVPR_CONTROLS]
    panels = [('iccv-upper',upper),('iccv-poster-random',random_posters),('poster-anchor',anchors),
              ('iccv-adjacent',adjacent),('cvpr-extension',cv)]
    return [dict(panel=panel, paper_id=r['paper_id'], title=r['title'],tier=r['tier'],
                 stratum=[r.get('modality_scope'),r.get('primary_operator_bucket')],
                 tier_source_url=r['tier_source_url'],pdf_url=r.get('pdf_url') or r['official_url'],
                 **({'pdf_path':r['pdf_path']} if 'pdf_path' in r else {}))
            for panel,group in panels for r in sorted(group,key=lambda x:x['paper_id'])]


if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser()
    p.add_argument('--out',type=Path,required=True)
    args=p.parse_args()
    args.out.write_bytes(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in select()).encode())
