"""Match two official program lists to all 71 narrow CVPR titles in the four-venue slice."""
import argparse
import json
import re
import unicodedata
import os
from pathlib import Path
from urllib.parse import urljoin
import requests
from bs4 import BeautifulSoup

ROOT = Path(__file__).resolve().parents[1]
LOCAL = Path(os.environ.get("MLLM_ROOT", ROOT.parents[3] / "MLLM")) / 'maintenance/research/visual-token-compression-research/data/papers.jsonl'
PROGRAM = 'https://cvpr.thecvf.com/virtual/2026/events/'


def key(s):
    return re.sub(r'[^a-z0-9]', '', unicodedata.normalize('NFKD', s).lower())


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    local = [json.loads(s) for s in LOCAL.read_text(encoding='utf-8-sig').splitlines()]
    mapping = {key(r['title']): r for r in local if r['venue']=='CVPR' and r['primary_operator_bucket'][:2]<'07'}
    matches = {}
    for tier, slug in [('Highlight','Highlights2026'), ('Oral','Oral')]:
        url = PROGRAM + slug
        resp = requests.get(url,timeout=60)
        resp.raise_for_status()
        page = BeautifulSoup(resp.content, 'html.parser')
        titles = {a.get_text(' ',strip=True):urljoin(url,a['href']) for a in page.select('a[href]')
                  if re.search(r'/virtual/2026/(poster|oral)/[0-9]+',a['href'])
                  and len(a.get_text(' ',strip=True))>5 and a.get_text(' ',strip=True)!='View full details'}
        if not titles:
            raise ValueError(f'No program titles at {url}')
        for title,event in titles.items():
            r = mapping.get(key(title))
            if r:
                matches[r['research_id']] = dict(paper_id=r['research_id'],title=r['title'],venue='CVPR',year=2026,
                        tier=tier,official_url=r['official_url'],pdf_path=r['pdf_path'],tier_label=page.h1.get_text(' ',strip=True),
                        tier_source_url=url,event_url=event)
        print(tier,len(titles),'program titles')
    args.out.write_bytes(''.join(json.dumps(r,ensure_ascii=False)+'\n' for _,r in sorted(matches.items())).encode())
    print(len(mapping),'eligible local titles;',len(matches),'upper-tier exact matches')


if __name__=='__main__':
    main()
