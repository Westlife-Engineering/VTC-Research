from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from datetime import date
from difflib import SequenceMatcher
from hashlib import sha256
import json
from html import unescape
from pathlib import Path
import re
import unicodedata
from urllib.parse import urlencode, urljoin
from urllib.request import Request, urlopen
from urllib.error import HTTPError, URLError
import xml.etree.ElementTree as ET
import time

from bs4 import BeautifulSoup

CVF = 'https://openaccess.thecvf.com/ICCV2025?day=all'
VENUE = 'https://iccv.thecvf.com'
ACCEPTED = VENUE + '/Conferences/2025/AcceptedPapers'
VIRTUAL = VENUE + '/static/virtual/data/iccv-2025-orals-posters.json'
ORALS = VENUE + '/virtual/2025/calendar?filter_events=Oral'
PROGRAM = 'https://media.eventhosts.cc/Conferences/ICCV2025/iccv25_main_program.pdf'
ARXIV = 'https://export.arxiv.org/api/query?'
SOURCES = {'cvf_all.html': CVF, 'conference.html': ACCEPTED, 'virtual_papers.json': VIRTUAL, 'orals.html': ORALS}
# The core expression follows the handoff. Sentence boundaries prevent incidental
# co-occurrence across unrelated sentences. Additional guards cover systematic
# synonyms and model-bearing titles with an efficiency or visual-budget signal.
HANDOFF = re.compile(r'token.*(prun|compress|merg|drop|reduc|trim|select|budget|schedul|compact|pool|resampl|spars)|visual token|vision token|(kv|cache).*(compress|evict|prun)|(dynamic|adaptive).*(resolution|patch|crop|zoom|frame)', re.I)
TOKEN = re.compile(r'token[^.!?]*?(?:prun|compress|merg|drop|reduc|trim|select|budget|schedul|compact|pool|resampl|spars|condens|cluster|redundan|efficien)|\b(?:visual|vision)\s+token|\b(?:kv|cache)[^.!?]*?(?:compress|evict|prun)|\b(?:dynamic|adaptive)[^.!?]*?(?:resolution|patch|crop|zoom|frame)|\b(?:prun\w*|compress\w*|merg\w*|compact|trim\w*|pool\w*|condens\w*|resampl\w*)\b[^.!?]{0,48}\btokens?\b', re.I)
MODEL = re.compile(r'\b(?:[lv]?mllms?|lvlms?|vlms?|video[ -]llms?|llava\w*|qwen2(?:\.5)?[- ]?vl|(?:large\s+)?(?:multi[ -]?modal|video(?:-language)?|vision[ -]*(?:and[ -]*)?language|visual[ -]*(?:and[ -]*)?language)\s+(?:large\s+)?(?:models?|llms?|language models?|language assistants?))\b', re.I)
VISUAL_BUDGET = re.compile(r'\b(?:efficien\w*|accelerat\w*|computation\w*|lightweight|memory\s+bank|recurrent\s+memory|memory\s+bridg\w*|redundan\w*|compact\w*|compress\w*|tokeniz\w*|context\s+length|long[- ]context|long\s+(?:streaming\s+)?video|frame\s+sampl\w*|frame\s+select\w*|high[- ]resolution|multi[- ](?:crop|scale)|visual\s+(?:encoder|representation|features)|video\s+representation|focus|zoom|foveat\w*|glimpse|adaptive\s+view\w*)\b', re.I)
TOP_SCOPE = re.compile(r'\b(?:visual\s+(?:representation|encoder|reasoning|understanding)|multimodal|multi-modal|vision-language|video-language|visual token|native multimodal|language models?)\b', re.I)
PENDING = 'not-inspected'
# Proceedings title to official virtual sourceid. Confirmed against ordered author
# rosters and the corresponding method/abstract; program and virtual share titles.
TITLE_ALIASES = {
    'SynCity: Training-Free Generation of 3D Worlds': 12631,
    'Purge-Gate: Backpropagation-Free Test-Time Adaptation for Point Clouds Classification via Token purging': 12882,
    'AlignGuard: Scalable Safety Alignment for Text-to-Image Generation': 9810,
}


def tidy(value):
    return ' '.join((value or '').split())


def display_key(value):
    return ''.join(c for c in unicodedata.normalize('NFKD', unescape(unescape(value))).casefold() if c.isalnum())


def author_keys(name):
    parts = [tidy(part) for part in name.split(',')]
    return {display_key(name), display_key(' '.join(parts[::-1]))}


def fetch(url, path, offline, retries=2):
    if path.exists():
        return path.read_bytes()
    if offline:
        raise FileNotFoundError(path)
    for attempt in range(retries + 1):
        try:
            request = Request(url, headers={'User-Agent': 'VTC-Research-Venue-Audit/1.0 (public bibliographic metadata)'})
            with urlopen(request, timeout=22) as response:
                body = response.read()
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(body)
            return body
        except (HTTPError, URLError, TimeoutError) as error:
            if attempt == retries or isinstance(error, HTTPError) and error.code == 404:
                raise
            time.sleep(2 ** attempt)


def soup(body):
    return BeautifulSoup(body, 'lxml')


def jread(path):
    with path.open(encoding='utf-8-sig') as handle:
        return json.load(handle)


def jwrite(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')


def jlread(path):
    return [json.loads(line) for line in path.read_text(encoding='utf-8-sig').splitlines() if line]


def jlwrite(path, rows):
    with path.open('w', encoding='utf-8', newline='\n') as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + '\n')


def tag_matches(title, abstract):
    tags = []
    if HANDOFF.search(title) or HANDOFF.search(abstract):
        tags.append('handoff_regex')
    if TOKEN.search(title):
        tags.append('title-token-pattern')
    if TOKEN.search(abstract):
        tags.append('abstract-token-pattern')
    if MODEL.search(f'{title}\n{abstract}') and VISUAL_BUDGET.search(f'{title}\n{abstract}'):
        tags.append('model-and-visual-budget')
    return tags


def load_official(cache, offline):
    raw = {name: fetch(url, cache / name, offline) for name, url in SOURCES.items()}
    cvf = []
    for row in soup(raw['cvf_all.html']).select('dt.ptitle'):
        paper = row.find('a')
        detail = row.find_next_sibling('dd')
        authors = [item['value'] for item in detail.select('input[name=query_author]')]
        pdf = detail.find_next_sibling('dd').find('a', string='pdf')
        cvf.append({'title': tidy(paper.get_text()), 'authors': authors,
                    'official_url': urljoin(CVF, paper['href']), 'pdf_url': urljoin(CVF, pdf['href'])})

    accepted = {}
    duplicates_accepted = []
    for row in soup(raw['conference.html']).select('tr'):
        title = row.select_one('td strong')
        if title is None:
            continue
        title = tidy(title.get_text())
        key = display_key(title)
        if key in accepted:
            duplicates_accepted.append(title)
        accepted[key] = {'title': title, 'highlight': row.select_one('img[title=Highlight]') is not None,
                         'poster_schedule': tidy(row.select_one('.elc-where').get_text(' '))}

    oracle = json.loads(raw['virtual_papers.json'])
    schedules = {}
    for session in soup(raw['orals.html']).select('div.oral.pad'):
        source = session.select_one('div.sessiontitle a')
        for item in session.select('div.content.oral'):
            title = tidy(re.sub(r'^\[\d+:\d+\]', '', tidy(item.get_text())))
            schedules[display_key(title)] = (urljoin(VENUE, source['href']), tidy(item.get_text()))

    presentations = defaultdict(list)
    for item in oracle['results']:
        presentations[item['sourceid']].append(item)
    poster_by_title = defaultdict(list)
    for group in presentations.values():
        posters = [x for x in group if x['eventtype'] == 'Poster']
        if len(posters) != 1 or len({x['decision'] for x in group}) != 1:
            raise ValueError(f'Virtual table inconsistent at sourceid={group[0]["sourceid"]}')
        poster_by_title[display_key(posters[0]['name'])].append(group)

    # Resolve text drift only when a single virtual title is essentially the same
    # and its first author independently matches the proceedings first author.
    def same_first_author(paper, group):
        return bool(paper['authors'] and group[0]['authors'] and author_keys(paper['authors'][0]) & author_keys(group[0]['authors'][0]['fullname']))

    unmatched = []
    explicit_alias_matches = []
    alias_matches = []
    used_source_ids = set()
    for paper in cvf:
        normalized = display_key(paper['title'])
        by_title = poster_by_title.get(normalized, [])
        groups = by_title if len(by_title) == 1 else [group for group in by_title if same_first_author(paper, group)]
        match_rule = ('normalized-title-and-first-author' if len(groups) == 1 and same_first_author(paper, groups[0])
                      else 'unique-normalized-title')
        if len(groups) != 1:
            first_author_groups = [group for values in poster_by_title.values() for group in values if same_first_author(paper, group) or
                                   (group[0]['authors'] and display_key(' '.join(paper['authors'][0].split()[::-1]))
                                    in author_keys(group[0]['authors'][0]['fullname']))]
            groups = [group for group in first_author_groups
                      if SequenceMatcher(None, normalized, display_key(group[0]['name'])).ratio() >= .90]
            match_rule = 'high-title-similarity-and-first-author'
            if len(groups) == 1:
                alias_matches.append({'cvf_title': paper['title'], 'virtual_title': groups[0][0]['name'], 'first_author': paper['authors'][0]})
        if len(groups) != 1 and paper['title'] in TITLE_ALIASES:
            explicit = presentations[TITLE_ALIASES[paper['title']]]
            if not same_first_author(paper, explicit):
                raise ValueError(f'First author drift in curated title crosswalk: {paper["title"]}')
            groups = [explicit]
            match_rule = 'curated-title-crosswalk'
            explicit_alias_matches.append({'cvf_title': paper['title'], 'virtual_title': explicit[0]['name'],
                                           'first_author': paper['authors'][0], 'sourceid': explicit[0]['sourceid'],
                                           'official_url': paper['official_url'],
                                           'virtual_authors': [a['fullname'] for a in explicit[0]['authors']],
                                           'proceedings_authors': paper['authors'],
                                           'virtual_url': urljoin(VENUE, explicit[0]['virtualsite_url'])})
        if len(groups) != 1:
            unmatched.append({'title': paper['title'], 'first_author': paper['authors'][0],
                              'exact_title_matches': [g[0]['authors'][0]['fullname'] if g[0]['authors'] else None for g in by_title]})
            paper.update({'tier': 'unverified', 'tier_source_url': None, 'abstract': '', 'sourceid': None})
            continue
        group = groups[0]
        poster = next(item for item in group if item['eventtype'] == 'Poster')
        oral = next((item for item in group if item['eventtype'] == 'Oral'), None)
        if poster['sourceid'] in used_source_ids:
            raise ValueError(f'Duplicate proceedings association for sourceid={poster["sourceid"]}')
        used_source_ids.add(poster['sourceid'])
        virtual_title_key = display_key(poster['name'])
        schedule_url, schedule_text = schedules.get(virtual_title_key, (None, None))
        acc = accepted.get(virtual_title_key, {})
        tier = poster['decision'].capitalize()
        metadata = {'sourceid': poster['sourceid'], 'virtual_title': poster['name'],
                    'virtual_first_author': poster['authors'][0]['fullname'], 'match_rule': match_rule,
                    'official_json_url': VIRTUAL, 'decision': poster['decision'], 'poster_event_id': poster['id'],
                    'poster_event_url': urljoin(VENUE, poster['virtualsite_url']), 'poster_session': poster['session'],
                    'poster_position': poster['poster_position'], 'accepted_papers_url': ACCEPTED,
                    'accepted_papers_highlight_badge': acc.get('highlight'), 'schedule_match': schedule_text}
        if oral:
            metadata.update({'oral_event_id': oral['id'], 'oral_event_url': urljoin(VENUE, oral['virtualsite_url']),
                             'oral_session': oral['session'], 'oral_session_url': schedule_url})
        paper.update({'sourceid': poster['sourceid'], 'tier': tier,
                      'tier_source_url': (schedule_url or urljoin(VENUE, oral['virtualsite_url'])) if oral else ACCEPTED,
                      'tier_evidence': metadata, 'abstract': tidy(poster['abstract'])})

    stats = {'official_chairs_reported_accepted': 2701, 'official_chairs_reported_oral': 64,
             'official_chairs_reported_highlight': 263, 'official_chairs_source_url': PROGRAM + '#page=2',
             'cvf_proceedings_rows': len(cvf), 'cvf_distinct_urls': len({x['official_url'] for x in cvf}),
             'virtual_presentation_rows': len(oracle['results']), 'virtual_distinct_papers': len(presentations),
             'virtual_abstract_presentations': sum(bool(tidy(x.get('abstract'))) for x in oracle['results']),
             'official_accepted_title_rows': len(accepted) + len(duplicates_accepted),
             'official_accepted_highlight_badges': sum(row['highlight'] for row in accepted.values()),
             'accepted_duplicate_titles': duplicates_accepted, 'tier_counts': dict(Counter(paper['tier'] for paper in cvf)),
             'title_alias_matches': alias_matches, 'curated_title_crosswalk': explicit_alias_matches,
             'cvf_virtual_join_pre_crosswalk': len(cvf) - len(unmatched) - len(explicit_alias_matches),
             'unmatched_cvf': unmatched,
             'unmatched_virtual_posters': [{'sourceid': k, 'title': v[0]['name'], 'first_author': v[0]['authors'][0]['fullname'] if v[0]['authors'] else None}
                                           for k, v in presentations.items() if k not in used_source_ids],
             'calendar_distinct_oral_titles': len(schedules),
             'matched_oral_calendar': sum(bool(p.get('tier_evidence', {}).get('oral_session_url')) for p in cvf),
             'cvf_abstracts': sum(bool(x['abstract']) for x in cvf),
             'sources': {name: {'url': SOURCES[name], 'sha256': sha256(body).hexdigest()}
                         for name, body in raw.items()}}
    return cvf, stats


def classify_candidates(papers):
    for paper in papers:
        flags = tag_matches(paper['title'], paper['abstract'])
        if flags:
            paper['screen_matches'] = flags
        if paper['tier'] in {'Oral', 'Highlight'} and TOP_SCOPE.search(paper['title']):
            paper['top_title_scope'] = True
    return (sorted((x for x in papers if x.get('screen_matches')), key=lambda x: x['title'].casefold()),
            sorted((x for x in papers if x['tier'] in {'Oral', 'Highlight'}), key=lambda x: x['title'].casefold()))


def scan(args):
    papers, stats = load_official(args.cache, args.offline)
    candidates, top = classify_candidates(papers)
    stats['wide_raw_candidates'] = len(candidates)
    stats['handoff_regex_candidates'] = sum('handoff_regex' in x['screen_matches'] for x in candidates)
    stats['handoff_only_candidates'] = sum(x['screen_matches'] == ['handoff_regex'] for x in candidates)
    stats['wide_title_matches'] = sum('title-token-pattern' in x['screen_matches'] for x in candidates)
    stats['wide_candidates_excluding_title_token_match'] = len(candidates) - stats['wide_title_matches']
    stats['handoff_regex_title_matches'] = sum(bool(HANDOFF.search(x['title'])) for x in candidates)
    stats['handoff_regex_abstract_matches'] = sum(bool(HANDOFF.search(x['abstract'])) for x in candidates)
    stats['candidate_tier_counts'] = dict(Counter(paper['tier'] for paper in candidates))
    stats['upper_tier_rows'] = len(top)
    args.out.mkdir(parents=True, exist_ok=True)
    jwrite(args.out / 'funnel.json', stats)
    jlwrite(args.out / 'candidates.jsonl', candidates)
    jlwrite(args.out / 'official-top-all.jsonl', top)
    jlwrite(args.out / 'conference-index.jsonl', [{k: v for k, v in p.items() if k != 'abstract'} for p in papers])
    print(json.dumps({k: v for k, v in stats.items() if k not in {'sources', 'title_alias_matches', 'curated_title_crosswalk'}}, ensure_ascii=False))


def main():
    parser = argparse.ArgumentParser(description='Rebuild ICCV 2025 literature-screening outputs from public official metadata.')
    parser.add_argument('stage', choices=['scan', 'arxiv', 'build'])
    parser.add_argument('--cache', type=Path, default=Path('tmp/iccv'))
    parser.add_argument('--out', type=Path, default=Path('tmp/iccv'))
    parser.add_argument('--decisions', type=Path, default=Path('data/iccv2025-screen-decisions.jsonl'))
    parser.add_argument('--arxiv-seeds', type=Path)
    parser.add_argument('--offline', action='store_true')
    parser.add_argument('--arxiv-delay', type=float, default=3.0)
    args = parser.parse_args()
    {'scan': scan, 'arxiv': arxiv, 'build': build}[args.stage](args)


ARXIV_NS = {'atom': 'http://www.w3.org/2005/Atom', 'open': 'http://a9.com/-/spec/opensearch/1.1/'}
ARXIV_ID = re.compile(r'(\d{4}\.\d{4,5})(?:v\d+)?$')
ARXIV_FIELDS = ('arxiv_id', 'arxiv_v1_date', 'arxiv_match_status', 'arxiv_source_url', 'arxiv_evidence')


def arxiv_atom(body):
    document = ET.fromstring(body)
    entries = []
    for entry in document.findall('atom:entry', ARXIV_NS):
        link = entry.findtext('atom:id', namespaces=ARXIV_NS)
        identifier = ARXIV_ID.search(link or '')
        if not identifier:
            continue
        entries.append({'id': identifier.group(1), 'api_id': link,
                        'title': tidy(entry.findtext('atom:title', namespaces=ARXIV_NS)),
                        'author': tidy(entry.findtext('atom:author/atom:name', namespaces=ARXIV_NS)),
                        'published': entry.findtext('atom:published', namespaces=ARXIV_NS)})
    if not entries and document.find('open:totalResults', ARXIV_NS) is None:
        raise ValueError('arXiv Atom response does not identify a result set')
    return entries


def arxiv_abs(body, identifier):
    page = soup(body)
    title = page.select_one('meta[name=citation_title]')['content']
    author = page.select_one('meta[name=citation_author]')['content']
    history = page.select_one('.submission-history')
    if history is None:
        raise ValueError('Official abstract page lacks submission history')
    first = re.search(r'\[v1\]\s*(\w{3},\s+\d{1,2}\s+\w{3}\s+\d{4}\s+\d{2}:\d{2}:\d{2})', history.get_text(' '))
    if not first:
        raise ValueError('Could not locate a version-one timestamp in official abstract page submission history')
    from datetime import datetime
    timestamp = datetime.strptime(first[1], '%a, %d %b %Y %H:%M:%S').isoformat() + 'Z'
    return {'id': identifier, 'title': title, 'author': author, 'published': timestamp}


def matching_arxiv(paper, record, seed):
    titles = [paper['title']]
    if seed:
        if seed.get('observed_title'):
            titles.append(seed['observed_title'])
        if not seed.get('same_paper_basis'):
            raise ValueError(f'An arXiv seed for {paper["title"]} requires identity evidence')
    return (display_key(record['title']) in {display_key(t) for t in titles}
            and bool(author_keys(paper['authors'][0]) & author_keys(record['author'])))


def arxiv(args):
    papers, _ = load_official(args.cache, args.offline)
    papers = {paper['sourceid']: paper for paper in papers}
    chosen = [papers[row['sourceid']] for row in jlread(args.decisions) if row['decision'] == 'include']
    seeds = {row['sourceid']: row for row in jlread(args.arxiv_seeds)} if args.arxiv_seeds else {}
    api_cache = args.cache / 'arxiv'
    ars = {}
    last_request = 0.0

    def get(url, name):
        nonlocal last_request
        path = api_cache / name
        if not path.exists() and not args.offline:
            time.sleep(max(0.0, args.arxiv_delay - (time.monotonic() - last_request)))
            last_request = time.monotonic()
        return fetch(url, path, args.offline, retries=0)

    def atom_lookup(parameters):
        query = urlencode(parameters)
        return arxiv_atom(get(ARXIV + query, sha256(query.encode()).hexdigest()[:24] + '.xml'))

    def write_match(paper, record, method, seed=None):
        published = record['published']
        date.fromisoformat(published[:10])
        ars[paper['sourceid']] = {'sourceid': paper['sourceid'], 'arxiv_id': record['id'],
                                  'arxiv_v1_date': published[:10],
                                  'arxiv_match_status': 'matched',
                                  'arxiv_source_url': f'https://arxiv.org/abs/{record["id"]}v1',
                                  'arxiv_evidence': {'method': method, 'official_title': record['title'],
                                                     'first_author': record['author'],
                                                     'v1_timestamp_utc': published,
                                                     'title_alias_basis': seed.get('same_paper_basis') if seed else None}}

    expected_errors = (HTTPError, URLError, TimeoutError, FileNotFoundError, KeyError, ValueError, ET.ParseError)
    for seed_id, seed in seeds.items():
        if seed_id not in {p['sourceid'] for p in chosen}:
            raise ValueError(f'arXiv seed supplied for a paper outside the included pool: {seed_id}')
        paper = papers[seed_id]
        identifier = seed['arxiv_id']
        try:
            detail = arxiv_abs(get(f'https://arxiv.org/abs/{identifier}v1', f'{identifier}v1.html'), identifier)
            if matching_arxiv(paper, detail, seed):
                write_match(paper, detail, 'official-abstract-v1-submission-history', seed)
        except expected_errors as error:
            print(f'arXiv seed {seed_id} {identifier}: {error}', flush=True)

    remaining = [paper for paper in chosen if paper['sourceid'] not in ars]
    for start in range(0, len(remaining), 5):
        batch = remaining[start:start + 5]
        terms = []
        for paper in batch:
            for title in {paper['title'], paper['tier_evidence']['virtual_title']}:
                terms.append(f'ti:"{title.replace(chr(34), "")}"')
        parameters = {'search_query': ' OR '.join(sorted(set(terms))), 'max_results': 60}
        try:
            matches = atom_lookup(parameters)
        except expected_errors as error:
            for paper in batch:
                ars[paper['sourceid']] = {'sourceid': paper['sourceid'], 'arxiv_match_status': 'official-api-unavailable',
                                          'arxiv_evidence': {'error': str(error), 'query': parameters['search_query']}}
            continue
        for paper in batch:
            aliases = None
            virtual_title = paper['tier_evidence']['virtual_title']
            if display_key(paper['title']) != display_key(virtual_title):
                aliases = {'observed_title': virtual_title, 'same_paper_basis': 'Cross-identified official ICCV virtual-record title.'}
            eligible = [r for r in matches if matching_arxiv(paper, r, aliases)]
            if len(eligible) == 1:
                write_match(paper, eligible[0], 'official-atom-published', aliases)
                continue
            ars[paper['sourceid']] = {'sourceid': paper['sourceid'],
                                      'arxiv_match_status': 'ambiguous-exact-title-and-first-author' if eligible else 'no-exact-title-and-first-author-match',
                                      'arxiv_evidence': {'query': parameters['search_query'], 'api_total_returned': len(matches),
                                                         'same_title_different_first_author': [r for r in matches if display_key(r['title']) == display_key(paper['title'])]}}
        print(f'arXiv queried {min(start + 5,len(remaining))}/{len(remaining)} remaining papers', flush=True)
    args.out.mkdir(parents=True, exist_ok=True)
    jlwrite(args.out / 'arxiv-matches.jsonl', [ars[key] for key in sorted(ars)])
    print(dict(Counter(row['arxiv_match_status'] for row in ars.values())), flush=True)


def public_row(paper, decision, arxiv_result, expanded=False):
    return {'paper_id': f"ICCV25-{'ADJ-' if expanded else ''}{paper['sourceid']:05d}",
            'title': paper['title'], 'first_author': paper['authors'][0], 'venue': 'ICCV', 'year': 2025,
            'tier': paper['tier'], 'tier_source_url': paper['tier_source_url'], 'official_url': paper['official_url'],
            'pdf_url': paper['pdf_url'], 'conference_sourceid': paper['sourceid'], 'tier_evidence': paper.get('tier_evidence'),
            **{key: arxiv_result.get(key) for key in ARXIV_FIELDS},
            'reading_status': decision.get('reading_status', 'screened'),
            'primary_operator_bucket': decision.get('primary_operator_bucket', PENDING),
            'compression_location': decision.get('compression_location', PENDING),
            'contribution_role': decision.get('contribution_role', PENDING),
            'training_requirement': decision.get('training_requirement', PENDING),
            'modality_scope': decision.get('modality_scope', PENDING),
            'vision_structure_explicit': PENDING, 'vision_structure_detail': PENDING,
            'theory_level': PENDING, 'has_counterintuitive_diagnosis': PENDING,
            'module_count_bucket': PENDING, 'teaser_fig1_type': PENDING, 'has_visual_qualitative_evidence': PENDING,
            'backbones': decision.get('backbones', []), 'backbone_generation': PENDING,
            'task_coverage': decision.get('task_coverage', []),
            'hardware_accounting_level': PENDING, 'flash_attn_compatible_reported': PENDING,
            'evidence_locators': decision.get('evidence_locators', ['ICCV official virtual proceedings metadata, Abstract']),
            'evidence_grade': decision.get('evidence_grade', 'abstract-only'),
            'screening_rationale': decision['reason']}


def build(args):
    papers, stats = load_official(args.cache, args.offline)
    candidates, top = classify_candidates(papers)
    indexed = {paper['sourceid']: paper for paper in papers}
    rows = jlread(args.decisions)
    decisions = {row['sourceid']: row for row in rows}
    if len(rows) != len(decisions):
        raise ValueError('Duplicate sourceid in screen decisions')
    expected = {paper['sourceid'] for paper in candidates}
    top_ids = {paper['sourceid'] for paper in top}
    missing = expected - decisions.keys()
    unexpected = decisions.keys() - expected - top_ids
    if missing or unexpected:
        raise ValueError(f'Screening decisions need review: missing {sorted(missing)}, unexpected {sorted(unexpected)}')
    if len(indexed) != len(papers) or None in indexed:
        raise ValueError('Cannot build a locked pool before every proceedings row has an official identity')
    if any(d['title'] != indexed[key]['title'] for key, d in decisions.items()):
        raise ValueError('Title drift between official index and decision table')
    arxiv_path = args.out / 'arxiv-matches.jsonl'
    dates = {row['sourceid']: row for row in jlread(arxiv_path)} if arxiv_path.is_file() else {}
    focus = [public_row(indexed[key], d, dates.get(key, {'arxiv_match_status': 'not-queried'}))
             for key, d in decisions.items() if d['decision'] == 'include']
    expansion = [public_row(indexed[key], d, {'arxiv_match_status': 'outside-wp4'}, expanded=True)
                 for key, d in decisions.items() if d['decision'] == 'adjacent-upper-tier']
    if any(row['tier'] not in {'Oral', 'Highlight'} for row in expansion):
        raise ValueError('Expansion includes non-top-tier paper')
    args.out.mkdir(parents=True, exist_ok=True)
    jlwrite(args.out / 'iccv2025_slice.jsonl', sorted(focus, key=lambda r: r['paper_id']))
    jlwrite(args.out / 'iccv2025_wp2_adjacent.jsonl', sorted(expansion, key=lambda r: r['paper_id']))
    jlwrite(args.out / 'iccv2025_tier_evidence.jsonl', [
        {'paper_id': row['paper_id'], 'title': row['title'], 'tier': row['tier'], 'tier_source_url': row['tier_source_url'],
         'official_url': row['official_url'], **row['tier_evidence']} for row in sorted(focus + expansion, key=lambda r: r['paper_id'])])
    summary = {'decision_counts': dict(Counter(d['decision'] for d in decisions.values())),
               'wide_raw_candidates': len(candidates), 'proceedings_denominator': len(papers),
               'included_tier_counts': dict(Counter(row['tier'] for row in focus)),
               'included_operator_counts': dict(Counter(row['primary_operator_bucket'] for row in focus)),
               'included_arxiv_status_counts': dict(Counter(row['arxiv_match_status'] for row in focus)),
               'adjacent_tier_counts': dict(Counter(row['tier'] for row in expansion)),
               'candidate_coverage': len(expected), 'extra_top_screened': len(decisions.keys() - expected)}
    jwrite(args.out / 'iccv2025_pool_summary.json', summary)
    print(json.dumps(summary, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()
