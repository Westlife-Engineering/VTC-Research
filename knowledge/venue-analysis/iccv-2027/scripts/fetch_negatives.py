"""Rebuild the public CVF Findings and OpenReview negative control pool."""

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from datetime import date
import gzip
import html
import json
from pathlib import Path
import re
import time
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode, urljoin
from urllib.request import ProxyHandler, Request, build_opener, install_opener, urlopen


CVF = 'https://openaccess.thecvf.com/'
API = 'https://api2.openreview.net/notes/search'
CATALOGS = {
    'iccv2025-findings': ('ICCV2025_workshops/Findings', '/content/ICCV2025W/Findings/html/'),
    'cvpr2026-findings': ('CVPR2026_findings?day=all', '/content/CVPR2026F/'),
}
CVF_PAGE_CORRECTIONS = {
    'Rao_RVLF_A_Reinforcing_Vision-Language_Framework_for_Gloss-Free_Sign_Language_Translation_CVPRF_2026_paper.html':
        'Rao_FVLF_A_Reinforcing_Vision-Language_Framework_for_Gloss-Free_Sign_Language_Translation_CVPRF_2026_paper.html',
}
VENUES = ('ICLR.cc/2025/Conference', 'ICLR.cc/2026/Conference', 'NeurIPS.cc/2025/Conference')
VENUE_STATUSES = {'reject': 'Rejected_Submission', 'withdraw': 'Withdrawn_Submission'}
MATCHES = {
    'handoff_regex': r'token.*(prun|compress|merg|drop|reduc|trim|select|budget|schedul|compact|pool|resampl|spars)|visual token|vision token|(kv|cache).*(compress|evict|prun)|(dynamic|adaptive).*(resolution|patch|crop|zoom|frame)',
    'token-action': r'\btokens?\b.{0,60}\b(?:prun\w*|compress\w*|merg\w*|drop\w*|reduc\w*|trim\w*|select\w*|budget\w*|schedul\w*|compact\w*|pool\w*|resampl\w*|spars\w*|discard\w*|cluster\w*|skipp\w*|filt\w*|cull\w*|thinn\w*|condens\w*|bottleneck\w*|aggregat\w*|consolidat\w*|downsampl\w*)\b',
    'action-token': r'\b(?:prun\w*|compress\w*|merg\w*|drop\w*|reduc\w*|trim\w*|select\w*|compact\w*|pool\w*|resampl\w*|spars\w*|discard\w*|cluster\w*|skipp\w*|filt\w*|condens\w*|aggregat\w*|consolidat\w*|downsampl\w*)\b.{0,50}\btokens?\b',
    'visual-token': r'\b(?:visual|vision|image|video|spatial|spatiotemporal|frame|patch)\s+tokens?\b',
    'cache-action': r'\b(?:kv|key.value|cache)\b.{0,50}\b(?:compress\w*|evict\w*|prun\w*|quantiz\w*|budget\w*|spars\w*)\b',
    'adaptive-input': r'\b(?:dynamic\w*|adaptiv\w*|select\w*|resampl\w*|spars\w*)\b.{0,40}\b(?:resolution\w*|patch\w*|crop\w*|zoom\w*|frame\w*|keyframe\w*)\b',
    'visual-bottleneck': r'\b(?:visual|vision|image|video|multimodal|multi-modal)\b.{0,35}\b(?:bottleneck\w*|compress\w*|resampl\w*|pool\w*|downsampl\w*|aggregat\w*|retriev\w*)\b',
}
VISION = re.compile(r'(?i)(multimodal|multi.modal|vision|visual|image|frame|video|vlm|vla|mllm|llava|internvl|qwen\S*vl|pixtral|minigpt|flamingo|idefics|vqa|llama\S*vision|patch)')
PAPER = re.compile(r'<dt\s+class="ptitle">\s*(?:<br\s*/?>\s*)?<a\s+href="([^"]+)">(.*?)</a>', re.I | re.S)
ABSTRACT = re.compile(r'<div\s+id="abstract"[^>]*>(.*?)</div>', re.I | re.S)
REPLY_TYPES = {'reviews': 'Official_Review', 'meta_reviews': 'Meta_Review', 'decisions': 'Decision', 'withdrawals': 'Withdrawal'}
REPLY_TERMS = 'the this paper method model work results weak strong review decision reject accept withdrawn withdrawal mixed concern quality'.split()


def write_jsonl(path, rows):
    opener = gzip.open if path.suffix == '.gz' else open
    temporary = path.with_name(path.name + '.part')
    with opener(temporary, 'wt', encoding='utf-8', newline='\n') as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, separators=(',', ':')) + '\n')
    temporary.replace(path)


def read_jsonl(path):
    opener = gzip.open if path.suffix == '.gz' else open
    with opener(path, 'rt', encoding='utf-8') as handle:
        return [json.loads(line) for line in handle if line.strip()]


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')


def request(url, *, body=None, op='json'):
    headers = {'Accept': 'application/json' if op == 'json' else 'text/html'}
    if body is not None:
        headers['Content-Type'] = 'application/json'
    for attempt in range(3):
        try:
            with urlopen(Request(url, headers=headers, data=body), timeout=60) as response:
                if op == 'json':
                    return json.load(response)
                return response.read().decode('utf-8')
        except HTTPError as error:
            if error.code in (429, 500, 502, 503, 504) and attempt < 2:
                time.sleep(max(65, int(error.headers.get('Retry-After', '0'))) if error.code == 429 else 2 ** (attempt + 1))
                continue
            raise RuntimeError(f'{error.code} {url}: {error.read(300)!r}') from error
        except (URLError, TimeoutError, ConnectionError):
            if attempt == 2:
                raise
            time.sleep(2 ** (attempt + 1))


def flatten(note):
    return {key: value['value'] for key, value in note.get('content', {}).items() if 'value' in value}


def clean_html(text):
    return ' '.join(html.unescape(re.sub(r'<[^>]+>', ' ', text)).split())


def fetch_cvf_page(item):
    url = item['id']
    filename = url.rsplit('/', 1)[-1]
    page_url = url[:len(url) - len(filename)] + CVF_PAGE_CORRECTIONS.get(filename, filename)
    try:
        page = request(page_url, op='html')
        abstract = ABSTRACT.search(page)
        if not abstract:
            raise ValueError('CVF paper page lacks #abstract')
        item.pop('fetch_error', None)
        item['abstract'] = clean_html(abstract.group(1))
        item['official_url'] = page_url
        pdf = re.search(r'<a\s+href="([^"]+/papers/[^"/]+\.pdf)">\s*pdf\s*</a>', page, re.I)
        item['pdf_url'] = urljoin(CVF, pdf.group(1)) if pdf else page_url.replace('/html/', '/papers/').replace('.html', '.pdf')
    except (RuntimeError, OSError, ValueError) as error:
        item['fetch_error'] = str(error)
    return item


def scrape_findings(name, route, prefix, workers):
    catalog = urljoin(CVF, route)
    listing = request(catalog, op='html')
    links = list(dict.fromkeys((urljoin(CVF, link), clean_html(title)) for link, title in PAPER.findall(listing)))
    if not links:
        raise ValueError(f'No paper titles retrieved from {catalog}')
    seen = set()
    for url, _ in links:
        if url in seen or not url.startswith(urljoin(CVF, prefix)):
            raise ValueError(f'Unexpected or repeated {name} link: {url}')
        seen.add(url)

    def fetch(link_title):
        url, title = link_title
        return fetch_cvf_page({'id': url, 'title': title, 'official_url': url, 'tier_source_url': catalog, 'cohort': name, 'status': 'findings'})

    rows = []
    print(name, 'catalog rows', len(links), flush=True)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for row in pool.map(fetch, links):
            rows.append(row)
            if len(rows) % 100 == 0:
                print(name, f'abstract attempts {len(rows)}/{len(links)}', flush=True)
    return rows


def search(**params):
    return request(API + '?' + urlencode(params, doseq=True))


def collect_venue(venue, status, page_size):
    venueid = f'{venue}/{VENUE_STATUSES[status]}'
    params = dict(venueid=venueid, term=venueid, content='venueid', type='exact', source='forum', count='true', sort='tmdate:asc', limit=page_size)
    seen = {}
    offset = 0
    count = None
    while count is None or offset < count:
        answer = search(**params, offset=offset)
        if count is not None and answer.get('count') != count:
            raise ValueError(f'Public-index count changed during {venueid} pagination')
        count = answer['count']
        batch = answer['notes']
        if not batch and offset != count:
            raise ValueError(f'Early empty page at {offset}/{count}: {venueid}')
        for note in batch:
            note_id = note['id']
            content = flatten(note)
            if note_id in seen or note.get('forum') != note_id or content.get('venueid') != venueid:
                raise ValueError(f'Wrong or duplicate note in {venueid}: {note_id}')
            seen[note_id] = {
                'id': note_id, 'title': content.get('title', ''), 'abstract': content.get('abstract', ''),
                'keywords': content.get('keywords', []), 'venue': venue, 'venue_id': venueid,
                'status': status, 'cohort': venue, 'submission_number': note.get('number'),
                'official_url': f'https://openreview.net/forum?id={note_id}',
                'pdf_url': f'https://openreview.net/pdf?id={note_id}',
                'tier_source_url': API + '?' + urlencode({**params, 'limit': 1}),
                'tmdate': note.get('tmdate'), 'has_public_pdf_field': bool(content.get('pdf')),
            }
        offset += len(batch)
        print(venueid, f'{offset}/{count}', flush=True)
    if len(seen) != count:
        raise ValueError(f'Expected {count} unique notes for {venueid}, got {len(seen)}')
    return list(seen.values())


def match(item):
    fields = {'title': item['title'], 'abstract': item.get('abstract', ''), 'keywords': ' '.join(item.get('keywords', []))}
    hits = [f'{field}:{rule}' for field, value in fields.items() for rule, pattern in MATCHES.items() if re.search(pattern, value, re.I | re.S)]
    return hits


def has_abstract(row):
    return row.get('abstract', '').strip().lower() not in ('', 'none', 'n/a', 'na', 'null', 'tbd', 'abstract')


def source_file(out, cohort, status):
    return out / f'{cohort.split(".cc")[0]}{cohort.split("/")[1] if "/" in cohort else ""}-{status}.jsonl.gz'


def collect(out, subset, page_size, cvf_workers):
    if subset in ('all', 'findings'):
        for name, (route, prefix) in CATALOGS.items():
            snapshot = source_file(out, name, 'findings')
            if snapshot.exists():
                previous = read_jsonl(snapshot)
                if all('fetch_error' not in row for row in previous):
                    continue
                rows = [fetch_cvf_page(row) if 'fetch_error' in row else row for row in previous]
            else:
                rows = scrape_findings(name, route, prefix, cvf_workers)
            write_jsonl(snapshot, rows)
            print(name, len(rows), 'abstract failures', sum('fetch_error' in row for row in rows), flush=True)
    if subset in ('all', 'openreview'):
        for venue in VENUES:
            config = request('https://api2.openreview.net/groups?' + urlencode({'id': venue}))['groups'][0]
            metadata = flatten(config)
            summary = {key: metadata.get(key) for key in ('submission_id', 'rejected_venue_id', 'withdrawn_venue_id', 'desk_rejected_venue_id', 'public_submissions', 'public_withdrawn_submissions', 'public_desk_rejected_submissions', 'review_name', 'meta_review_name', 'decision_name', 'withdrawal_name')}
            write_json(out / f'{venue.split(".cc")[0]}{venue.split("/")[1]}-config.json', summary)
            for status in VENUE_STATUSES:
                if source_file(out, venue, status).exists():
                    continue
                rows = collect_venue(venue, status, page_size)
                write_jsonl(source_file(out, venue, status), rows)
                print(venue, status, len(rows), flush=True)


def source_paths(out):
    for name in CATALOGS:
        yield source_file(out, name, 'findings'), name, 'findings'
    for venue in VENUES:
        for status in VENUE_STATUSES:
            yield source_file(out, venue, status), venue, status


def shortlist(out):
    matches = []
    totals = []
    for path, cohort, status in source_paths(out):
        if not path.exists():
            totals.append({'cohort': cohort, 'status': status, 'retrieval': 'unavailable', 'snapshot': path.name})
            continue
        rows = read_jsonl(path)
        candidates = [row | {'coarse_hits': match(row), 'vision_signal': bool(VISION.search(row['title'] + ' ' + row.get('abstract', '')))} for row in rows]
        hits = [row for row in candidates if row['coarse_hits']]
        matches.extend(hits)
        totals.append({'cohort': cohort, 'status': status, 'retrieval': 'available', 'snapshot': path.name, 'rows': len(rows), 'abstracts': sum(has_abstract(row) for row in rows), 'matches': len(hits), 'handoff_regex_matches': sum(any(hit.endswith(':handoff_regex') for hit in row['coarse_hits']) for row in hits), 'matches_with_broad_vision_signal': sum(row['vision_signal'] for row in hits)})
    write_jsonl(out / 'candidates.jsonl', matches)
    write_json(out / 'coverage.json', totals)


def load_decisions(path):
    decisions = {}
    for row in read_jsonl(path):
        if row['id'] in decisions:
            raise ValueError(f'Duplicate semantic decision: {row["id"]}')
        decisions[row['id']] = row
    return decisions


def reply_search(venue, number, forum, reply_type):
    invitation = f'{venue}/Submission{number}/-/{REPLY_TYPES[reply_type]}'
    terms = ['Reject', 'Accept', 'Decision'] if reply_type == 'decisions' else REPLY_TERMS
    parameters = dict(source='reply', invitation=invitation, terms=terms, type='terms', count='true', limit=100)
    result = search(**parameters)
    notes = result['notes']
    if len(notes) != result['count']:
        raise ValueError(f'Incomplete reply search for {forum}/{reply_type}')
    return [{
        'id': note['id'], 'forum': note['forum'], 'invitation': invitation,
        'url': f'https://openreview.net/forum?id={forum}&noteId={note["id"]}',
        'reply_to': note.get('replyto'), 'content': flatten(note), 'tmdate': note.get('tmdate'),
    } for note in notes if note.get('forum') == forum]


def collect_replies(out, ids):
    candidates = {row['id']: row for row in read_jsonl(out / 'candidates.jsonl')}
    decisions = load_decisions(out / 'decisions.jsonl')
    cache = out / 'replies.jsonl'
    existing = {row['id']: row for row in read_jsonl(cache)} if cache.exists() else {}
    for paper_id, decision in decisions.items():
        if not decision.get('sampled') or paper_id.startswith('https://') or (ids and paper_id not in ids):
            continue
        row = candidates[paper_id]
        record = existing.get(paper_id, {'id': paper_id, 'lookup': 'public-index keyword union by exact forum invitation'})
        for role in ('reviews', 'meta_reviews', 'decisions', 'withdrawals'):
            if role in record or (role == 'withdrawals' and row['status'] != 'withdraw'):
                continue
            record[role] = reply_search(row['venue'], row['submission_number'], paper_id, role)
            time.sleep(3.1)
            existing[paper_id] = record
            write_jsonl(cache, existing.values())
        print(paper_id, {role: len(record.get(role, [])) for role in REPLY_TYPES}, flush=True)


def build_pool(out):
    candidates = {row['id']: row for row in read_jsonl(out / 'candidates.jsonl')}
    decisions = load_decisions(out / 'decisions.jsonl')
    replies = out / 'replies.jsonl'
    replies_by_id = {row['id']: row for row in read_jsonl(replies)} if replies.exists() else {}
    selected = []
    tallies = Counter()
    for paper_id, decision in decisions.items():
        row = candidates[paper_id]
        tallies[row['cohort'], row['status'], decision['relevance']] += 1
        if decision['relevance'] != 'strict_vtc' and not (row['status'] == 'findings' and decision['relevance'] == 'adjacent'):
            continue
        evidence = replies_by_id.get(paper_id, {}) if decision.get('sampled') else {}
        row = row | {key: value for key, value in decision.items() if key != 'id'} | evidence
        row['track'] = 'cvf_findings' if row['status'] == 'findings' else 'openreview_public'
        row['forum_id'] = None if row['status'] == 'findings' else paper_id
        row['publication_label'] = {'iccv2025-findings': 'ICCV 2025 Findings Workshop Proceedings', 'cvpr2026-findings': 'CVPR 2026 Findings'}.get(row['cohort'])
        row['reply_coverage'] = 'public-index-visible-lower-bound' if evidence else ('pending' if row['track'] == 'openreview_public' and row['sampled'] else 'not-requested')
        row['reading_status'] = 'screened'
        row['evidence_grade'] = 'abstract-only'
        row['deep_metrics'] = 'not-inspected'
        row['access_date'] = date.today().isoformat()
        selected.append(row)
    write_jsonl(out / 'negatives_pool.jsonl', selected)
    write_json(out / 'decision-summary.json', [{'cohort': key[0], 'status': key[1], 'relevance': key[2], 'count': count} for key, count in sorted(tallies.items())])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('collect', 'shortlist', 'replies', 'build'))
    parser.add_argument('--out', type=Path, default=Path(__file__).parent)
    parser.add_argument('--subset', choices=('all', 'findings', 'openreview'), default='all')
    parser.add_argument('--page-size', type=int, default=1000, choices=range(1, 1001), metavar='1..1000')
    parser.add_argument('--cvf-workers', type=int, default=5)
    parser.add_argument('--direct', action='store_true', help='Use an authorized direct connection when the configured OS proxy has a transport error.')
    parser.add_argument('--id', action='append', default=[])
    args = parser.parse_args()
    if args.direct:
        install_opener(build_opener(ProxyHandler({})))
    args.out.mkdir(parents=True, exist_ok=True)
    if args.action == 'collect':
        collect(args.out, args.subset, args.page_size, args.cvf_workers)
    elif args.action == 'shortlist':
        shortlist(args.out)
    elif args.action == 'replies':
        collect_replies(args.out, set(args.id))
    else:
        build_pool(args.out)


if __name__ == '__main__':
    main()
