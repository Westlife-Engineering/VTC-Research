"""CPU-only source-image integrity audit. No masks, model outputs or upstream Runs."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
import csv
from functools import lru_cache
from hashlib import sha256
import io
from itertools import combinations
import json
import os
from pathlib import Path
import re
import sys

import numpy as np
from PIL import Image
from scipy.fft import dctn

ROOT = Path.home() / 'vtc-assets/datasets/industrial'
DBS = ('MVTec-AD', 'MVTec-AD-2', 'VisA', 'KSDD2')
EXPECTED = dict(zip(DBS, (5354, 8004, 10821, 3336)))
CANDLE = tuple('VisA/candle/Data/Images/Anomaly/%03d.JPG' % i for i in (15, 16))
BILINEAR = Image.Resampling.BILINEAR


def digest(data):
    return sha256(data).hexdigest()


def filehash(path):
    h = sha256()
    with path.open('rb') as handle:
        for block in iter(lambda: handle.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def save(path, obj):
    path.write_text(json.dumps(obj, sort_keys=True, ensure_ascii=False, indent=2) + '\n')


def inventory(root):
    """Require a disjoint, exhaustive classification of local image files."""
    visa = {}
    with (root / 'VisA/split_csv/1cls.csv').open(newline='') as f:
        for row in csv.DictReader(f):
            key = 'VisA/' + row['image']
            assert key not in visa and row['split'] in {'train','test'}
            assert row['object'] == Path(key).parts[1]
            visa[key] = row['split']
    rows = []
    omitted = Counter()
    for db in DBS:
        for f in sorted((root/db).rglob('*')):
            if f.is_symlink():
                raise ValueError(f'unexpected symlink {f}')
            if not f.is_file() or f.suffix.lower() in {'.txt','.pyb','.csv'} or f.name == 'LICENSE-DATASET':
                continue
            path = f.relative_to(root)
            key = path.as_posix()
            parts = path.parts
            if db == 'VisA':
                if parts[2:4] == ('Data', 'Masks'):
                    omitted[db] += 1
                    continue
                assert parts[2:4] == ('Data', 'Images') and f.suffix == '.JPG'
                category, split = parts[1], visa.pop(key)
            elif db == 'KSDD2':
                assert len(parts) == 3 and parts[1] in {'train','test'}
                if re.fullmatch(r'[0-9]+_GT( \(copy\))?\.png', f.name):
                    omitted[db] += 1
                    continue
                assert re.fullmatch(r'[0-9]+( \(copy\))?\.png', f.name)
                category, split = db, parts[1]
            else:
                category, split = parts[1:3]
                assert f.suffix == '.png'
                if 'ground_truth' in parts:
                    omitted[db] += 1
                    continue
                assert split in ({'train','test'} if db == DBS[0] else {
                    'train','validation','test_public','test_private','test_private_mixed'})
            rows.append(dict(path=key, db=db, category=category, split=split))
    assert not visa
    return sorted(rows, key=lambda r: r['path']), dict(omitted)


def signatures(image):
    gray = image.convert('L').resize((128, 128), BILINEAR)
    # Ignore DC when deriving the median. Store AC signs relative to that median.
    small = np.asarray(gray.resize((32,32), BILINEAR), dtype=np.float64)
    ac = dctn(small, norm='ortho', workers=1)[:8,:8].ravel()[1:]
    phash = int.from_bytes(np.packbits(ac > np.median(ac)).tobytes(), 'big')
    return '%016x' % phash, gray.tobytes()


def decode(row):
    raw = (ROOT / row['path']).read_bytes()
    with Image.open(io.BytesIO(raw)) as im:
        assert getattr(im, 'n_frames', 1) == 1
        rgb = im.convert('RGB')
    phash, gray = signatures(rgb)
    return dict(**row, sha256=digest(raw), rgb_sha256=digest(rgb.tobytes()),
                width=rgb.width, height=rgb.height, phash=phash), gray


def scan(out, workers):
    rows, omitted = inventory(ROOT)
    counts = Counter(v['db'] for v in rows)
    print('source', counts, 'excluded masks', omitted, flush=True)
    assert counts == EXPECTED and len(set(v['path'] for v in rows)) == len(rows)
    parts = [out/'images.jsonl', out/'gray128.u8']
    with parts[0].open('x') as f, parts[1].open('xb') as g, ProcessPoolExecutor(workers) as pool:
        for n, (record, pixels) in enumerate(pool.map(decode, rows, chunksize=8), 1):
            f.write(json.dumps(record, sort_keys=True)+'\n')
            g.write(pixels)
            if n % 1000 == 0:
                print('decoded', n, record['db'], flush=True)
    assert parts[1].stat().st_size == len(rows)*128**2
    save(out/'scan.json', dict(images=len(rows), counts=counts, masks=omitted,
        files={p.name:filehash(p) for p in parts}, visa_split=filehash(ROOT/'VisA/split_csv/1cls.csv'),
        workers=workers, code=filehash(Path(__file__))))
    print('complete', len(rows))


# These gates are for isolation, never an estimate of true duplicate prevalence.
# Fields: aspect mismatch, gray128 RMS, RGB256 RMS, worst 16x16 tile RGB RMS,
# minimum gradient cosine. The final label never overrides exact RGB equality.
GATES = {'strict': (.005, 1., 2., 5., .985), 'isolate': (.01, 2., 3., 8., .96),
         'loose': (.025, 4., 6., 15., .88)}
POPCOUNT = np.array([x.bit_count() for x in range(65536)], dtype=np.uint8)


def pair_masks(a, b, left, right):
    """Exhaustive 63-bit Hamming and coarse RMS. Rounded means keep float32 dots exact."""
    xor = np.bitwise_xor.outer(a, b)
    dist = POPCOUNT[xor.view(np.uint16).reshape(len(a), len(b), 4)].sum(axis=2, dtype=np.uint8)
    squared = ((left*left).sum(axis=1)[:,None] + (right*right).sum(axis=1)[None,:]
               - 2*(left @ right.T))
    assert squared.min() >= 0
    return dist, squared


def means(gray, side):
    k = 128 // side
    f = gray.reshape(-1, side, k, side, k).sum(axis=(2,4), dtype=np.uint32)
    return ((f + (k*k)//2) // (k*k)).reshape(len(gray), -1).astype(np.float32)


def size_ratio(a, b):
    u, v = a['width']*b['height'], b['width']*a['height']
    return max(u,v) / min(u,v) - 1


def rgb_key(row):
    return (row['width'], row['height'], row['rgb_sha256'])


def exact(rows):
    """All identical pairs, including entire connected components."""
    groups = defaultdict(list)
    for k,r in enumerate(rows):
        groups[rgb_key(r)].append(k)
    found = {}
    for bucket in groups.values():
        for i,j in combinations(bucket,2):
            found[i,j] = 'bytes' if rows[i]['sha256']==rows[j]['sha256'] else 'rgb'
    # Independent byte index distinguishes byte-identical files and alternate encodings.
    hashes = Counter(r['sha256'] for r in rows)
    assert sum(n*(n-1)//2 for n in hashes.values()) == list(found.values()).count('bytes')
    return found


def groups(rows):
    index = defaultdict(list)
    for k,r in enumerate(rows):
        index[r['db']].append(k)
    for db, indices in index.items():
        assert indices == list(range(indices[0], indices[-1]+1))
    return index


def coarse(rows, gray, exact_pairs):
    """All unordered pairs, pooled by library pair. No image label enters retrieval."""
    index = groups(rows)
    hashes = np.array([int(r['phash'],16) for r in rows], np.uint64)
    sides = np.array([[v['width'],v['height']] for v in rows], np.int64)
    low = means(gray,8)
    medium = means(gray,32)
    potential = []
    report = {}
    for di, a in enumerate(DBS):
        for b in DBS[di:]:
            key = a+'|'+b
            tally = Counter()
            report[key] = tally
            for i in range(min(index[a]), max(index[a])+1, 512):
                u = slice(i, min(i+512, max(index[a])+1))
                for j in range(i if a==b else min(index[b]), max(index[b])+1, 512):
                    v = slice(j, min(j+512, max(index[b])+1))
                    hd, low_sq = pair_masks(hashes[u], hashes[v], low[u], low[v])
                    if i==j:
                        remove = np.tril_indices(u.stop-i)
                        hd[remove] = 255
                        low_sq[remove] = np.inf
                    tally['pairs'] += int(np.count_nonzero(hd<255))
                    for cut in (0,4,8,12):
                        tally['hash_le_'+str(cut)] += int(np.count_nonzero(hd<=cut))
                    small = low_sq <= (2**2)*64
                    tally['low8_le_2'] += int(np.count_nonzero(small))
                    ii,jj = np.nonzero((hd<=12) | small)
                    tally['union'] += len(ii)
                    if not len(ii):
                        continue
                    p,q = ii+i,jj+j
                    ar = sides[p,0]*sides[q,1]
                    br = sides[p,1]*sides[q,0]
                    match = abs(ar-br)*40 <= np.minimum(ar,br)
                    tally['aspect'] += int(match.sum())
                    selected = np.flatnonzero(match)
                    for offset in range(0,len(selected),2048):
                        k = selected[offset:offset+2048]
                        diff = medium[p[k]] - medium[q[k]]
                        # Block means rounded to the nearest level differ from the true means
                        # by <=1 between two images. Jensen bounds RMS before rounding.
                        k = k[np.mean(diff**2,axis=1) <= 25]
                        tally['gray32'] += len(k)
                        for start in range(0,len(k),256):
                            w = k[start:start+256]
                            err = gray[p[w]].astype(np.float32) - gray[q[w]]
                            sq = np.mean(err*err,axis=(1,2),dtype=np.float64)
                            for h in np.flatnonzero(sq <= 16):
                                t = w[h]
                                x,y = sorted((int(p[t]), int(q[t])))
                                if (x,y) in exact_pairs:
                                    tally['exact'] += 1
                                    continue
                                tally['fine'] += 1
                                potential.append((x,y,int(hd[ii[t],jj[t]]), float(np.sqrt(sq[h]))))
            n,k = len(index[a]),len(index[b])
            assert tally['pairs']==(n*(n-1)//2 if a==b else n*k)
            print(key, dict(tally), flush=True)
    assert sum(x['exact'] for x in report.values()) == len(exact_pairs)
    assert sum(x['pairs'] for x in report.values()) == len(rows)*(len(rows)-1)//2
    return report, potential


def precise(image):
    small = image.resize((256,256), BILINEAR)
    rgb = np.asarray(small,dtype=np.float32)
    luminance = np.asarray(small.convert('L'),dtype=np.float32)
    grad = np.concatenate([np.diff(luminance,axis=k).ravel() for k in (0,1)])
    return rgb, grad


def compare_detail(f,g):
    a,x = f
    b,y = g
    sq = (a-b)**2
    rms = np.sqrt(sq.mean(dtype=np.float64))
    peak = np.sqrt(sq.reshape(16,16,16,16,3).mean(axis=(1,3,4),dtype=np.float64).max())
    denom = np.sqrt((x*x).sum(dtype=np.float64)*(y*y).sum(dtype=np.float64))
    cosine = (x*y).sum(dtype=np.float64)/denom if denom else 0.0
    return float(rms), float(peak), float(cosine)


def assess(ratio, gray_rms, rgb_rms, tile_max, cosine):
    return {name:bool(ratio<=a and gray_rms<=b and rgb_rms<=c and tile_max<=d and cosine>=e)
            for name,(a,b,c,d,e) in GATES.items()}


def picture(row):
    data = (ROOT/row['path']).read_bytes()
    assert digest(data)==row['sha256']
    with Image.open(io.BytesIO(data)) as f:
        return f.convert('RGB')


def transcode(img, label):
    if label in ('half','half_jpeg85'):
        img = img.resize((max(1,img.width//2),max(1,img.height//2)), Image.Resampling.LANCZOS)
    if label in ('jpeg75','half_jpeg85'):
        stream = io.BytesIO()
        img.save(stream,format='JPEG',quality=75 if label=='jpeg75' else 85)
        with Image.open(io.BytesIO(stream.getvalue())) as f:
            img = f.convert('RGB')
    return img


def audit_pair(a,b):
    h1,g1 = signatures(a)
    h2,g2 = signatures(b)
    gray = np.frombuffer(g1+g2,dtype=np.uint8).reshape(2,128,128)
    dist = (int(h1,16)^int(h2,16)).bit_count()
    coarse_rms = float(np.sqrt(np.mean(np.diff(means(gray,8),axis=0)**2)))
    delta = gray[0].astype(np.float32)-gray[1]
    rms = float(np.sqrt(np.mean(delta**2,dtype=np.float64)))
    ratio = size_ratio(dict(width=a.width,height=a.height),dict(width=b.width,height=b.height))
    rgb, peak, cos = compare_detail(precise(a),precise(b))
    found = dist<=12 or coarse_rms<=2
    flags = assess(ratio,rms,rgb,peak,cos)
    return dict(hamming=dist,low8=coarse_rms,gray128=rms,aspect=ratio,rgb256=rgb,tile=peak,cosine=cos,
                candidate=found,**{k:found and v for k,v in flags.items()})


def controls(rows):
    sample = {}
    for row in sorted(rows,key=lambda x:x['sha256']):
        sample.setdefault((row['db'],row['category']),row)
    assert len(sample)==36
    results = []
    for row in sample.values():
        image = picture(row)
        for label in ('jpeg75','half','half_jpeg85'):
            result = audit_pair(image,transcode(image,label))
            results.append(dict(path=row['path'],variation=label,**result))
    return results


def save_csv(path, records, fields=None):
    with path.open('x', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=fields if fields else list(records[0]),lineterminator='\n')
        writer.writeheader()
        writer.writerows(records)


def read_scan(out):
    meta = json.loads((out/'scan.json').read_bytes())
    for key, h in meta['files'].items():
        assert filehash(out/key)==h
    assert meta['counts']==EXPECTED
    assert filehash(ROOT/'VisA/split_csv/1cls.csv')==meta['visa_split']
    rows = [json.loads(line) for line in (out/'images.jsonl').read_text().splitlines()]
    assert len(rows)==sum(EXPECTED.values())==len(set(r['path'] for r in rows))
    assert Counter(r['db'] for r in rows)==EXPECTED
    return rows


def screen(out):
    rows = read_scan(out)
    matches = exact(rows)
    print('exact labels',Counter(matches.values()),flush=True)
    print('known candle:', [(r['path'],r['sha256'],r['rgb_sha256']) for r in rows if r['path'] in CANDLE])
    gray = np.memmap(out/'gray128.u8',dtype=np.uint8,mode='r',shape=(len(rows),128,128))
    counts, finalists = coarse(rows,gray,matches)
    np.save(out/'finalists.npy',np.array(finalists,dtype=np.float64).reshape(-1,4),allow_pickle=False)
    save(out/'screen.json', dict(pairs=counts, finalists=len(finalists),
        inputs=filehash(out/'scan.json'), files={'finalists.npy':filehash(out/'finalists.npy')},
        code=filehash(Path(__file__))))
    print('fine candidates',len(finalists))




@lru_cache(maxsize=32)
def signature256(path,sha):
    return precise(picture({'path':path, 'sha256':sha}))


def task(args):
    a,b,hd,rms = args
    rgb, peak, cos = compare_detail(*(signature256(r['path'],r['sha256']) for r in (a,b)))
    ratio = size_ratio(a,b)
    return dict(path_a=a['path'],path_b=b['path'],hamming=hd,gray128=rms,
                aspect=ratio,rgb256=rgb,tile=peak,cosine=cos,**assess(ratio,rms,rgb,peak,cos))


def tally_links(rows,pairs):
    dbs = {}
    for db in DBS:
        group = [r for r in rows if r['db']==db]
        dbs[db] = dict(images=len(group),splits=Counter(r['split'] for r in group),
                       distinct_bytes=len({r['sha256'] for r in group}),
                       distinct_rgb=len({rgb_key(r) for r in group}))
    links = []
    reasons,counts = Counter(), Counter()
    grouped = set()
    sizes = Counter()
    for (i,j),reason in sorted(pairs.items()):
        u,v = rows[i],rows[j]
        assert i<j and u['path']<v['path']
        grouped.update((i,j))
        links.append(dict(path_a=u['path'],path_b=v['path'],reason=reason))
        reasons[reason] += 1
        kinds = sorted(x['db']+'/'+x['split'] for x in (u,v))
        counts['|'.join([*kinds,reason])] += 1
        sizes['|'.join(sorted(r['db'] for r in (u,v)))] += 1
    return links,dict(libraries=dbs, links=len(links), involved_images=len(grouped),
                      reasons=reasons, by_split=counts, by_library=sizes)


def compare(out,workers):
    rows = read_scan(out)
    receipt = json.loads((out/'screen.json').read_bytes())
    assert receipt['inputs']==filehash(out/'scan.json')
    for name,h in receipt['files'].items():
        assert filehash(out/name)==h
    matches = exact(rows)
    ids = {r['path']:k for k,r in enumerate(rows)}
    finalists = np.load(out/'finalists.npy',allow_pickle=False)
    assert len(finalists)==receipt['finalists']
    examples = controls(rows)
    save_csv(out/'controls.csv',examples)
    evidence = {}
    for label in sorted({v['variation'] for v in examples}):
        group = [r for r in examples if r['variation']==label]
        evidence[label] = dict(n=len(group), **{k:sum(v[k] for v in group) for k in ('candidate',*GATES)})
    print('controls',evidence,flush=True)
    tasks = ((rows[int(i)],rows[int(j)],int(h),rms) for i,j,h,rms in finalists)
    sensitivity = Counter({name:0 for name in GATES})
    details = []
    fields = ['path_a','path_b','hamming','gray128','aspect','rgb256','tile','cosine',*GATES]
    with ProcessPoolExecutor(workers) as pool:
        for record in pool.map(task,tasks,chunksize=16):
            i,j = ids[record['path_a']],ids[record['path_b']]
            assert (i,j) not in matches
            for key in GATES:
                if record[key]:
                    sensitivity[key] += 1
            assert record['strict']<=record['isolate']<=record['loose']
            if record['isolate']:
                matches[i,j] = 'near'
            details.append(record)
            if len(details)%5000==0:
                print('compared',len(details),sensitivity,flush=True)
    assert len(details)==len(finalists)
    save_csv(out/'fine.csv',details,fields)
    links, summary = tally_links(rows,matches)
    candle = matches.get(tuple(ids[name] for name in CANDLE))
    assert candle in ('bytes','rgb','near'), 'known candle pair failed independent image check'
    save_csv(out/'links.csv',links,['path_a','path_b','reason'])
    outputs = ('scan.json','screen.json','images.jsonl','links.csv','controls.csv','fine.csv')
    save(out/'summary.json',dict(**summary,controls=evidence,candle=candle,sensitivity=sensitivity,
        gates=GATES,workers=workers,files={p:filehash(out/p) for p in outputs},
        code=filehash(Path(__file__))))
    print('summary',summary,'sensitivity',sensitivity)


def main():
    assert __debug__ and not os.environ.get('CUDA_VISIBLE_DEVICES')
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('stage', choices=('scan','screen','compare'))
    p.add_argument('--workers', type=int, choices=range(1,9), default=8)
    p.add_argument('--out', type=Path, required=True)
    args = p.parse_args()
    if args.stage == 'scan':
        scan(args.out,args.workers)
    elif args.stage == 'screen':
        screen(args.out)
    else:
        compare(args.out,args.workers)


if __name__ == '__main__':
    main()
