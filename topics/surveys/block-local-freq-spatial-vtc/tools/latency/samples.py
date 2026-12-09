"""Select the first 110 rows in fixed parquet order and preserve source image bytes."""
import argparse
import hashlib
from io import BytesIO
import json
from pathlib import Path

from PIL import Image
import pyarrow.parquet as pq


def prepare(root, method):
    data = root / 'data'
    target = root / f'{method}-samples'
    target.mkdir(exist_ok=True)
    pattern = 'validation-*.parquet' if method == 'bifocal' else 'adversarial-*.parquet'
    partitions = sorted(data.glob(pattern))
    assert len(partitions) == (3 if method == 'bifocal' else 1), partitions
    rows = []
    split = []
    annotation = None
    if method == 's2prune':
        source = data / 'POPE-official-adversarial.json'
        raw = source.read_bytes()
        blob = hashlib.sha1(f'blob {len(raw)}\0'.encode() + raw).hexdigest()
        assert blob == '4eb7fc57596b955756a94bc63d1f967c2afb692a'
        official = [json.loads(line) for line in raw.splitlines() if line.strip()]
        canonical = {str(row['question_id']): row for row in official}
        assert len(canonical) == len(official) == 3000
        annotation = {'repo': 'https://github.com/RUCAIBox/POPE',
                      'commit': '08d957b917e5a378a2f99d35b6293c536a66298b',
                      'path': 'output/coco/coco_pope_adversarial.json',
                      'sha256': hashlib.sha256(raw).hexdigest()}
    for path in partitions:
        parquet = pq.ParquetFile(path)
        split.append({'file': path.name, 'rows': parquet.metadata.num_rows})
        if len(rows) == 110:
            continue
        for batch in parquet.iter_batches(batch_size=16):
            for doc in batch.to_pylist():
                if len(rows) == 110:
                    break
                index = len(rows)
                assert method == 'bifocal' or doc.get('category', 'adversarial') == 'adversarial', doc.keys()
                item = doc['image']
                raw = item['bytes']
                sha = hashlib.sha256(raw).hexdigest()
                with Image.open(BytesIO(raw)) as image:
                    size = list(image.size)
                    image.verify()
                local = target / f'{sha}.image'
                if not local.exists():
                    local.write_bytes(raw)
                record = {
                    'index': index, 'id': str(doc.get('question_id', doc.get('id', index))),
                    'partition': path.name, 'image_file': local.name, 'sha256': sha,
                    'image_size': size, 'question': doc.get('question', doc.get('text')),
                    'answer': doc.get('answers', doc.get('answer', doc.get('label'))),
                }
                if method == 's2prune':
                    reference = canonical[record['id']]
                    assert record['id'] == str(official[index]['question_id'])
                    assert doc['image_source'] == Path(reference['image']).stem
                    assert record['answer'] == reference['label']
                    record['official_image'] = reference['image']
                    if record['question'] != reference['text']:
                        record['parquet_question'] = record['question']
                        record['question'] = reference['text']
                rows.append(record)
            if len(rows) == 110:
                break
    assert len(rows) == len({row['id'] for row in rows}) == 110
    assert all(isinstance(row['question'], str) and row['question'] and row['answer'] for row in rows)
    (target / 'manifest.json').write_text(json.dumps({'split': split, 'annotations': annotation, 'rows': rows}, indent=2) + '\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('method', choices=('bifocal', 's2prune'))
    arguments = parser.parse_args()
    prepare(arguments.root, arguments.method)
