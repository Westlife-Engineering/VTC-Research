"""Compare operational FAISS partitions on the same four non-test queries."""
import json
from pathlib import Path
from inputs import DATASETS, METHODS, cohort, p, dump
from run import accepted, paired

cfg = json.loads(Path('resolved.json').read_bytes())
root = Path(cfg['root'])
audit = []
for ds in DATASETS:
    rows = cohort(ds)['cal'][:2]
    baseline, actual = [paired(cfg, accepted(folder, ds, 'smoke'), ds, 'smoke', rows)
                        for folder in [root/'preflight-serial',root]]
    for (s, ref), (_, result) in zip(baseline, actual, strict=True):
        for m in METHODS:
            for key in ('yes','no','score','pixel_hash','position_hash','selected','route',
                        'residual','energy','energy_ac','rms'):
                assert ref[m].get(key) == result[m].get(key)
        assert result['DINO']['score_map'] == ref['DINO']['score_map']
        assert result['Vanilla']['dense_model_exact']
        f = result['Fourier']
        assert f['score'] == f['diagnostics_off']['score']
        audit.append(dict(id=s['id'], text=f['text_tokens'], first=[result[m]['first_length'] for m in METHODS],
                          score=[result[m]['score'] for m in METHODS], sha256=f['pixel_hash']))
dump(root/'preflight.json',audit)
print('serial vs partitioned exact',len(audit))
