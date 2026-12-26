"""CPU-only P0 acceptance. Inspect shapes, never score a query or run the model."""
from dataclasses import asdict
import argparse
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import time

import numpy as np

from .assets import EXPERIMENT, MODEL, ROOT, dump, sha, verify_assets
from .data import load_rgb, read_manifest
from .geometry import ARMS, geometry, prepare
from .model import _pixel_geometry, _processor, precheck_language
from .protocol import resolve, sample_order


def check_processor(rows, output):
    processor = _processor(MODEL)
    checked = {}
    for category in sorted({r['category'] for r in rows}):
        pool = sorted((r for r in rows if r['category'] == category), key=sample_order)
        ref = next(r for r in pool if r['role'] == 'ref')
        # A held-out category uses only its support and normal calibration images.
        query = next(r for r in pool if r['role'] == 'cal')
        rgb, reference = load_rgb(query), load_rgb(ref)
        if {rgb.size} != {(r['width'], r['height']) for r in pool}:
            raise ValueError('Category with multiple source geometries requires separate checks')
        report = dict(reference=ref['id'], calibration=query['id'], images={}, language={})
        for arm in ARMS:
            canvas, meta = prepare(rgb, arm)
            batch = processor.image_processor(images=[canvas], do_resize=False, return_tensors='pt')
            pixels, grid = _pixel_geometry(batch, [meta])
            if meta.rows * 4 != len(pixels):
                raise ValueError('Merge mismatch')
            report['images'][arm] = dict(geometry=asdict(meta), grid=grid.tolist(), patch_rows=len(pixels))
            if arm == 'N' and not np.array_equal(np.asarray(canvas)[:rgb.height, :rgb.width], np.asarray(rgb)):
                raise ValueError('Native source changed')
            if arm == 'S' and rgb.width == rgb.height and canvas.tobytes() != prepare(rgb, 'M')[0].tobytes():
                raise ValueError('Square S/M mismatch')
            if arm in ('L', 'M', 'H', 'U') or (arm == 'S' and category == 'sheet_metal'):
                report['language'][arm] = precheck_language(MODEL, rgb, reference, arm)
        if report['images']['H']['grid'] != report['images']['U']['grid']:
            raise ValueError('H/U mismatch')
        checked[category] = report
        print(category, rgb.size, [geometry(*rgb.size, a).rows for a in ARMS], flush=True)
    dump(output / 'processor.json', checked)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('manifest', type=Path)
    p.add_argument('sha256')
    p.add_argument('out', type=Path)
    args = p.parse_args()
    if os.environ.get('CUDA_VISIBLE_DEVICES') != '':
        p.error('P0 requires CUDA_VISIBLE_DEVICES empty')
    start = time.monotonic()
    out = args.out.resolve()
    out.mkdir(parents=True)
    rows = read_manifest(args.manifest, args.sha256)
    resolved = resolve(rows)
    dump(out / 'matrix.json', resolved)
    (out / 'pip.freeze').write_bytes(subprocess.check_output([sys.executable, '-m', 'pip', 'freeze']))
    dump(out / 'assets.json', verify_assets())
    check_processor(rows, out)
    summary = dict(manifest=str(args.manifest.resolve()), manifest_sha=args.sha256,
                   files={f.name: sha(f) for f in sorted(out.iterdir()) if f.is_file()},
                   elapsed_s=time.monotonic() - start, host=platform.node(), python=platform.python_version(),
                   git_commit=subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip(),
                   samples=len(rows), shapes=len(resolved['shapes']), category_count=len({r['category'] for r in rows}),
                   code={p.name: sha(p) for p in (EXPERIMENT / 'fad').glob('*.py') if p.stem in
                         ('data', 'geometry', 'protocol', 'model', 'assets', 'preflight')})
    dump(out / 'accepted.json', summary)
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()
