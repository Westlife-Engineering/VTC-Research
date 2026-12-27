"""Read one native RGB image from the audited E001 manifest."""
from hashlib import sha256
from io import BytesIO
from pathlib import Path

from PIL import Image


def load_rgb(row):
    raw = Path(row['path']).read_bytes()
    if sha256(raw).hexdigest() != row['file_sha256']:
        raise ValueError(f"source file changed: {row['id']}")
    with Image.open(BytesIO(raw)) as src:
        rgb = src.convert('RGB')
    schema = row.get('rgb_schema', 'size_and_rgb')
    if schema not in ('rgb_bytes', 'size_and_rgb'):
        raise ValueError(f"unknown RGB digest schema: {schema}")
    digest = sha256()
    if schema == 'size_and_rgb':
        digest.update(f"{rgb.width}x{rgb.height}\n".encode('ascii'))
    digest.update(rgb.tobytes())
    if rgb.size != (row['width'], row['height']) or digest.hexdigest() != row['rgb_sha256']:
        raise ValueError(f"decoded RGB mismatch: {row['id']}")
    return rgb
