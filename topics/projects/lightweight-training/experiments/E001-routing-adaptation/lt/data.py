"""Real-IAD manifest reader. Only pass RGB images and question.prompt to the processor."""
import json
from functools import lru_cache
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile

from PIL import Image


@lru_cache(maxsize=24)
def _archive(path):
    return ZipFile(path)


def read_member(uri):
    """zip://absolute_path!member#sha256, with the leading slash in absolute_path."""
    path, digest = uri.removeprefix("zip://").rsplit("#", 1)
    archive, member = path.split("!", 1)
    raw = _archive(archive).read(member)
    if sha256(raw).hexdigest() != digest:
        raise ValueError(f"SHA-256 mismatch for {member}")
    return raw


def load_image(uri):
    with Image.open(BytesIO(read_member(uri))) as source:
        if source.format != "JPEG" or source.size != (1024, 1024):
            raise ValueError("expected Real-IAD 1024 JPEG")
        return source.convert("RGB")


def load_rows(path):
    with Path(path).open(encoding="utf-8") as stream:
        rows = [json.loads(line) for line in stream]
    if not rows or len({r["group_id"] for r in rows}) != len(rows):
        raise ValueError("expected one query per group")
    return rows
