"""Single-writer block decisions. Both background encodings read this exact file."""

import concurrent.futures as ft, os, sys, hashlib
from pathlib import Path
from PIL import Image
import numpy as np
from shared.routing import blocks, order_by_hash
from shared.specs import *


def one(s):
    with Image.open(s["image_path"]) as fp:
        im = fp.convert("RGB")
    row = {"sha256": s["sha256"]}
    for count in [4, 9] if s["source"] == "TRODO" else [4]:
        for mode in ("U", "L"):
            key = mode + str(count)
            if count == 9 and mode == "L":
                score = row["scores"]
                ids = [
                    max(
                        [6 * y + x for y in range(a, a + 2) for x in range(b, b + 2)],
                        key=lambda i: score[i],
                    )
                    for a in range(0, 6, 2)
                    for b in range(0, 6, 2)
                ]
                ids.sort()
            else:
                ids, values = blocks(im, groupkey(s), count, mode)
                if mode == "L":
                    row["scores"] = values.tolist()
            assert len(set(ids)) == count
            row[key] = ids
    return s["id"], row


if __name__ == "__main__":
    for d in IND:
        data = load(manifest(d))
        with ft.ThreadPoolExecutor(6) as ex:
            out = dict(ex.map(one, data))
        assert len(out) == len(data)
        dest = R / "inputs" / f"{d}.blocks.json"
        atomic(dest, out)
        print(d, len(data), digest(dest), flush=True)
