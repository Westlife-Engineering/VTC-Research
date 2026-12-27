"""PR00. Hold the reference codes fixed and vary one digit on the second image."""
from itertools import product
import json

import numpy as np
from batchcode.design import base, restore, rows, synth
from common import OUT, expired, parent_file, read_jsonl, save, sha
from scorecard import parents, read
from specqa.design import BITS
from specqa.parts import coverage

CONTEXTS = ("same", "other", "font")
ARMS = ("F", "M", "C", "I", "A", "X", "P")


def card(r, d, context, j):
    template = dict(d, faces=d["faces"][::-1] if context == "font" else d["faces"])
    image = synth(base(r), template, 24, BITS[j])
    pixels = sha(image.tobytes())
    if context == "same":
        entry, = [x for x in d["entries"] if x["size"] == 24 and tuple(x["selection"]) == BITS[j]]
        assert entry["image"] == pixels
    return image, pixels


def build(source):
    for t, ((r, d), s) in enumerate(zip(restore(source), rows(list(range(6)), 3, 4), strict=True)):
        expired()
        assert r["product"] == s["product"] and r["group"] != s["group"]
        i = 1 + t % 2
        plates = coverage(d["xy"])["C"]
        data, images = [], {}
        for c, j in product(CONTEXTS, range(4)):
            obj = r if c == "same" else s
            im, h = card(obj, d, c, j)
            images[c, j] = im
            data.append(dict(context=c, j=j, test=obj["id"], rgb=obj["rgb_sha256"], sha=h))
        assert len(set(x["sha"] for x in data)) == 12
        for c, j, side in product(CONTEXTS, range(4), range(2)):
            x, y = images[c, j], images[c, j ^ (2 >> side)]
            mask = np.any(np.asarray(x) != np.asarray(y), -1)
            touched = mask.reshape(7, 56, 7, 56).any((1, 3)).reshape(-1)
            assert np.flatnonzero(touched).tolist() == [plates[side]]
        for j in range(4):
            for x, y in d["xy"]:
                roi = (28*x-28, 28*y-16, 28*x+28, 28*y+16)
                a, b, f = [images[c, j].crop(roi).tobytes() for c in CONTEXTS]
                assert a == b and a != f
        meta = dict(product=r["product"], ref=r["id"], i=i, plates=plates, template=d["codes"],
                    slot=d["slot"], xy=d["xy"], faces=d["faces"], cards=data)
        yield meta, images


def panel(run):
    source = read(run)["inputs"][0]
    frozen = read_jsonl(parent_file(run, "panel.jsonl"))
    assert len(frozen) == 6
    for old, (meta, images) in zip(frozen, build(source), strict=True):
        assert old == meta
        yield meta, images


if __name__ == "__main__":
    source = parents()[0]
    data = [d for d, _ in build(source)]
    assert len(data) == len(set(d["product"] for d in data)) == 6
    assert len({x["sha"] for d in data for x in d["cards"]}) == 72
    (OUT / "panel.jsonl").write_text("".join(json.dumps(d)+"\n" for d in data))
    save("summary.json", dict(inputs=parents(), contexts=CONTEXTS, n=72, originals=12, arms=ARMS))
