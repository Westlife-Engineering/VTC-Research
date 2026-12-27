"""RE00. Counterbalanced retakes of an aligned three-slot label."""
import json
from itertools import permutations, product

from PIL import Image

from batchcode.design import base, plate, restore
from common import OUT, expired, parent_file, read_jsonl, save, sha
from retake.panel import BLOCK, LEVEL, load as oo
from scorecard import parents, read

SLOTS = (5, 6, 7)
Y = 6
SEED = "RE00/20261227"
OO = "20261227T103807Z-gpu39-9917c3205b834b738c98c290bd8b6525"


def box(k):
    x, y = SLOTS[k]*28+14, Y*28+14
    return x-8, y-12, x+8, y+12


def glyph(ch, face):
    # Retain only the centre glyph, on the same plate stock as OO.
    return plate("0"+ch+"0", LEVEL, face).crop((20, 4, 36, 28))


def frame(rgb, face, code, hidden):
    im = Image.fromarray(rgb)
    im.paste((241, 242, 239), (140, 166, 224, 198))
    for k, ch in enumerate(code):
        im.paste(glyph(ch, face), box(k))
    if hidden is not None:
        im.paste(BLOCK, box(hidden))
    return im


def latest(words, masks):
    return "".join(next((w[k] for w, h in reversed(list(zip(words, masks, strict=True)))
                         if k != h), "?") for k in range(3))


def combine(x, y, hidden):
    out = y.copy()
    out.paste(x.crop(box(hidden)), box(hidden))
    return out


def cases(d, role):
    a, b, c = role
    digits = sorted("0123456789", key=lambda v:sha(f"{SEED}/{d['id']}/{v}".encode()))
    def word(i, j, t):
        w = [""]*3
        w[a], w[b], w[c] = digits[i], digits[2+j], digits[4+t]
        return "".join(w)
    for i, j, t in product(range(2), repeat=3):
        w = [word(i, j, 0), word(i, j, t)]
        for rev in (0, 1):
            step = 1-2*rev
            yield ("edit" if t else "static"), i, j, t, rev, w[::step], [b, a][::step]
        if i == 0:
            yield "missing", i, j, t, 0, w, [a, a]


def construct(src, audit=False):
    assert src == OO
    bank = oo(src)
    data = restore(read(src)["inputs"][0])
    assert len(data) == 6
    out = []
    for (r, d), role in zip(data, permutations(range(3)), strict=True):
        expired()
        assert d["product"] in {z["product"] for z in bank}
        rgb, face = base(r), d["faces"][0]
        if audit:
            assert len({glyph(ch, face).tobytes() for ch in "0123456789"}) == 10
        for mode, i, j, t, rev, words, masks in cases(d, role):
            goal = latest(words, masks)
            x, y = images = [frame(rgb, face, w, m) for w, m in zip(words, masks, strict=True)]
            if audit:
                for im, word, m in zip(images, words, masks, strict=True):
                    for ch in "0123456789":
                        ins = word[:m]+ch+word[m+1:]
                        assert im.tobytes() == frame(rgb, face, ins, m).tobytes()
                    for k, ch in enumerate(word):
                        if k != m:
                            assert im.crop(box(k)).tobytes() == glyph(ch, face).tobytes()
            c = role[2]
            assert (x.crop(box(c)).tobytes()!=y.crop(box(c)).tobytes()) == bool(t)
            merged = combine(x, y, masks[1])
            assert merged.tobytes() == (y if mode=="missing" else frame(rgb, face, goal, None)).tobytes()
            assert ("?" in goal) == (mode=="missing")
            uid = f"{r['product']}/{mode}/{i}{j}{t}/{rev}"
            out.append(dict(uid=uid, id=r["id"], product=d["product"], face=face,
                            role=list(role), mode=mode, i=i, j=j, edit=t, reverse=rev,
                            words=words, masks=masks, goal=goal,
                            images=[sha(z.tobytes()) for z in [x,y,merged]]))
    assert len(out)==len({u["uid"] for u in out})==len({tuple(u["images"][:2]) for u in out})==120
    return out


def load(uid):
    h = read(uid)
    rows = read_jsonl(parent_file(uid, "pairs.jsonl"))
    assert rows == construct(h["inputs"][0]) and h["seed"]==SEED
    return rows


if __name__=="__main__":
    ids = parents()
    records = construct(ids[0], True)
    with (OUT/"pairs.jsonl").open("x") as f:
        for rec in records:
            print(json.dumps(rec, separators=(",", ":")), file=f)
    save("summary.json", dict(inputs=ids, seed=SEED, n=len(records),
                              unique_rgb=len({z for u in records for z in u["images"]})))
