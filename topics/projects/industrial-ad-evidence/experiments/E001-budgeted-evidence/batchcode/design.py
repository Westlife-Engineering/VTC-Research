"""NK00. Cross the two fields of a batch code without changing plate layout or linking the targets."""
from functools import lru_cache
from itertools import product
from pathlib import Path
import json
import sys

import numpy as np
import PIL
from PIL import Image,ImageDraw,ImageFont

from binding.panel import base,centers,rows
from common import OUT,expired,parent_file,read_jsonl,save,sha
from scorecard import parents,read,table

SEED = "NK00/20261227"
FONTS = {"regular":("DejaVuSansMono.ttf","8c8b4894c328236143c9f57f690e2199482e0a4bed2567747e99ffbbf84ca3af"),
         "bold":("DejaVuSansMono-Bold.ttf","cdad31bd653b7e7f14cc0671de5c05ec91661f2fa8ba9d4ed3c2c511c6a3ed03")}
SIZES = (24,14)
PAIRS = tuple(product(range(2),repeat=2))
SIDES = ("left","right")


@lru_cache(None)
def font(face,size):
    name,h = FONTS[face]
    path = Path("/usr/share/fonts/truetype/dejavu")/name
    assert sha(path.read_bytes())==h
    return ImageFont.truetype(str(path),size)


def plate(code,size,face):
    assert len(code)==3 and code.isdigit() and size in SIZES
    stamp = Image.new("RGB",(56,32),(241,242,239))
    draw = ImageDraw.Draw(stamp)
    # Fixed digit cells. Rendering one changed digit must not recenter its neighbors.
    for j,ch in enumerate(code):
        x = 28+int(round(.625*size))*(j-1)
        f = font(face,size)
        p,q,u,v = draw.textbbox((x,15),ch,font=f,anchor="mm")
        assert 1<=p<u<=55 and 1<=q<v<=31
        draw.text((x,15),ch,fill=(14,17,17),font=f,anchor="mm")
    return stamp


def codes(key,slot):
    order = sorted("123456789",key=lambda z:sha((SEED+"/code/"+key+"/"+z).encode()))
    orig = order[:3]
    alt = list(orig)
    alt[slot] = order[3]
    return ["".join(orig),"".join(alt)]


def qa(words):
    def add(key,t):
        return dict(key=key,prompt=t)
    data = [add(s,"Read the three-digit code on the "+s+" white label. Write just its three digits.") for s in SIDES]
    data += [add("both","Read both three-digit codes. Write the left code, a space, then the right code. Write nothing else.")]
    tail = " Answer Yes or No only."
    for s,u in product(SIDES,(0,1)):
        data.append(add(s+str(u),"Does the "+s+" white label show the code "+words[u]+"?"+tail))
    data += [add("equal","Are the numbers on the two white labels identical?"+tail),
             add("different","Are the numbers on the two white labels different?"+tail)]
    for k,t in (("match","identical"),("mixed","different")):
        data.append(add(k,"Under this work order the item passes if and only if the numbers on the two white labels are "+
                        t+". Does this item pass?"+tail))
    assert len(data)==len({q["key"] for q in data})==11
    return data


def goals(words,pair):
    a,b = pair
    out = dict(left=words[a],right=words[b],both=words[a]+" "+words[b])
    yes = lambda t:"Yes" if t else "No"
    for j,s in enumerate(SIDES):
        for k in range(2):
            out[s+str(k)] = yes(pair[j]==k)
    out.update(equal=yes(a==b),different=yes(a!=b),match=yes(a==b),mixed=yes(a!=b))
    return out


def synth(rgb,item,size,ab):
    im = Image.fromarray(rgb)
    for j,(x,y) in enumerate(item["xy"]):
        ink = plate(item["codes"][ab[j]],size,item["faces"][j])
        im.paste(ink,(x*28-28,y*28-16))
    return im


def design(first,stop):
    data = []
    for j,r in enumerate(rows(list(range(6)),first,stop)):
        expired()
        slot = j%3
        fonts = ["regular","bold"][::1 if j%2==0 else -1]
        words = codes(r["id"],slot)
        item = dict(id=r["id"],rgb=r["rgb_sha256"],product=r["product"],slot=slot,faces=fonts,codes=words,
                    xy=[list(g) for g in centers(r)],questions=qa(words))
        original = base(r)
        entries = []
        for size in SIZES:
            edits = {ab:synth(original,item,size,ab) for ab in PAIRS}
            previous = np.asarray(edits[(0,0)])
            left,right,both = [np.any(np.asarray(edits[q])!=previous,axis=-1) for q in [(1,0),(0,1),(1,1)]]
            assert not (left&right).any() and np.array_equal(both,left|right)
            counts = []
            for mask,(x,y) in zip((left,right),item["xy"],strict=True):
                i,k = np.where(mask)
                assert i.size and max(abs(k-(x*28-.5)))<28 and max(abs(i-(y*28-.5)))<16
                counts.append(int(mask.sum()))
            for ab,im in edits.items():
                entries.append(dict(size=size,selection=list(ab),image=sha(im.tobytes()),pixels=counts,
                                    goals=goals(words,ab)))
        assert len({v["image"] for v in entries})==8
        data.append(dict(**item,entries=entries))
    assert len(data)==6*(stop-first)
    return data


def restore(rid):
    h = read(rid)
    assert h["seed"]==SEED and h["pillow"]==PIL.__version__
    data = read_jsonl(parent_file(rid,"design.jsonl"))
    assert data==design(h["first"],h["stop"])
    rr = rows(list(range(6)),h["first"],h["stop"])
    return list(zip(rr,data,strict=True))


def main():
    first,stop = map(int,sys.argv[1:])
    data = design(first,stop)
    with (OUT/"design.jsonl").open("x") as f:
        for r in data:
            print(json.dumps(r,separators=(",",":")),file=f)
    counts = []
    for size in SIZES:
        for slot in range(3):
            subset = [u for d in data if d["slot"]==slot for u in d["entries"] if u["size"]==size]
            vals = np.array([t["pixels"] for t in subset])
            assert all(sum(t["goals"][k]=="Yes" for t in subset)*2==len(subset)
                       for k in subset[0]["goals"] if k not in ("left","right","both"))
            counts.append(dict(font_size=size,change_index=slot,n=len(subset),min=int(vals.min()),max=int(vals.max()),
                               mean=float(vals.mean()),same=sum(t["goals"]["equal"]=="Yes" for t in subset)))
    table("counts.csv",counts)
    save("summary.json",dict(inputs=parents(),first=first,stop=stop,n=len(data),font=FONTS,seed=SEED,
                             pillow=PIL.__version__,pictures=len(data)*8,question_count=len(data)*8*11))


if __name__=="__main__":
    main()
