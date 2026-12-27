"""RC. Public AD2 development scenes only. The selector never receives a mask."""
from common import sha
from crossdata.records import CATS, V03, samples

D45 = "20261227T030738Z-gpu39-8cf85aac005d412fb85cbb27208ce512"
ASSET = "20261226T210445Z-gpu39-51237319774a4706bd7646469b9eb177"
LIGHTS = ("regular", "shift_2")
WORDS = ("Left","Right","Top","Bottom","No","Yes")
ARMS = ("mean","own","cross","other","repeat")
QUESTIONS = (
    "Inspect this industrial product. Which half of the image contains the defect? Answer with one word, Left or Right.",
    "Inspect this industrial product. Which half of the image contains the defect? Answer with one word, Top or Bottom.",
    "Inspect this industrial product. Does it have a defect? Answer with one word, Yes or No.",
)


def groups(product):
    _,rows = samples(product)
    by = {}
    for i,r in enumerate(rows[16:],16):
        light = r["source_lighting"]
        if light not in LIGHTS:
            continue
        item = by.setdefault(r["group"],{})
        assert light not in item and r["role"]=="dev"
        item[light] = (i,r)
    order = sorted(by,key=lambda g:sha(("RC/"+g).encode()))
    counts = [0,0]
    for j,g in enumerate(order):
        assert set(by[g])==set(LIGHTS)
        y, = {int(r["label"]) for i,r in by[g].values()}
        part = "pilot" if counts[y]<(2,4)[y] else "rest"
        counts[y] += 1
        donor = order[(j+1)%len(order)]
        assert donor!=g
        yield part,by[g],by[donor]
    assert counts[1]==15


def panel(part):
    assert part in ("pilot","rest")
    rows = [pair[light][1] for cat in CATS for s,pair,d in groups(cat) if part==s for light in LIGHTS]
    assert len(rows)==len(set(r["id"] for r in rows))==dict(pilot=48,rest=126)[part]
    return rows
