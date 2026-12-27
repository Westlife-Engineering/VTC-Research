"""R138 / TA11. Same 672 grid, original reference bank, changed query SDPA layout."""
DOC = "records/R138.md"
CLOCK = "records/TA11.md"
BASE = ["r94_11","Full","ag_random_16"]
NATIVE = dict(zip(BASE,("R94","R01","R03")))
EXT = {"r94_11":"overlap_path","ag_random_16":"reduced"}
CPU = ["D01","D22","G66"]


def packed(a):
    assert a in BASE
    return "packed__"+a


def reuse(a):
    assert a in BASE
    return "reuse__"+a


def base(a):
    mode,sep,name = a.partition("__")
    assert sep and mode in ("packed","reuse") and name in BASE
    return name


QUALITY = [packed(a) for a in BASE]
ARMS = ["reuse__r94_11","packed__Full","reuse__ag_random_16",
        "packed__r94_11","reuse__Full","packed__ag_random_16"]
assert len(ARMS) == 2*len(BASE) and set(ARMS) == set(QUALITY) | {reuse(a) for a in BASE}
PAIRS = [[packed(a),reuse(a)] for a in BASE]
PAIRS.extend([[mode(BASE[i]),mode(BASE[j])] for mode in (packed,reuse) for i,j in ((0,1),(0,2),(2,1))])
assert len(PAIRS)==len({tuple(p) for p in PAIRS})==9


def parents(job):
    return {a:job if a in QUALITY else NATIVE[base(a)] for a in ARMS}
