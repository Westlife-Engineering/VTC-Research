"""OM02a. A pair is reused if the whole boxes lie on opposite sides at multiple offsets."""
from itertools import combinations
from collections import Counter

import numpy as np

from amend.panel import SETS
from common import expired,save
from gauge.remap_score import observations
from gauge.inner import ALL
from scorecard import parents,table,read


def links(data):
    result = {}
    for (i,a),(j,b) in combinations(enumerate(data),2):
        if a[0]["category"]!=b[0]["category"] or a[0]["kind"]!=b[0]["kind"]:
            continue
        use = [k for k,v in enumerate(ALL) if v!=50 and {a[1][k],b[1][k]}=={0,1}]
        if use:
            result[i,j] = use
    return result


def main():
    ids = parents()
    score = []
    seen = None
    for rid in ids[:2]:
        expired()
        ref = read(rid)
        m,data,audit = observations(ref["inputs"])
        assert ref["model"]==m and audit["middle_side"]==72
        eligible = links(data)
        if seen is not None:
            assert seen==eligible
        seen = eligible
        assert sum(map(len,eligible.values()))==111
        for c in ("all",*SETS):
            g = {ij:u for ij,u in eligible.items() if c=="all" or c==data[ij[0]][0]["category"]}
            hist = Counter(map(len,g.values()))
            for arm in data[0][2]:
                groups = [[int(all(data[z][1][k]==data[z][2][arm][k] for z in ij)) for k in u] for ij,u in g.items()]
                score.append(dict(model=m,group=c,arm=arm,images=len({i for ij in g for i in ij}),pairs=len(g),
                    eligible=sum(map(len,groups)),both=sum(map(sum,groups)),all_eligible=sum(map(all,groups)),
                    any_eligible=sum(map(any,groups)),weighted=sum(np.mean(s) for s in groups)/len(g) if groups else "",
                    once=hist[1],twice=hist[2],thrice=hist[3],four=hist[4]))
    table("reused.csv",score)
    save("summary.json",dict(inputs=ids,groups=len(seen),lines=sum(len(v) for v in seen.values())))


if __name__=="__main__":
    main()
