"""A10f. Signed, semantic gradient changes on the two sides of a training mixture."""
import argparse
import csv
from collections import defaultdict
from itertools import product
import math
from pathlib import Path

from .locks import digest
from .score_io import check

EXP = Path(__file__).resolve().parents[1]
SIGNS = "f2fa66c2164a95322ada6c5b25e66f6c79207592732fef5ea1307658f008308c"
PLAN = "aa6c09841033acbb5d0bf5ba52eb22cdd7989a2e2fdecf0f8a9081ae6ae49740"
PERIODS = [(1, 384)] + [(t+1, t+96) for t in range(0, 384, 96)]
SIDES = (("normal", "invisible"), ("truth", "other"))
ARCHES = ("m512", "t320")
MODES = ("negative", "matched_negative", "positive", "both")
FIELDS = {"type": 8, "loc": 4}


def cancellation(x, y):
    check(len(x) == len(y) and len(x) > 0, "aligned semantic classes")
    z = [a+b for a, b in zip(x, y, strict=True)]
    nx, ny, nz = (math.hypot(*v) for v in (x,y,z))
    total = sum(map(abs,x)) + sum(map(abs,y))
    return dict(negative_l2=nx, visible_l2=ny, net_l2=nz,
                cosine=math.fsum(a*b for a,b in zip(x,y,strict=True))/(nx*ny) if nx*ny else None,
                cancel_l2=1-nz/(nx+ny) if nx+ny else None,
                cancel_l1=1-sum(map(abs,z))/total if total else None)


def shift(r):
    mass = [float(r[k]) for k in ("lower", "raise_mass", "ce_lower", "ce_raise")]
    check(all(math.isfinite(v) and v >= 0 for v in mass), "invalid signed mass")
    x, y, x0, y0 = mass
    return math.fsum([x, -y, -x0, y0])


def aggregate(rows):
    cells = defaultdict(dict)
    for r in rows:
        a,m,f = r["arch"],r["trajectory"],r["field"]
        first, last = int(r["first"]), int(r["last"])
        check(r["label"] == f"A10-{m}-{a}", "trajectory label")
        sub = cells[a,m,f,first,last]
        k = (r["code"],r["group"])
        check(k not in sub and k[0] and int(r["n"]) >= 0, "duplicate or empty row")
        sub[k] = (int(r["n"]),shift(r))
    codebook = {}
    totals = {}
    expected = [(a,m,f,l,h) for a,m,f in product(ARCHES,MODES,FIELDS) for l,h in PERIODS]
    check(set(cells)==set(expected), "incomplete training coverage")
    summaries, details = [], []
    for a,m,f,l,h in expected:
        entries = cells[a,m,f,l,h]
        codes = sorted({x[0] for x in entries})
        check(len(codes) == FIELDS[f] and codes == codebook.setdefault(f, codes), "semantic order")
        check(set(entries) == set(product(codes, sum(SIDES, ()))), "semantic partition")
        b = h-l+1
        check(sum(entries[c,"truth"][0] for c in codes)==4*b, "truth total")
        header = dict(arch=a,trajectory=m,field=f,first=l,last=h)
        n,p = [], []
        for c in codes:
            count = {k:entries[c,k][0] for k in sum(SIDES, ())}
            check(count["normal"] == count["invisible"] == 2*b and
                  count["truth"]+count["other"] == 4*b, "visibility counts")
            for group in count:
                if l==1 and h==384:
                    segment = [cells[a,m,f,j,t][c,group] for j,t in PERIODS[1:]]
                    check(sum(v[0] for v in segment)==count[group] and
                          abs(math.fsum(v[1] for v in segment)-entries[c,group][1]) < 1e-8,
                          "segment totals")
            dn,dp = (sum(entries[c,k][1] for k in side) for side in SIDES)
            n.append(dn)
            p.append(dp)
            key = f,l,h,c
            check(count["truth"] == totals.setdefault(key,count["truth"]), "changed training truth")
            details.append(dict(**header,code=c,truth=count["truth"],negative=dn,visible=dp,net=dn+dp))
        # Each recorded gradient agrees with its reconstructed score-space value to <1e-6.
        eps = 4*b*1e-6
        if m in ("negative","matched_negative"):
            check(max(map(abs,p)) <= eps, "unexpected visible treatment")
            p = [0.0]*len(p)
        if m == "positive":
            check(max(map(abs,n)) <= eps, "unexpected negative treatment")
            n = [0.0]*len(n)
        check(abs(sum(p))<=len(p)*eps, "visible mass")
        check(sum(n)>=-len(n)*eps if m=="matched_negative" else abs(sum(n))<=len(n)*eps,
              "negative mass")
        summaries.append(dict(**header,**cancellation(n,p)))
    return summaries,details


def main():
    import hashlib
    parser = argparse.ArgumentParser()
    parser.add_argument("--out",type=Path,required=True)
    out = parser.parse_args().out
    plan = (EXP/"records/GRADIENT-CANCELLATION.md").read_bytes()[:2041]
    path = EXP/"results/gradient_semantic_signs.csv"
    check(hashlib.sha256(plan).hexdigest()==PLAN and digest(path)==SIGNS, "A10f plan or A10c input")
    with path.open() as f:
        summaries,details = aggregate(csv.DictReader(f))
    out.mkdir()
    for name,rows in (("gradient_cancellation",summaries),("gradient_cancellation_by_class",details)):
        dest = out/(name+".csv")
        with dest.open("x",newline="") as f:
            w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator="\n")
            w.writeheader()
            w.writerows(rows)
        print(dest,len(rows),digest(dest))


if __name__ == "__main__":
    main()
