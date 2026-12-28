"""Inventory of training cells. Counts distinct supervised photos, not repeated presentations."""
import argparse
from collections import Counter
import csv
from itertools import product
from pathlib import Path
import statistics
import sys

from . import fit_training as ft, large_fork as lf, scale_fork as sf, view_diversity as vd
from .data import load_rows
from .locks import ROOT, digest
from .records import new
from .score_io import check

LOCKS = {name:ft.LOCKS[name] for name in ft.TRAIN} | sf.SUFFIX | lf.SUFFIX
CAMS = tuple("C"+str(i) for i in range(1,6))
STATUS = ("visible","normal","invisible")


def read_training(name):
    path = ROOT/"manifests"/(name+".jsonl")
    check(name in LOCKS and path.resolve()==path and digest(path)==LOCKS[name], "training manifest")
    rows = load_rows(path)
    check(all(r["role"]==r["support_role"]=="train" for r in rows), "role")
    return rows


def suffix(rows, routes=ft.ROUTES, slot=0):
    return [(r,routes[i%3],r["support_view_ids"][slot]) for i,r in enumerate(rows)]


def tracks():
    warm = read_training("warm")
    base = read_training(sf.PREFIX)
    check(base[:len(warm)] == warm, "prefix")
    for t in (96,192,288,384):
        yield "original",t,suffix(base[:t*8])
    yield "repeat",384,suffix(warm)*4
    for name in sf.SUFFIX:
        arm = name.split("_")[1]
        rows = read_training(name)
        for t in sf.SAVES:
            yield "scale_"+arm,t,suffix(base)+suffix(rows[:(t-384)*8])
        if arm=="new":
            large = suffix(base)+suffix(rows)
        if arm=="replay":
            for m in ("route_plus","route_minus","support2"):
                c = vd.settings(m)
                yield "view_"+m,672,suffix(base)+suffix(rows,c["routes"],c["slots"][0])
    for name in lf.SUFFIX:
        rows = read_training(name)
        for t in lf.SAVES:
            yield "large_"+name.split("_")[1],t,large+suffix(rows[:(t-672)*8])


def distribution(values):
    values = list(values)
    check(values and all(x>=0 for x in values),"invalid cells")
    return dict(cells=len(values),empty=values.count(0),one=values.count(1),two=values.count(2),
                low=sum(x<3 for x in values),minimum=min(values),median=statistics.median(values),
                maximum=max(values),mean=statistics.fmean(values))


def tables(arm,t,track):
    check(len(track)==8*t,"exposure")
    cats = sorted({r["category"] for r,_,_ in track})
    check(len(cats)==24 and {r["camera"] for r,_,_ in track} == set(CAMS),"domain")
    stats, detail, classes = [], [], []
    for status in STATUS:
        sub = [(r,k,s) for r,k,s in track if r["visibility"]==status]
        check(len(sub)==(4 if status=="visible" else 2)*t,"status count")
        images = {r["view_id"]:(r["category"],r["camera"]) for r,k,s in sub}
        check(len({r["rgb_sha256"] for r,k,s in sub})==len(images),"different names for one image")
        groups = {r["group_id"] for r,k,s in sub}
        views = {(r["view_id"],k) for r,k,s in sub}
        paired = {(r["view_id"],k,s) for r,k,s in sub}
        info = dict(arm=arm,step=t,subset=status,events=len(sub),objects=len(groups),images=len(images),
                    refs=len({s for r,k,s in sub}),routed_images=len(views),paired_views=len(paired))
        counts = Counter(images.values())
        routed = Counter((*images[i],k) for i,k in views)
        pc, pcr = list(product(cats,CAMS)), list(product(cats,CAMS,ft.ROUTES))
        for width,keys,source in (("product_camera",pc,counts),("product_camera_route",pcr,routed)):
            check(set(source)<=set(keys), "unknown product / camera / route")
            stats.append(dict(**info,grid=width,**distribution(source[k] for k in keys)))
        for cat,cam in pc:
            detail.append(dict(arm=arm,step=t,subset=status,category=cat,camera=cam,images=counts[cat,cam],
                               **{k:routed[cat,cam,k] for k in ft.ROUTES}))
        if status=="visible":
            for code in sorted({r["code"] for r,_,_ in sub}):
                take = [(r,k) for r,k,_ in sub if r["code"]==code]
                classes.append(dict(arm=arm,step=t,code=code,events=len(take),
                                    objects=len({r["group_id"] for r,_ in take}),
                                    images=len({r["view_id"] for r,_ in take}),
                                    products=len({r["category"] for r,_ in take}),
                                    pc=len({(r["category"],r["camera"]) for r,_ in take}),
                                    pcr=len({(r["category"],r["camera"],k) for r,k in take})))
    return stats,detail,classes


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,required=True)
    path = p.parse_args().out
    check(path.resolve()==path and path.parent==ROOT/"scores","output")
    output = {"coverage.csv":[],"by_cell.csv":[],"visible_codes.csv":[]}
    for a,t,track in tracks():
        for v,data in zip(output.values(),tables(a,t,track),strict=True):
            v.extend(data)
    path.mkdir()
    hashes = {}
    for name,rows in output.items():
        with (path/name).open("x",newline="") as f:
            w = csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator="\n")
            w.writeheader()
            w.writerows(rows)
        hashes[name]=digest(path/name)
    new(path/"summary.json",dict(argv=sys.argv,script=digest(__file__),inputs=LOCKS,outputs=hashes,
                                 route_order=ft.ROUTES,view_settings=digest(vd.__file__)))
    print(path,digest(path/"summary.json"))


if __name__ == "__main__":
    main()
