"""NM00: keep G02 pairs only. The same two cameras have opposite annotation patterns across two products."""
from collections import defaultdict,Counter
from itertools import zip_longest
from pathlib import Path
import json,os,sys

from common import OUT,ROOT,PRODUCTS,EXPAND,expired,parent_file,read_jsonl,product_rows,save,sha
from frontend.visibility import AUDIT,PIN,metadata,digest,IMAGES,file_sha256,catalog,inputs
from roles.data import load_rgb
from scorecard import parents,read,table
from fad.data import decode_mask

SEED = "NM00/20261227"
CAM = ("C2","C3","C4","C5")


def views(p,source,entries,pins):
    if p in PRODUCTS:
        return metadata(p,source)
    items,inv = catalog(p,entries[p],pins)
    for v in items.values():
        a = inv[v["image_member"]]
        b = inv[v["mask_member"]] if v["mask_member"] else {}
        v.update(e003=v["role"],file_sha256=a["sha256"],rgb_sha256=a["rgb_sha256"],
                 mask_pixels=b.get("pixels",0),mask_sha256=b.get("sha256"))
    return list(items.values())


def image(v,original):
    path = IMAGES/v["image_member"]
    assert v["e003"] in ("train","design") and v["official_pool"]=="test"
    row = dict(id=digest(v["id"]),product=v["category"],group=v["group"],camera=v["camera"],
               label=int(v["label"]),pixels=int(v["mask_pixels"]),code=v["view_code"],object_code=v["object_code"],
               path=str(path),file_sha256=v["file_sha256"],rgb_sha256=v["rgb_sha256"],
               rgb_schema="size_and_rgb" if original else "rgb_bytes",e003=v["e003"],width=1024,height=1024)
    im = load_rgb(row)
    if row["label"]:
        assert row["pixels"]>0 and row["code"]!="OK"
        raw = (IMAGES/v["mask_member"]).read_bytes()
        assert sha(raw)==v["mask_sha256"]
        decoded,_,_ = decode_mask(raw,im.size,"real")
        assert int(decoded.sum())==row["pixels"]
        row.update(mask=str(IMAGES/v["mask_member"]),mask_sha256=sha(raw))
    else:
        assert row["pixels"]==0 and row["code"]=="OK" and v["mask_member"] is None
    return row


def build():
    assert file_sha256(AUDIT/"sources.json")==PIN
    source=json.loads((AUDIT/"sources.json").read_text())
    _,_,_,_,_,entries,pins=inputs()
    pool = {}
    report,totals = [],[]
    for p in PRODUCTS+EXPAND:
        expired()
        dev = product_rows(p,"manifest" if p in PRODUCTS else "extension",("dev",))["dev"]
        matched = product_rows(p,"visibility",("hidden",))["hidden"]
        allowed = {r["id"]:r for r in dev if r["label"]}
        assert len({r["matched_id"] for r in matched})==len(matched)
        needed = {r["group"] for r in matched}|{allowed[r["matched_id"]]["group"] for r in matched}
        groups = defaultdict(dict)
        for v in views(p,source,entries,pins):
            if v["group"] in needed:
                assert v["camera"] not in groups[v["group"]]
                groups[v["group"]][v["camera"]] = v
        options,used,skips = Counter(),Counter(),Counter()
        keep = []
        for h in matched:
            expired()
            pair = [allowed[h["matched_id"]],h]
            a,b = [groups[r["group"]] for r in pair]
            assert len(a)==len(b)==5
            for r,g in zip(pair,[a,b],strict=True):
                assert r["id"]==digest(g["C1"]["id"]) and r["file_sha256"]==g["C1"]["file_sha256"]
                assert all(x["object_code"]==h["type"] for x in g.values())
            assert a["C1"]["label"] and not b["C1"]["label"] and a["C1"]["mask_pixels"]>0
            candidates = [c for c in CAM if not a[c]["label"] and not a[c]["mask_member"]
                          and a[c]["view_code"]=="OK" and b[c]["label"] and b[c]["mask_pixels"]>0]
            options.update(candidates)
            if not candidates:
                skips["no_common_camera"]+=1
                continue
            uid = sha((SEED+"/"+h["matched_id"]+"/"+h["id"]).encode())
            camera = min(candidates,key=lambda k:sha((uid+"/"+k).encode()))
            contents = [[image(x[c],p in PRODUCTS) for c in ("C1",camera)] for x in (a,b)]
            assert all(z[i]["code"]==h["type"] for i,z in enumerate(contents))
            used[camera]+=1
            keep.append(dict(uid=uid,product=p,camera=camera,defect=h["type"],seconds=h["time_gap"],
                       views=contents,multi=len(candidates)>1))
        pool[p] = sorted(keep,key=lambda z:z["uid"])
        totals.append(dict(product=p,matched=len(matched),opposite=len(keep),skip=skips["no_common_camera"],
                      multiple=sum(v["multi"] for v in keep),within300=sum(v["seconds"]<=300 for v in keep),
                      pilot=min(3,len(keep))))
        for c in CAM:
            report.append(dict(product=p,camera=c,options=options[c],selected=used[c]))
    cases = [z for k,t in enumerate(zip_longest(*pool.values())) for z in t if z]
    for family in pool.values():
        for i,z in enumerate(family):
            z["pilot"] = i<3
    assert cases
    allviews = [t for o in cases for pair in o["views"] for t in pair]
    assert len({v["group"] for v in allviews})==len(cases)*2
    assert len(set(o["uid"] for o in cases))==len(cases)
    for key in ("file_sha256","rgb_sha256","id"):
        assert len({v[key] for v in allviews})==len(allviews)
    return cases,totals,report


def main():
    ids = parents()
    actual = ROOT/"roles/visibility.jsonl"
    assert actual.read_bytes()==parent_file(ids[0],"visibility.jsonl").read_bytes()
    cases,totals,report = build()
    with (OUT/"cameras.jsonl").open("x") as f:
        for v in cases:
            print(json.dumps(v,separators=(",",":"),sort_keys=True),file=f)
    table("counts.csv",totals)
    table("cameras.csv",report)
    save("summary.json",dict(inputs=ids,seed=SEED,n=len(cases),pilot=sum(o["pilot"] for o in cases),
                             digest=sha((OUT/"cameras.jsonl").read_bytes()),count=dict(Counter(o["defect"] for o in cases))))


if __name__=="__main__":
    main()
