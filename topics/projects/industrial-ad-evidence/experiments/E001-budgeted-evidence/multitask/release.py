"""MF00. Join corrected MMAD and MMAD-BBox using exact query IDs, without model access."""
from collections import Counter
from itertools import combinations_with_replacement
import json
import os
from pathlib import Path
import string

from common import expired, save, sha
from dispatch import MMAD, MMAD_PATH, MMAD_SHA
from scorecard import table

D = MMAD_PATH.parents[1]
ANNO = "c219c6b0c8794c017519d398374b72522fe18649d0fbac1bc0c563501de08143"
BOX = "2c3c5f2777079729f8417638eb34805854ffa93f41f99f7be7e88745d1f8125d"
META = "cb8cbb7d04b3eb09c5eecfb5a9d0abff5711cad5b38328ef574014265586adbf"
FILE = "48edaab805729cfa9f0269e727d996a7fa77a1dcffb5e125e343dae87d4b998d"
AUDIT = "5f3458c20163f10bac95b8af195ac0eeab89f506b5317a25f2ab565e9189ba14"
INV = "c85ba6bd31e6de7ed0a5020abfb03be46146f836caaefc30f6e4803f168edea0"
TASKS = ("Anomaly Detection", "Defect Classification", "Defect Localization",
         "Defect Description", "Defect Analysis", "Object Classification", "Object Analysis")
SHORT = ("ad", "class", "loc", "describe", "reason", "object", "analysis")
SOURCES = ("MVTec-AD", "MVTec-LOCO", "VisA", "GoodsAD")


def unique(pairs):
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError("duplicate JSON key")
    return result


def load(rel,digest,lines=False):
    raw = (D/rel).read_bytes()
    assert sha(raw) == digest
    if lines:
        return [json.loads(x,object_pairs_hook=unique) for x in raw.splitlines()]
    return json.loads(raw,object_pairs_hook=unique)


def manifest():
    assert Path(os.environ["IED_MANIFEST"]) == MMAD_PATH
    return load(MMAD_PATH,MMAD_SHA,True)


def question(im,n,t):
    opts = t["Options"]
    assert list(opts)==list(string.ascii_uppercase[:len(opts)]) and t["Answer"] in opts
    k = t["type"]
    task = "Object Analysis" if k in ("Object Structure", "Object Details") else k
    assert task in TASKS
    prompt = "Question: "+t["Question"]+" \n"+"".join(f"{a}. {v}\n" for a,v in opts.items())
    return dict(id=f"{im}#q{n:03d}", task=task, original_task=k, prompt=prompt, answer=t["Answer"],
                options=list(opts.values()))


def unit(r):
    # Split together the same GoodsAD product and its other views.
    if r["source"] == "GoodsAD":
        return r["id"].rsplit("_",1)[0]
    return r["id"]


def geometry(b):
    w,h = b["width"],b["height"]
    rects = b["gt_boxes"]
    assert len(rects)>0 and all(0<=x<X<=w and 0<=y<Y<=h for x,y,X,Y in rects)
    return len(rects),max((X-x)*(Y-y)/(w*h) for x,y,X,Y in rects)


def main():
    rows = manifest()
    ann = load("mmad.json",ANNO)
    box = load("mmad_bbox.json",BOX)
    info = load("mmad_bbox_meta.json",META)
    inv = load(".verification/image_inventory.jsonl",INV,True)
    audit = load(".verification/asset_audit.json",AUDIT)
    check = (D/"SOURCE.sha256").read_bytes()
    assert sha(check) == FILE
    for line in check.decode().splitlines():
        h,file = line.split(maxsplit=1)
        if not file.endswith(".zip"):
            assert sha((D/file).read_bytes())==h
    assert info["source_mmad_sha256"]==ANNO and info["output_sha256"]==BOX
    assert audit["github_revision"] in MMAD and audit["hf_revision"] in MMAD
    assert audit["inventory_sha256"]==INV and audit["annotation_sha256"]==ANNO
    files = {a["id"]:a for a in inv}
    assert len(files)==len(inv)
    qids = set()
    assert list(ann)==[a["id"] for a in rows] and len(rows)==8366
    assert set(box)=={r["id"] for r in rows if r["status"]=="abnormal"}
    for r in rows:
        expired()
        im = r["id"]
        src = ann[im]
        assert r["questions"]==[question(im,i,q) for i,q in enumerate(src["conversation"],1)]
        assert r["unit"]==im and r["category"]==im.split("/")[1] and r["split"]=="mmad"
        assert r["source"]==("MVTec-AD" if im.startswith("DS-MVTec/") else im.split("/")[0])
        assert r["reference_id"]==src["random_templates"][0]
        for key,path,dig in (("id","image","sha256"),("reference_id","reference","reference_sha256")):
            f = files[r[key]]
            p = Path(r[path])
            assert f["sha256"]==r[dig] and p==D/"images"/r[key] and p.resolve().is_relative_to(D/"images")
            st = p.stat()
            assert (st.st_size,st.st_mtime_ns)==(f["bytes"],f["mtime_ns"])
        for q in r["questions"]:
            assert q["id"] not in qids
            qids.add(q["id"])
        if im in box:
            b = box[im]
            assert b["image_path"]==im and b["category"]==r["category"]
            assert b["random_templates"][0]==r["reference_id"]
            geometry(b)
    assert len(qids)==39670 and len(box)==5076
    assert sum(len(b["gt_boxes"]) for b in box.values())==10450
    tasksets = {r["id"]:{q["task"] for q in r["questions"]} for r in rows}
    pairs,stats,counts,formats = [],[],[],[]
    for src in ("all",*SOURCES):
        cur = [r for r in rows if src=="all" or r["source"]==src]
        truth = [box[r["id"]] for r in cur if r["id"] in box]
        questions = [q for r in cur for q in r["questions"]]
        for a,b in combinations_with_replacement(TASKS,2):
            group = [r for r in cur if {a,b}<=tasksets[r["id"]]]
            pairs.append(dict(source=src,task1=a,task2=b,images=len(group),groups=len({unit(r) for r in group}),
                              with_box=sum(r["id"] in box for r in group),
                              single_per_task=sum(all(sum(q["task"]==t for q in r["questions"])==1
                                                      for t in {a,b}) for r in group)))
        for task in TASKS:
            entries = [q for q in questions if q["task"]==task]
            counts.append(dict(source=src,task=task,questions=len(entries),**dict(Counter(q["answer"] for q in entries))))
        query = {r["sha256"] for r in cur}
        ref = {r["reference_sha256"] for r in cur}
        stats.append(dict(source=src,images=len(cur),groups=len({unit(r) for r in cur}),questions=len(questions),
                          distinct_sha=len(query),reference_sha=len(ref),overlap=len(ref&query),boxed=len(truth),
                          components=sum(len(b["gt_boxes"]) for b in truth),
                          full_box=sum(geometry(b)[1]==1 for b in truth),
                          multiple=sum(geometry(b)[0]>1 for b in truth),
                          small_largest=sum(geometry(b)[1]<=.01 for b in truth),
                          same_ref=sum(b["random_templates"][0]==b["similar_templates"][0] for b in truth),
                          all_defect=sum(set(TASKS[:5])<=tasksets[r["id"]] for r in cur)))
        comb = Counter(".".join(k for k,t in zip(SHORT,TASKS,strict=True) if t in tasksets[r["id"]]) for r in cur)
        formats.extend(dict(source=src,tasks=k,images=n) for k,n in sorted(comb.items()))
    table("population.csv",stats)
    table("tasksets.csv",formats)
    table("questions.csv",counts)
    table("pairs.csv",pairs)
    save("summary.json",dict(source=MMAD,manifest=MMAD_SHA,annotation=ANNO,bbox=BOX,meta=META,audit=AUDIT,
                             inventory=INV,checksums=FILE,aggregate=stats[0],
                             label_conflicts=len(audit["anomaly_detection_label_conflicts_vs_official_path"]),
                             missing_ad=audit["images_without_anomaly_detection_question"],
                             scope="all identities and options, image size/mtime and inventory, no image decode"))


if __name__ == "__main__":
    main()
