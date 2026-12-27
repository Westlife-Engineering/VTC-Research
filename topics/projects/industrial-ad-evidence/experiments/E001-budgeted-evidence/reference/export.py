"""Rebuild lightweight branch records from registered and verified local runs."""
import csv
import json
from hashlib import sha256
from pathlib import Path
import re

BASE = Path(__file__).resolve().parents[1]/"results"
OUT = BASE/"reference"


def verify(meta):
    root = Path(meta["artifact_uri"])
    body = (root/"artifacts.json").read_bytes()
    assert sha256(body).hexdigest()==next(e["sha256"] for e in meta["evidence"]
                                            if e["uri"]==str(root/"artifacts.json"))
    for name,info in json.loads(body).items():
        data = (root/name).read_bytes()
        assert len(data)==info["size_bytes"] and sha256(data).hexdigest()==info["sha256"]
    assert meta["acceptance"]["wall_s"]<1800
    if meta["status"]=="passed":
        return json.loads((root/"summary.json").read_bytes())


def main():
    runs = []
    for path in sorted((BASE/"runs").glob("*.json")):
        meta = json.loads(path.read_bytes())
        if re.match(r"^B0[1-9]-",meta.get("tag","")):
            runs.append((meta,verify(meta)))
    with (OUT/"runs.md").open("w") as f:
        print("# B01–B09 运行索引\n",file=f)
        print("表中秒数取调度器记录的原子实验耗时。原始文件在各 Run 的 artifact_uri，"
              "由 artifacts.json 核验内容和字节数。[导出程序](../../reference/export.py)重建此表和"
              "[各臂读数](arms.csv)、[策略复算](policies.csv)和[两路等权](mixing.csv)。\n",file=f)
        print("| 批次 | 记录 | 状态 | 秒 | GPU·h |\n|---|---|---|---:|---:|",file=f)
        for meta,_ in runs:
            key=meta["run_id"]
            print(f'| {meta["tag"]} | [{key[:15]}-{key[-6:]}](../runs/{key}.json) | {meta["status"]} | '
                  f'{meta["acceptance"]["wall_s"]:.2f} | {meta["gpu_hours"]:.5f} |',file=f)
        print(f'\n共 {len(runs)} 次，合计 {sum(m["gpu_hours"] for m,_ in runs):.5f} GPU·h。',file=f)
    with (OUT/"arms.csv").open("w") as f:
        w=csv.writer(f,lineterminator="\n")
        groups=["tiny","all","normal"]
        cols=["n","alarm","ties","added","removed","fixed_added","fixed_removed"]
        w.writerow(["tag","arm","threshold_source","auc","tiny_auc","threshold"]+
                   [k+"_"+g for k in cols for g in groups])
        for meta,d in runs:
            if not d or "arms" not in d:
                continue
            for k,a in sorted(d["arms"].items()):
                i=meta["tag"]
                w.writerow([i,k,"dev" if i.startswith("B01") else "fit",round(a["auc"],6),
                            round(a["tiny_auc"],6),a["threshold"]]+
                           [v[g] for v in (d["n"],a["alarm"],a["ties"],a["vs_stop"]["added"],
                                           a["vs_stop"]["removed"],a["fixed"]["added"],a["fixed"]["removed"])
                            for g in groups])
    with (OUT/"policies.csv").open("w") as f:
        w=csv.writer(f,lineterminator="\n")
        keys=["n_tiny","n_pos","n_neg","micro","tp","fp","micro_up","micro_down",
              "pos_up","pos_down","neg_up","neg_down","auc","cut"]
        w.writerow(["tag","product","route","threshold_source","arm","gate_calls",*keys])
        for meta,d in runs:
            tag=meta["tag"]
            if not d or tag[:3] not in ["B04","B06"]:
                continue
            subjects={d["product"]:d["routes"]} if "product" in d else d
            for p,entry in subjects.items():
                for route,r in entry.items():
                    views = {"fit":r["metrics"]} if tag.startswith("B04") else {k:r[k] for k in ["fit","same_dev"]}
                    calls=r["random"]["calls"] if "random" in r else r["calls"]
                    for label,a in views.items():
                        for arm,values in a.items():
                            w.writerow([tag,p,route,label,arm,calls,*[values.get(k,"") for k in keys]])


    with (OUT/"mixing.csv").open("w") as f:
        w=csv.writer(f,lineterminator="\n")
        w.writerow(["tag","product","route","threshold_source","arm","micro","tp","fp","auc"])
        for meta,d in runs:
            tag=meta["tag"]
            if not d or tag[:3] not in ["B08","B09"]:
                continue
            for p,sub in d.items():
                for route,arms in (sub.items() if tag.startswith("B08") else [("II",sub)]):
                    for a,entries in arms.items():
                        for b,v in entries.items():
                            arm,phase=(a,b) if tag.startswith("B08") else (b,a)
                            w.writerow([tag,p,route,phase,arm,v["micro"],v["tp"],v["fp"],v["auc"]])


if __name__=="__main__":
    main()
