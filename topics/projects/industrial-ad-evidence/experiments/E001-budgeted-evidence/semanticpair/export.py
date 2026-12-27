"""Validate receipts and the saved source snapshots before copying compact reports."""
from hashlib import sha256
import csv
import io
import json
from pathlib import Path
from kernels.export import verified

HERE=Path(__file__).resolve().parents[1]/"results"/"semanticpair"


def main():
    ids=(HERE/"index.txt").read_text().splitlines()
    assert ids==sorted(set(ids))
    index=["# C11–17 · 运行登记","","|节点|Run|状态|墙时 s|GPU h|","|---|---|---|---:|---:|"]
    hours=0.; largest=0.; failed=0
    scanned=[]
    for run in ids:
        meta=json.loads((HERE.parent/"runs"/(run+".json")).read_bytes())
        tag=meta["tag"]
        root=Path(meta["artifact_uri"])
        assert tag.startswith(("C11","C12","C13","C14","C15","C16","C17")) and root.name==meta["run_id"]==run
        elapsed=meta["acceptance"]["wall_s"]
        assert elapsed<1800
        largest=max(largest,elapsed)
        hours+=meta["gpu_hours"]
        status=meta["status"]
        index.append(f"|{tag}|[{run}](../runs/{run}.json)|{status}|{elapsed:.1f}|{meta['gpu_hours']:.5f}|")
        records={Path(x["uri"]).name:x for x in meta["evidence"]}
        files=json.loads(verified(root/"artifacts.json",records["artifacts.json"]))
        def raw(name):
            return verified(root/name,files[name])
        for name in files:
            raw(name)
        cfg=json.loads(raw("config.json"))
        assert cfg["tag"]==tag and cfg["source"]==sha256(raw("source.json")).hexdigest()
        for rel,value in json.loads(raw("source.json")).items():
            assert sha256((root/"source"/rel).read_bytes()).hexdigest()==value
        if status=="failed":
            failed+=1
            continue
        assert status=="passed"
        s=json.loads(verified(root/"summary.json",records["summary.json"]))
        def selected(name,prefix,keep):
            rows=list(csv.DictReader(io.StringIO(raw(name).decode())))
            with (HERE/(prefix+name)).open("w",newline="") as stream:
                writer = csv.DictWriter(stream,fieldnames=list(rows[0]),lineterminator="\n")
                writer.writeheader()
                writer.writerows(r for r in rows if keep(r))
        if tag.startswith(("C11a","C11c-cross","C11d-confirm")) or (tag.startswith("C11e-") and "queries" in s):
            assert s["checks"]>0
            scanned.append(run)
        if tag in ("C11b-select","C11b2-select"):
            assert s["source"] in scanned
            prefix = "card-" if tag=="C11b-select" else "split-"
            (HERE/(prefix+"panel.csv")).write_bytes(raw("panel.csv"))
            selected("cross.csv",prefix,lambda r:r["product"]=="all")
        if tag.startswith("C11b3-pair"):
            (HERE/"paired-panel.csv").write_bytes(raw("panel.csv"))
        if tag.startswith(("C11c-score","C11d-score")):
            prefix="label-" if tag.startswith("C11c") else "confirm-"
            assert s["source"] in scanned
            for name in ("cross.csv","terms.csv","gates.csv"):
                (HERE/(prefix+name)).write_bytes(raw(name))
        if tag.startswith("C11e-score") and not s["partial"]:
            assert len(s["runs"])==6 and set(s["runs"])<=set(scanned)
            for name in s["panels"]:
                keep = lambda r: r["product"]=="all"
                if name in ("binding","direct","answers","paired","joint"):
                    keep = lambda r: True
                selected(name+".csv","vis-",keep)
        if tag.startswith("C12a-"):
            assert s["checks"]==4 and s["n"]==506
            scanned.append(run)
        if tag.startswith("C12b-"):
            assert s["source"] in scanned
            for name in ("panel.csv","joint.csv","thresholds.csv"):
                (HERE/("choice-"+name)).write_bytes(raw(name))
        if tag.startswith("C12c-"):
            assert s["source"] in scanned and s["same"] and s["checks"]==s["n"]*len(s["arms"])
            (HERE/"choice-times.csv").write_bytes(raw("times.csv"))
        if tag.startswith("C13a-"):
            assert s["source"] in scanned
            scanned.append(run)
        if tag.startswith("C13b-"):
            assert s["run"] in scanned and s["n"]==275
            for name in ("panel.csv","effects.csv"):
                (HERE/("box-"+name)).write_bytes(raw(name))
        if tag.startswith("C13c-cross"):
            assert s["run"] in scanned
            scanned.append(run)
        if tag.startswith("C13c-score"):
            assert s["source"] in scanned
            for name in ("panel.csv","effects.csv","shuffle.csv"):
                (HERE/("anchor-"+name)).write_bytes(raw(name))
        if tag.startswith("C13d-area"):
            assert s["source"] in scanned
            scanned.append(run)
        if tag.startswith("C13d-score"):
            assert s["source"] in scanned
            for name in ("panel.csv","effects.csv","ties.csv","axis.csv"):
                (HERE/("area-"+name)).write_bytes(raw(name))
        if tag.startswith("C13e-offset"):
            assert s["source"] in scanned
            scanned.append(run)
        if tag.startswith("C13e-score"):
            assert s["run"] in scanned
            for name in ("motions.csv","geometry.csv","matched.csv"):
                (HERE/("offset-"+name)).write_bytes(raw(name))
        if tag.startswith("C14a-"):
            assert s["n"]==506 and s["parents"][1] in scanned and s["parents"][2] in scanned
            scanned.append(run)
        if tag.startswith("C14c-"):
            assert s["source"] in scanned and s["checks"]==2*5*3*8*516
            (HERE/"dino-cpu.csv").write_bytes(raw("cpu.csv"))
        if tag.startswith("C14b-"):
            assert s["source"] in scanned
            for name in ("panel.csv","geometry.csv","contrasts.csv","peak.csv","alerts.csv"):
                (HERE/("dino-"+name)).write_bytes(raw(name))
        if tag.startswith("C14d-route"):
            assert s["source"] in scanned and s["n"]==506
            for name in ("policies.csv","matched.csv","by.csv"):
                (HERE/("route-"+name)).write_bytes(raw(name))
        if tag=="C15a-freeze":
            assert s["n"]==506 and s["source"] in scanned
            scanned.append(run)
        if tag=="C15b-score":
            assert s["n"]==506 and s["source"] in scanned
            for name in ("coverage.csv","ideal.csv"):
                (HERE/("cert-"+name)).write_bytes(raw(name))
        if tag in ("C15c-time","C15d-rgb"):
            assert not s["pilot"] and s["source"] in scanned
            assert s["checks"]==len(s["arms"])*(506*2+(96 if tag=="C15c-time" else 0))
            scanned.append(run)
            for name in ("times.csv","setup.csv"):
                (HERE/(("cert-" if tag=="C15c-time" else "rgb-")+name)).write_bytes(raw(name))
        if tag in ("C15c-audit","C15d-audit"):
            assert s["source"] in scanned and s["n"]==506
            if tag=="C15d-audit":
                assert s["checks"]==506*24 and s["positive"]==275
                for name in ("rgb-quality.csv","rgb-flags.csv","rgb-ties.csv"):
                    (HERE/name).write_bytes(raw(name))
            for name in ("paired.csv","phase.csv"):
                (HERE/(("cert-" if tag=="C15c-audit" else "rgb-")+name)).write_bytes(raw(name))
        if tag=="C15e-ties":
            assert s["n"]==1012 and s["gpu"] in scanned
            assert all(not row["sets"] and not row["changed"] for v in s["sides"].values()
                       for row in v["flips"].values())
            scanned.append(run)
        if tag=="C15e-score":
            assert s["n"]==275 and s["source"] in scanned
            for name in ("tie-panel.csv","tie-draws.csv","tie-limits.csv"):
                (HERE/name).write_bytes(raw(name))
        if tag=="C16a-freeze":
            assert s["counts"]==[506,156,168,53,237] and s["boxes"] in scanned
            scanned.append(run)
        if tag.startswith("C16b-"):
            assert s["source"] in scanned
            if tag=="C16b-score":
                assert s["tiny_far"]==29 and s["n"]==506
                for name in ("outcomes.csv","products.csv"):
                    (HERE/("review-"+name)).write_bytes(raw(name))
                scanned.append(run)
            else:
                assert tag=="C16b-quota" and s["job"] in scanned
                (HERE/"review-quota.csv").write_bytes(raw("quota.csv"))
        if tag=="C16c-mix":
            assert s["source"] in scanned and s["checks"]==12798
            scanned.append(run)
        if tag=="C16c-score":
            assert s["prior"] in scanned and s["job"] in scanned and s["saved"]==14
            for name in ("hybrid.csv","shares.csv","attribution.csv","centers.csv"):
                (HERE/("review-"+name)).write_bytes(raw(name))
        if tag=="C16d-b3":
            assert s["n"]==774 and s["layer"]==3
            scanned.append(run)
        if tag=="C16d2-local":
            assert s["cache"] in scanned and s["plan"] in scanned
            scanned.append(run)
        if tag=="C16d-score":
            assert s["job"] in scanned and s["n"]==108 and s["far"]==29
            (HERE/"review-local.csv").write_bytes(raw("local.csv"))
            (HERE/"review-local-by.csv").write_bytes(raw("by.csv"))
        if tag=="C16e-angle":
            assert s["source"] in scanned and s["draws"]==4096
            (HERE/"review-angle.csv").write_bytes(raw("angle.csv"))
        if tag=="C16e-rgb":
            assert not s["pilot"] and s["checks"]==1072*len(s["arms"]) and s["frozen"] in scanned
            scanned.append(run)
        if tag.startswith("C16e-audit"):
            assert s["source"] in scanned and s["n"]==506
            for name in ("timing.csv","by.csv","pairs.csv","scenarios.csv","setup.csv"):
                (HERE/("live-"+name)).write_bytes(raw(name))
        if tag=="C17a-b3":
            assert s["n"]==1012 and s["slots"]==18
            scanned.append(run)
        if tag=="C17b-pos":
            assert s["n"]==2530 and s["cache"] in scanned and s["low"] in scanned
            scanned.append(run)
        if tag=="C17c-score":
            assert s["source"] in scanned and s["arms"]==57 and s["tiny"]==213
            for name in ("summary.csv","by.csv","compare.csv","paired.csv"):
                (HERE/("fair-"+name)).write_bytes(raw(name))
            scanned.append(run)
        if tag.startswith("C17d") and "rgb" in tag:
            assert not s["pilot"] and s["checks"]==1072*len(s["arms"]) and s["frozen"] in scanned
            scanned.append(run)
        if tag.startswith("C17d") and "audit" in tag:
            assert s["source"] in scanned and s["n"]==506
            for name in ("timing.csv","by.csv","pairs.csv","scenarios.csv","setup.csv"):
                (HERE/("fair-live-"+name)).write_bytes(raw(name))
        if tag=="C17e-law":
            assert s["score"] in scanned and s["n"]==30
            for name in ("summary.csv","by.csv"):
                (HERE/("fair-law-"+name)).write_bytes(raw(name))
    index.extend(["",f"总计 {len(ids)} 个 Run，失败 {failed}，{hours:.5f} GPU h，最长 {largest:.1f} s。",""])
    (HERE/"runs.md").write_text("\n".join(index))


if __name__=="__main__":
    main()
