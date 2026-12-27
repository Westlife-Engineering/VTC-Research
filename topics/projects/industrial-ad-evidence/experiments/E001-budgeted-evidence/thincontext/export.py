"""Validate receipts and the saved source snapshots before copying compact reports."""
from hashlib import sha256
import json
from pathlib import Path
from kernels.export import verified

HERE=Path(__file__).resolve().parents[1]/"results"/"thincontext"


def main():
    ids=(HERE/"index.txt").read_text().splitlines()
    assert ids==sorted(set(ids))
    index=["# DINO20 · 运行登记","","|节点|Run|状态|墙时 s|GPU h|","|---|---|---|---:|---:|"]
    hours=0.; largest=0.; failed=0
    scanned=[]
    for run in ids:
        meta=json.loads((HERE.parent/"runs"/(run+".json")).read_bytes())
        tag=meta["tag"]
        root=Path(meta["artifact_uri"])
        assert tag.startswith("DINO20") and root.name==meta["run_id"]==run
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
        if tag=="DINO20a-pilot":
            assert len(s["checked"])==4 and all(r["blocks"]==12 and r["bits"] for r in s["checked"])
            (HERE/"pilot.csv").write_bytes(raw("summary.csv"))
        if tag=="DINO20d-pilot":
            assert len(s["checked"])==4
            (HERE/"groups-pilot.csv").write_bytes(raw("summary.csv"))
        if tag in ("DINO20b-compare","DINO20e-groups"):
            assert s["requests"]==1072*len(s["plans"])
            scanned.append(run)
        if tag=="DINO20c-audit":
            assert s["source"] in scanned and s["events"]==1072*len(s["arms"])
            assert s["max_native_map"]<2e-6 and s["max_score_error"]<2e-6
            for name in ("all.csv","paired.csv","products.csv","phase.csv","by_phase.csv"):
                (HERE/name).write_bytes(raw(name))
        if tag=="DINO20f-audit":
            assert s["source"] in scanned and s["events"]==1072*len(s["arms"])
            assert s["max_native_map"]<2e-6 and s["max_score_error"]<2e-6
            for name in ("all.csv","paired.csv","products.csv","bridge.csv"):
                (HERE/("groups-"+name)).write_bytes(raw(name))
        if tag=="DINO20g-remove":
            assert len(s["checks"])==4 and len(s["arms"])==7
            scanned.append(run)
            (HERE/"remove-samples.csv").write_bytes(raw("samples.csv"))
        if tag=="DINO20h-score":
            assert s["source"] in scanned and s["dev"]==506 and len(s["arms"])==7
            for name in ("all.csv","paired.csv","products.csv"):
                (HERE/("remove-"+name)).write_bytes(raw(name))
    index.extend(["",f"总计 {len(ids)} 个 Run，失败 {failed}，{hours:.5f} GPU h，最长 {largest:.1f} s。",""])
    (HERE/"runs.md").write_text("\n".join(index))


if __name__=="__main__":
    main()
