"""Validate receipts and the saved source snapshots before copying compact reports."""
from hashlib import sha256
import json
from pathlib import Path
from kernels.export import verified

HERE=Path(__file__).resolve().parents[1]/"results"/"boundbank"


def main():
    ids=(HERE/"index.txt").read_text().splitlines()
    assert ids==sorted(set(ids))
    index=["# DINO15 · 运行登记","","|节点|Run|状态|墙时 s|GPU h|","|---|---|---|---:|---:|"]
    hours=0.; largest=0.; failed=0
    scanned=[]
    for run in ids:
        meta=json.loads((HERE.parent/"runs"/(run+".json")).read_bytes())
        tag=meta["tag"]
        root=Path(meta["artifact_uri"])
        assert tag.startswith("DINO15") and root.name==meta["run_id"]==run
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
        if tag.startswith("DINO15a-"):
            assert s["side"] in (784,896) and s["requests"]==7084
            assert s["max_error"]<2e-6 and s["gap"]<s["margin"]
            scanned.append(run)
        if tag.startswith("DINO15b-"):
            assert {d["run"] for d in s["audited"]}==set(scanned)
            assert len({d["uuid"] for d in s["audited"]})==1
            assert all(d["total"]==7756 for d in s["audited"])
            for name in ("all.csv","paired.csv","products.csv","setup.csv"):
                (HERE/name).write_bytes(raw(name))
    index.extend(["",f"总计 {len(ids)} 个 Run，失败 {failed}，{hours:.5f} GPU h，最长 {largest:.1f} s。",""])
    (HERE/"runs.md").write_text("\n".join(index))


if __name__=="__main__":
    main()
