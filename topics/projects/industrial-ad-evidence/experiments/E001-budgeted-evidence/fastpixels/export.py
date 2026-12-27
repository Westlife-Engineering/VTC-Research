"""Validate receipts and the saved source snapshots before copying compact reports."""
import csv
from hashlib import sha256
import json
from pathlib import Path
from kernels.export import verified

HERE=Path(__file__).resolve().parents[1]/"results"/"fastpixels"


def main():
    ids=(HERE/"index.txt").read_text().splitlines()
    assert ids==sorted(set(ids))
    index=["# T6 · 运行登记","","|节点|Run|状态|墙时 s|GPU h|","|---|---|---|---:|---:|"]
    setup=[]
    hours=0.; largest=0.; failed=0
    probes=[]
    for run in ids:
        meta=json.loads((HERE.parent/"runs"/(run+".json")).read_bytes())
        tag=meta["tag"]
        root=Path(meta["artifact_uri"])
        assert tag.startswith("T6") and root.name==meta["run_id"]==run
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
        if tag.startswith("T6a-"):
            probes.append(sha256(raw("checks.json")).hexdigest())
            assert s["checks"]==64 and s["changed"]==0
            setup.append(dict(tag=tag,uuid=cfg["hardware"]["uuid"],probe_s=s["setup_s"]))
        if tag=="T6b-check":
            assert s["requests"]==4048 and s["n"]==506
            assert all(not v for r in s["different"].values() for v in r.values())
            obj=json.loads(raw("environment.json"))
            (HERE/"environment.json").write_bytes(raw("environment.json"))
        if tag.startswith("T6c-"):
            assert s["calls"]==25728
            setup.append(dict(tag=tag,uuid=cfg["hardware"]["uuid"],**{k:v for k,v in s.items() if k.endswith("_ms")}))
        if tag.startswith("T6e-"):
            for path in files:
                if path.endswith(".csv"):
                    (HERE/path).write_bytes(raw(path))
    assert len(set(probes))<=1
    index.extend(["",f"共 {len(ids)} 个 Run，失败 {failed}，合计 {hours:.5f} GPU h，最长 {largest:.1f} s。",""])
    (HERE/"runs.md").write_text("\n".join(index))
    if setup:
        with (HERE/"setup.csv").open("w",newline="") as f:
            table=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for r in setup for k in r)),lineterminator="\n")
            table.writeheader()
            table.writerows(setup)


if __name__=="__main__":
    main()
