"""Audit retained D32 receipts and copy compact summaries, without new simulation."""
import csv
from hashlib import sha256
import io,json
from pathlib import Path
from kernels.export import verified

HERE=Path(__file__).resolve().parents[1]/"results"/"congestion"


def main():
    runs=(HERE/"index.txt").read_text().splitlines()
    assert runs==sorted(set(runs))
    lines=["# DINO32 · 运行索引","","|节点|Run|状态|时长 s|GPU h|","|---|---|---|---:|---:|"]
    hours=0.;failed=0
    for run in runs:
        meta=json.loads((HERE.parent/"runs"/(run+".json")).read_text())
        tag=meta["tag"]
        root=Path(meta["artifact_uri"])
        assert root.name==run==meta["run_id"] and tag.startswith("D32")
        elapsed=meta["acceptance"]["wall_s"]
        assert elapsed<1800
        status=meta["status"]
        hours+=meta["gpu_hours"]
        lines.append(f"|{tag}|[{run}](../runs/{run}.json)|{status}|{elapsed:.1f}|{meta['gpu_hours']:.5f}|")
        records={Path(r["uri"]).name:r for r in meta["evidence"]}
        files=json.loads(verified(root/"artifacts.json",records["artifacts.json"]))
        def raw(name):
            return verified(root/name,files[name])
        for name in files:
            raw(name)
        cfg=json.loads(raw("config.json"))
        assert cfg["source"]==sha256(raw("source.json")).hexdigest() and cfg["tag"]==tag
        for path,digest in json.loads(raw("source.json")).items():
            assert sha256((root/"source"/path).read_bytes()).hexdigest()==digest
        if status=="failed":
            failed+=1
            continue
        assert status=="passed"
        info=json.loads(raw("summary.json"))
        if tag.startswith("D32c") and "audit" in tag:
            assert info["checks"]==46372 and info["n"]==15
            for name in ("summary","by","compare","hardware"):
                (HERE/("live-"+name+".csv")).write_bytes(raw(name+".csv"))
        if tag[3] in "bdefg":
            node=tag[3]
            post="actual" in tag
            prefix={"b":"base","d":"strip","e":"route","f":"adjacent","g":"smooth"}[node]+("-new" if post else "")
            keys=("summary","by","paired") if node=="b" else ("summary","by")
            for name in keys:
                items=list(csv.DictReader(io.StringIO(raw(name+".csv").decode())))
                if name=="summary":
                    assert len(items)==info["n"]
                with (HERE/(prefix+"-"+name+".csv")).open("w",newline="") as f:
                    out=csv.DictWriter(f,fieldnames=list(items[0]),lineterminator="\n")
                    out.writeheader()
                    for item in items:
                        if name=="by" and item["stream"]!="one_1000":
                            continue
                        out.writerow(item)
    lines.extend(["",f"共 {len(runs)} 个 Run，失败 {failed} 个，共 {hours:.5f} GPU h。",""])
    (HERE/"runs.md").write_text("\n".join(lines))
if __name__=="__main__":
    main()
