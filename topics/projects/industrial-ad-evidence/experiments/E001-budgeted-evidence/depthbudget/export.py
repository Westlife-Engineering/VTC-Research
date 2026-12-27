"""Audit retained D36 receipts and copy compact summaries, without new simulation."""
import csv
from hashlib import sha256
import io,json
from pathlib import Path
from kernels.export import verified

HERE=Path(__file__).resolve().parents[1]/"results"/"depthbudget"


def main():
    runs=(HERE/"index.txt").read_text().splitlines()
    assert runs==sorted(set(runs))
    lines=["# DINO36 · 运行索引","","|节点|Run|状态|时长 s|GPU h|","|---|---|---|---:|---:|"]
    hours=0.;failed=0
    for run in runs:
        meta=json.loads((HERE.parent/"runs"/(run+".json")).read_text())
        tag=meta["tag"]
        root=Path(meta["artifact_uri"])
        assert root.name==run==meta["run_id"] and tag.startswith("D36")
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
        select={"D36a":("summary",),"D36c":("summary",),"D36e":("choice","swaps"),
                "D36g":("summary","by"),"D36i":("summary","by")}
        fields=select.get(tag.split("-")[0],())
        if "audit" in tag:
            fields=("summary","account","paired","by","scenario","setup") if tag.startswith("D36d") else (
                    "summary","by","paired","scenario","setup")
            assert info["events"]==1072*info["arms"] and info["items"]==506
        for name in fields:
            f=raw(name+".csv")
            rows=list(csv.DictReader(io.StringIO(f.decode())))
            if name=="summary":
                assert len(rows)==info["arms"]
            if name=="paired" and tag.startswith("D36d"):
                side=str(info["target"])
                rows=[v for v in rows if v["ref"].startswith(side+".far32.") and v["ref"].endswith(".only.fixed")]
            dest=tag.replace("d-audit","d-").replace("-audit","")+"-"+name+".csv"
            with (HERE/dest).open("w",newline="") as out:
                w=csv.DictWriter(out,fieldnames=list(rows[0]),lineterminator="\n")
                w.writeheader()
                w.writerows(rows)
    lines.extend(["",f"共 {len(runs)} 个 Run，失败 {failed} 个，共 {hours:.5f} GPU h。",""])
    (HERE/"runs.md").write_text("\n".join(lines))
if __name__=="__main__":
    main()
