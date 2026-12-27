"""Audit retained DINO45 receipts and copy compact summaries, without new simulation."""
import csv
from hashlib import sha256
import io,json
from pathlib import Path
from kernels.export import verified

HERE=Path(__file__).resolve().parents[1]/"results"/"shiftlight"


def main():
    runs=(HERE/"index.txt").read_text().splitlines()
    assert runs==sorted(set(runs))
    lines=["# DINO45 · 运行索引","","|节点|Run|状态|时长 s|GPU h|","|---|---|---|---:|---:|"]
    hours=0.;failed=0
    for run in runs:
        meta=json.loads((HERE.parent/"runs"/(run+".json")).read_text())
        tag=meta["tag"]
        root=Path(meta["artifact_uri"])
        assert root.name==run==meta["run_id"] and tag.startswith("DINO45")
        assert meta["dataset_revision"]=="MVTec-AD-2@P0-13d63d8f+P2b-ea3732f7"
        assert meta["samples"]["sha256"]=="872e665cf01aab6a4f2d6260cd09386d465844a3cf711877ecff8aa5e6c3b63d"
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
        if not tag.startswith(("DINO45b-score","DINO45b-drift","DINO45c-score")):
            continue
        for name in files:
            if not name.endswith(".csv"):
                continue
            if name in ("records.csv","pair.csv","donor_light.csv"):
                continue
            target=HERE/name
            rows=list(csv.DictReader(io.StringIO(raw(name).decode())))
            if name=="lights.csv":
                rows=[x for x in rows if x["shape"]=="circle" and x["arm"] in
                      ("588","b11","b12","live98","live392","gate","regGate","hold_gate","hold_regGate")]
            with target.open("w",newline="") as f:
                out=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator="\n")
                out.writeheader()
                for row in rows:
                    for k,v in row.items():
                        if "." in v:
                            try:
                                row[k]=str(round(float(v),6))
                            except ValueError:
                                pass
                    out.writerow(row)
    lines.extend(["",f"共 {len(runs)} 个 Run，失败 {failed} 个，共 {hours:.5f} GPU h。",""])
    (HERE/"runs.md").write_text("\n".join(lines))
if __name__=="__main__":
    main()
