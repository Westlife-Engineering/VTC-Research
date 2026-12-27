"""Audit retained DINO69 receipts and copy compact summaries, without new simulation."""
import csv
from hashlib import sha256
import io,json
from pathlib import Path
from kernels.export import verified

HERE=Path(__file__).resolve().parents[1]/"results"/"lateexit"


def main():
    runs=(HERE/"index.txt").read_text().splitlines()
    assert runs==sorted(set(runs))
    lines=["# DINO69、DINO68d/e · 运行索引","","|节点|Run|状态|时长 s|GPU h|","|---|---|---|---:|---:|"]
    hours=0.;failed=0
    for run in runs:
        meta=json.loads((HERE.parent/"runs"/(run+".json")).read_text())
        tag=meta["tag"]
        root=Path(meta["artifact_uri"])
        assert root.name==run==meta["run_id"] and tag.startswith(("DINO69","DINO68d","DINO68e"))
        assert meta["dataset_revision"]=="Real-IAD/Real-IAD@6713deac4c5fb286c2139b2d674258a25af5ddde"
        assert meta["samples"]["sha256"]=="68442eb64411f7d400bba10ee4ef1346d56ebeffb21e449b4b488d7ccd5a4610"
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
        assert meta["split"]=="fit/extra/reservoir/trainfit/dev/visibility"
        assert meta["environment"]["pip-freeze.txt"]=="972431c6d0f4996078ec2d6529adf75423a7071508a898c568e5c6ffb4810dc0"
        assert meta["model_revision"]=="facebook/dinov2-small@ed25f3a31f01632728cabb09d1542f84ab7b0056"
        info=json.loads(raw("summary.json"))
        for name in files:
            if name not in {k+".csv" for k in ("fixed","summary","paired","products","folds","headroom","macro",
                     "scenario","setup","actions","actions_by","complexity","tickets","tickets_paired","schedule","schedule_pairs",
                     "schedule_products","schedule_static","schedule_folds","schedule_timing","supports","contrasts")}:
                continue
            if tag.startswith("DINO69a") and name=="folds.csv":
                continue
            target=HERE/(("live_" if tag.startswith("DINO69c") else "schedule_live_" if tag.startswith("DINO68e") else "")+name)
            rows=list(csv.DictReader(io.StringIO(raw(name).decode())))
            assert all(key not in rows[0] for key in ("id","ids","pixels","filename","group_id"))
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
