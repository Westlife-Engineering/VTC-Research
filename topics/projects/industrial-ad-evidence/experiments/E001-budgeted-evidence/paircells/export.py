"""Receipt integrity and direct CSV export, without raw per-image fields."""
from pathlib import Path
import csv,io,json
from hashlib import sha256
from kernels.export import verified

ROOT=Path(__file__).resolve().parents[1]/"results"
HERE=ROOT/"paircells"
ALLOW={"metrics","pairs","bands","folds","usage","by","areas","regions","edges","orders","factors","vertices"}


def main():
    lines=["# DINO79 · 运行索引","","|节点|Run|状态|时长 s|GPU h|","|---|---|---|---:|---:|"]
    ids=(HERE/"index.txt").read_text().splitlines()
    assert ids==sorted(set(ids))
    hrs=0.
    failures=0
    written=set()
    for uid in ids:
        meta=json.loads((ROOT/"runs"/(uid+".json")).read_text())
        assert meta["tag"].startswith("DINO79") and meta["run_id"]==uid
        assert meta["dataset_revision"]=="Real-IAD/Real-IAD@6713deac4c5fb286c2139b2d674258a25af5ddde"
        assert meta["model_revision"]=="facebook/dinov2-small@ed25f3a31f01632728cabb09d1542f84ab7b0056"
        assert meta["samples"]["sha256"]=="68442eb64411f7d400bba10ee4ef1346d56ebeffb21e449b4b488d7ccd5a4610"
        assert meta["environment"]["pip-freeze.txt"]=="972431c6d0f4996078ec2d6529adf75423a7071508a898c568e5c6ffb4810dc0"
        assert meta["split"]=="fit/extra/reservoir/trainfit/dev/visibility"
        assert meta["acceptance"]["wall_s"]<1800
        root=Path(meta["artifact_uri"])
        assert root.name==uid
        listing,=[i for i in meta["evidence"] if Path(i["uri"]).name=="artifacts.json"]
        files=json.loads(verified(root/"artifacts.json",listing))
        for name,r in files.items():
            verified(root/name,r)
        source=(root/"source.json").read_bytes()
        cfg=json.loads((root/"config.json").read_bytes())
        assert cfg["tag"]==meta["tag"] and cfg["source"]==sha256(source).hexdigest()
        for path,digest in json.loads(source).items():
            assert digest==sha256((root/"source"/path).read_bytes()).hexdigest()
        tag,status=meta["tag"],meta["status"]
        hrs+=meta["gpu_hours"]
        lines.append(f"|{tag}|[{uid}](../runs/{uid}.json)|{status}|{meta['acceptance']['wall_s']:.1f}|{meta['gpu_hours']:.5f}|")
        if status=="failed":
            failures+=1
            continue
        assert status=="passed"
        summary=json.loads((root/"summary.json").read_bytes())
        if summary.get("probe"):
            continue
        for name in files:
            if not name.endswith(".csv") or name[:-4] not in ALLOW:
                continue
            slug=("first_" if summary.get("first") else "")+name
            assert slug not in written
            written.add(slug)
            text=verified(root/name,files[name]).decode()
            reader=csv.DictReader(io.StringIO(text))
            assert set(reader.fieldnames).isdisjoint({"id","ids","group_id","file","path","file_sha256"})
            with (HERE/slug).open("w",newline="") as f:
                w=csv.DictWriter(f,fieldnames=reader.fieldnames,lineterminator="\n")
                w.writeheader()
                for row in reader:
                    w.writerow(row)
    lines.extend(["",f"共 {len(ids)} 个 Run，含失败 {failures} 个，共 {hrs:.5f} GPU h。",""])
    (HERE/"runs.md").write_text("\n".join(lines))
    print(sorted(written))

if __name__=="__main__":
    main()
