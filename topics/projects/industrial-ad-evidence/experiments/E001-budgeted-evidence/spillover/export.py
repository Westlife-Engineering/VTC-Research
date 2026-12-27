"""Receipt integrity and direct CSV export, without raw per-image fields."""
from pathlib import Path
import csv,io,json
from hashlib import sha256
from kernels.export import verified

ROOT=Path(__file__).resolve().parents[1]/"results"
HERE=ROOT/"spillover"
ALLOW={"total","by","position","spread","paired","broad","shifts","extended","contrasts","conditions","bias","natural","products","comparisons","lengths","mapping","populations","margins","margin_ci","margin_products"}


def main():
    lines=["# MC · 运行索引","","|节点|Run|状态|时长 s|GPU h|","|---|---|---|---:|---:|"]
    ids=(HERE/"index.txt").read_text().splitlines()
    assert ids==sorted(set(ids))
    hrs=0.
    failures=0
    written=set()
    for uid in ids:
        meta=json.loads((ROOT/"runs"/(uid+".json")).read_text())
        assert meta["tag"].startswith(("MC01","MC02","MC03")) and meta["run_id"]==uid
        assert meta["dataset_revision"]=="Real-IAD/Real-IAD@6713deac4c5fb286c2139b2d674258a25af5ddde"
        assert meta["model_revision"]=="Qwen/Qwen2.5-VL-3B-Instruct@66285546d2b821cf421d4f5eb2576359d3770cd3"
        assert meta["samples"]["sha256"]=="e0b09fdcc0675cb75141972af6db52241799083edd3effbf43cec4b85b206581"
        assert meta["environment"]["pip-freeze.txt"]=="972431c6d0f4996078ec2d6529adf75423a7071508a898c568e5c6ffb4810dc0"
        assert meta["split"]==("extra/trainfit/dev/visibility" if meta["tag"].startswith("MC03") else "extra8+trainfit-only")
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
            slug=("sum_"+name if tag=="MC02-score" and name in ("extended.csv","conditions.csv") else name)
            if tag=="MC02-score" and name in ("bias.csv","contrasts.csv"):
                continue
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
