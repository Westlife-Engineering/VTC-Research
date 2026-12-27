"""Receipt integrity and direct CSV export, without raw per-image fields."""
from pathlib import Path
import csv,io,json
from hashlib import sha256
from kernels.export import verified

ROOT=Path(__file__).resolve().parents[1]/"results"
HERE=ROOT/"crossdensity"
ALLOW={"placement","effects","means","checks","all_responses","all_movement","all_contrast","all_shift"}


def main():
    lines=["# NI · 运行索引","","|节点|Run|状态|时长 s|GPU h|","|---|---|---|---:|---:|"]
    ids=(HERE/"index.txt").read_text().splitlines()
    assert ids==sorted(set(ids))
    hrs=0.
    failures=0
    written=set()
    for uid in ids:
        meta=json.loads((ROOT/"runs"/(uid+".json")).read_text())
        assert meta["tag"].startswith(("NI01-","NI02-")) and meta["run_id"]==uid
        assert meta["dataset_revision"]=="jiang-cc/MMAD@13e5c0e403fb9c9a09babfab20027bc03736fb97+jam-cc/MMAD@49db95b39b49acd344c7b915d0b422b09d303102"
        assert meta["model_revision"]=="liuhaotian/llava-v1.5-7b@4481d270cc22fd5c4d1bb5df129622006ccd9234+openai/clip-vit-large-patch14-336@ce19dc912ca5cd21c8a653c79e251e808ccabcd1"
        assert meta["samples"]["sha256"]=="7f66fdda6f3d3e8c872dd7f56e6339b00ce26344c823141fe5ae939ec0acd24b"
        assert meta["environment"]["pip-freeze.txt"]=="972431c6d0f4996078ec2d6529adf75423a7071508a898c568e5c6ffb4810dc0"
        assert meta["split"]=="mmad"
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
        if tag in ("NI01-pilot","NI01-rest","NI02-pilot","NI02-rest"):
            freeze=sha256((root/"pip-freeze-effective.txt").read_bytes()).hexdigest()
            assert freeze==summary["freeze"]=="7dccbec1d1b55b58ed79a1032432e2f2650efbce0337ebbcdf4d4dbcf0c88a79"
            assert summary["env"]["transformers"]=="4.40.2"
            assert len(cfg["env"]["CUDA_VISIBLE_DEVICES"].split(","))==2
        for name in files:
            if not name.endswith(".csv") or name[:-4] not in ALLOW:
                continue
            slug=name
            assert slug not in written
            written.add(slug)
            text=verified(root/name,files[name]).decode()
            reader=csv.DictReader(io.StringIO(text))
            assert set(reader.fieldnames).isdisjoint({"id","ids","group_id","file","path","file_sha256","uid","rank"})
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
