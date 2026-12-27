"""Recheck snapshots, artifacts and evidence, then publish only aggregate NQ tables."""
import csv,io,json
from hashlib import sha256
from pathlib import Path

from kernels.export import RESULT,verified

OUT=RESULT/"repairqa"
ALLOW={"check","repair","tasks","moves","rank","rankdiff","cost",
       "action","actdiff","actrank","actrankdiff","actprompt","anchor","tally",
       "isolate","isotasks","isocheck","isofixed"}


def verify(meta):
    assert meta["dataset_revision"]=="jiang-cc/MMAD@13e5c0e403fb9c9a09babfab20027bc03736fb97+jam-cc/MMAD@49db95b39b49acd344c7b915d0b422b09d303102"
    assert meta["model_revision"]=="Qwen/Qwen2.5-VL-7B-Instruct@cc594898137f460bfe9f0759e9844b3ce807cfb5"
    assert meta["samples"]["sha256"]=="7f66fdda6f3d3e8c872dd7f56e6339b00ce26344c823141fe5ae939ec0acd24b"
    assert meta["environment"]["pip-freeze.txt"]=="972431c6d0f4996078ec2d6529adf75423a7071508a898c568e5c6ffb4810dc0"
    assert meta["split"]=="mmad" and meta["acceptance"]["wall_s"]<1800
    root=Path(meta["artifact_uri"])
    assert root.name==meta["run_id"]
    listing,=[i for i in meta["evidence"] if Path(i["uri"]).name=="artifacts.json"]
    files=json.loads(verified(root/"artifacts.json",listing))
    for name,r in files.items():
        verified(root/name,r)
    source=(root/"source.json").read_bytes()
    cfg=json.loads((root/"config.json").read_bytes())
    assert cfg["tag"]==meta["tag"] and cfg["source"]==sha256(source).hexdigest()
    for path,digest in json.loads(source).items():
        assert digest==sha256((root/"source"/path).read_bytes()).hexdigest()
    assert cfg["launch"]==meta["command"] and cfg["parent_run_ids"]==meta["parent_run_ids"]
    assert (root/"run.json").read_bytes()==(RESULT/"runs"/(meta["run_id"]+".json")).read_bytes()
    attempt=json.loads((root/"attempt.json").read_bytes())
    assert attempt["status"]==meta["status"] and attempt["start"]==meta["acceptance"]["started"]
    for k in ("exit_code","reason","wall_s"):
        assert attempt[k]==meta["acceptance"][k]
    if meta["tag"]=="NQ03-read7":
        assert attempt["status"]=="incomplete" and attempt["exit_code"] is None
    if meta["tag"]=="NQ03-read7-r1":
        prior=root.parent/cfg["parent_run_ids"][-1]
        old=json.loads((prior/"run.json").read_bytes())
        assert old["tag"]=="NQ03-read7" and old["status"]=="incomplete"
        assert old["parent_run_ids"]==cfg["parent_run_ids"][:-1]
        source0=json.loads((prior/"source.json").read_bytes())
        for name in ("repairqa/isolate_read.py","repairqa/visibility.py","repairqa/control.py","repairqa/isolate.py"):
            assert source0[name]==json.loads(source)[name]
    gpu=cfg["env"]["CUDA_VISIBLE_DEVICES"]
    assert (len(gpu.split(","))==2 and meta["gpu_hours"]>0) if gpu else not meta["gpu_hours"]
    return root,files


def main():
    ids=(OUT/"index.txt").read_text().splitlines()
    assert ids==sorted(set(ids))
    lines=["# NQ · 运行索引","","gpu39。每条登记含调用、模型与清单版本、依赖和仓外凭据。",
           "","|节点|Run|状态|时长 s|GPU h|","|---|---|---|---:|---:|"]
    hours=0.
    failures=0
    written=set()
    for uid in ids:
        entry=json.loads((RESULT/"runs"/(uid+".json")).read_bytes())
        tag,status=entry["tag"],entry["status"]
        assert tag.startswith(("NQ01-","NQ02-","NQ03-")) and entry["run_id"]==uid
        root,manifest=verify(entry)
        hours+=entry["gpu_hours"]
        lines.append(f"|{tag}|[{uid}](../runs/{uid}.json)|{status}|{entry['acceptance']['wall_s']:.1f}|{entry['gpu_hours']:.5f}|")
        if status in ("failed","incomplete"):
            failures+=1
            continue
        assert status=="passed"
        if tag=="NQ01-score7":
            lines[-1]=lines[-1].replace("|passed|","|通过后撤回|")
            continue
        for name,file in manifest.items():
            if not name.endswith(".csv") or name[:-4] not in ALLOW:
                continue
            assert name not in written
            written.add(name)
            rows=csv.DictReader(io.StringIO(verified(root/name,file).decode()))
            assert set(rows.fieldnames).isdisjoint({"ticket","id","image","sha256","reply","raw"})
            with (OUT/name).open("w",newline="") as f:
                target=csv.DictWriter(f,fieldnames=rows.fieldnames,lineterminator="\n")
                target.writeheader()
                target.writerows(rows)
    lines.extend(["",f"共 {len(ids)} 个 Run，含失败或不完整 {failures} 个，登记合计 {hours:.5f} GPU h。中断的 NQ03-read7 按观察到消失时的时长上界计，未用于评分。",""])
    (OUT/"runs.md").write_text("\n".join(lines))
    print(sorted(written))


if __name__=="__main__":
    main()
