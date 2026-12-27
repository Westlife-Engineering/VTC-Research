"""Verify T03 receipt hashes and publish compact views of locked Runs."""
import csv
from hashlib import sha256
import json
from pathlib import Path

RESULT=Path(__file__).resolve().parents[1]/"results"
HERE=RESULT/"kernels"
RUNS="""
20261226T201641Z-gpu39-5e618582d98447af82a8da4169ad151f
20261226T201720Z-gpu39-d6a3aecad7e8471e86ba2708aadab662
20261226T202101Z-gpu39-5a51fc2ac85047d68084c52e842f7098
20261226T202125Z-gpu39-4b8b795689444505b95130026c25415c
20261226T202126Z-gpu39-5d1ce05ae5424704874212274936a932
20261226T202145Z-gpu39-73390df1249e435fa0b65586be106d1d
20261226T202145Z-gpu39-3cfefb6e81234484b191f4514f744d19
20261226T202250Z-gpu39-87d6132e4c5649568fecce0d90827c5d
20261226T202524Z-gpu39-1a3a98a46a444223b7fd8c28c4c36f81
20261226T202525Z-gpu39-22b66d90b4a54496a7764dd7a0924db5
20261226T202526Z-gpu39-7deae3c2774a4fe9a5a9c847a290cbb2
20261226T202550Z-gpu39-b01e4a6fabc046108a6200bca34d4537
20261226T202732Z-gpu39-f1565e5f690c49d9b63039987a23e304
20261226T202909Z-gpu39-0f8b72e0fee040fc97daf7ee03fe439f
20261226T203043Z-gpu39-1c776d7cca524962a909de88bf49c33a
20261226T203211Z-gpu39-6198902a20344d2da1017565ff10f991
""".split()


def verified(p,record):
    data=p.read_bytes()
    assert len(data)==record["size_bytes"] and sha256(data).hexdigest()==record["sha256"],p
    return data


def save(name,rows):
    keys=list(dict.fromkeys(k for row in rows for k in row))
    with (HERE/name).open("w",newline="") as target:
        out=csv.DictWriter(target,keys,lineterminator="\n")
        out.writeheader()
        out.writerows(rows)


def main():
    quality=[]; errors=[]; latency=[]; calls=[]; identity=[]
    runs=["# T03 · Run 索引","","命令、依赖、模型及环境锁、产物路径和摘要见各条登记。每个计时 Run 依次在同一 GPU 新建各后端的子进程。",
          "","|节点|Run|状态|时长 s|GPU h|","|---|---|---|---:|---:|"]
    hours=[]
    elapsed=[]
    for rid in RUNS:
        entry=json.loads((RESULT/"runs"/(rid+".json")).read_bytes())
        tag=entry["tag"]
        assert tag.startswith("T03") and entry["status"]=="passed" and rid==entry["run_id"]
        root=Path(entry["artifact_uri"])
        evidence={Path(r["uri"]).name:r for r in entry["evidence"]}
        manifest=json.loads(verified(root/"artifacts.json",evidence["artifacts.json"]))
        def raw(name):
            return verified(root/name,manifest[name])
        s=json.loads(verified(root/"summary.json",evidence["summary.json"]))
        elapsed.append(entry["acceptance"]["wall_s"])
        hours.append(entry["gpu_hours"])
        runs.append(f"|{tag}|[{rid}](../runs/{rid}.json)|通过|{elapsed[-1]:.1f}|{hours[-1]:.5f}|")
        if "matched_T01_T02" in s:
            for item in ("deltas.csv","gains.csv"):
                (HERE/item).write_bytes(raw(item))
        elif "alternative" in s:
            assert s["matched_e01"]
            alt=s["alternative"]
            for key,values in s["results"].items():
                product,side=key.split("-")
                row=dict(run=tag,alternative=alt,side=side,product=product)
                identity.append(dict(**row,n=values["n"],**values["same_tensor"],logits=values["same_logits"]))
                for mode,arms in values["scores"].items():
                    for arm,metrics in arms.items():
                        quality.append(dict(**row,backend="native" if mode=="native" else alt,
                                            fit="native" if mode!="packed" else alt,arm=arm,**metrics))
            for im,layers in json.loads(raw("errors.json")).items():
                for layer,stats in layers.items():
                    errors.append(dict(run=tag,alternative=alt,example=im,layer=layer,**stats))
        elif s.get("profile"):
            for mode in s["modes"]:
                assert s["backends"][mode]["exact_incremental"]
                for side,prof in s["backends"][mode]["dispatch"].items():
                    for path,ops in prof["kernels"].items():
                        for op,n in ops.items():
                            calls.append(dict(run=tag,backend=mode,side=side,path=path,op=op,count=n))
        elif "backends" in s:
            for mode in s["modes"]:
                occ=json.loads(raw(mode+"/occupancy.json"))["samples"]
                assert occ and not any(x["foreign"] for x in occ)
                records=[json.loads(x) for x in raw(mode+"/latency.jsonl").splitlines()]
                for arm,stats in s["backends"][mode]["arms"].items():
                    rows=[x for x in records if x["arm"]==arm and x["phase"]!="warmup"]
                    assert len(rows)==stats["n"]==32 and len({x["id"] for x in rows})==16
                    assert abs(sum(x["ms"] for x in rows)-stats["total_ms"])<1e-5
                    assert all(x["id"]==y["id"] and x["score"]==y["score"] and x.get("high")==y.get("high")
                               for x,y in zip(rows[:16],rows[16:][::-1]))
                    high=sum(x["high"] for x in rows[:16]) if "high" in rows[0] else ""
                    latency.append(dict(run=tag,uuid=s["uuid"],backend=mode,arm=arm,expanded_of_16=high,
                                        occupancy_samples=len(occ),**stats))
        else:
            assert len(raw("predictions.jsonl").splitlines())==sum(x["n"] for x in s["stats"])
    runs.extend(["",f"共 {len(RUNS)} 个 Run，合计 {sum(hours):.5f} GPU h，最长 {max(elapsed):.1f} s。",""])
    (HERE/"runs.md").write_text("\n".join(runs))
    for name,rows in [("quality",quality),("errors",errors),("identity",identity),
                      ("latency",latency),("dispatch",calls)]:
        save(name+".csv",rows)


if __name__=="__main__":
    main()
