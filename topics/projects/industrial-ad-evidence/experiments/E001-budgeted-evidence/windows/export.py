"""Check L series recorded hashes and export compact score/latency summaries."""
import csv
import json
from pathlib import Path

from kernels.export import verified

HERE=Path(__file__).resolve().parents[1]/"results"/"windows"
RUNS=(HERE/"index.txt").read_text().splitlines()


def save(name,rows):
    keys=list(dict.fromkeys(k for r in rows for k in r))
    with (HERE/name).open("w",newline="") as stream:
        w=csv.DictWriter(stream,keys,lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def main():
    lines=["# L · Run 索引","","|节点|Run|状态|时长 s|GPU h|","|---|---|---|---:|---:|"]
    hours=[]; seconds=[]; lat=[]; trace=[]; all_checks=[]; failed=0
    for rid in RUNS:
        e=json.loads((HERE.parent/"runs"/(rid+".json")).read_bytes())
        tag=e["tag"]
        assert tag.startswith(("L01-","L02-","L03-","L04-","L05-","L06-","L07-","L08-","L09-","L10-","L11-","L12-","L13-","L14-","L15-","L16-","L17-","L18-","L19-","L20-","L21-")) and e["run_id"]==rid
        hours.append(e["gpu_hours"])
        seconds.append(e["acceptance"]["wall_s"])
        status=e["status"]
        lines.append(f"|{tag}|[{rid}](../runs/{rid}.json)|{status}|{seconds[-1]:.1f}|{hours[-1]:.5f}|")
        root=Path(e["artifact_uri"])
        receipts={Path(x["uri"]).name:x for x in e["evidence"]}
        manifest=json.loads(verified(root/"artifacts.json",receipts["artifacts.json"]))
        def raw(name):
            return verified(root/name,manifest[name])
        def read(name):
            return json.loads(raw(name))
        if status=="failed":
            failed+=1
            assert "RuntimeError" in raw("stdout.log").decode()
            continue
        s=json.loads(verified(root/"summary.json",receipts["summary.json"]))
        assert status=="passed"
        if tag in ("L02-simulate","L03-score","L05-score","L06-score","L08-score","L10-score","L11-score","L12-score","L13-score","L14-score","L15-score","L17-score","L18-score","L20-score","L21-score"):
            for k in ("all","products","checks","paired","coverage","errors","shuffle"):
                name=k+".csv"
                if name in manifest:
                    (HERE/(tag[:3]+"-"+name)).write_bytes(raw(name))
        if tag=="L07-probe":
            for item in ("exchange.csv","products.csv","summary.json"):
                (HERE/("L07-"+item)).write_bytes(raw(item))
        if tag in ("L06-verify","L16-verify","L19-verify"):
            for item in ("overall.csv","time_deltas.csv","verification.csv"):
                (HERE/(tag[:3]+"-"+item)).write_bytes(raw(item))
        if "dispatch" in s:
            for arm,v in s["dispatch"].items():
                for op,n in v["ops"].items():
                    trace.append(dict(tag=tag,arm=arm,op=op,count=n))
        if "arms" in s:
            plan=read("plan.json")
            logs=[json.loads(x) for x in raw("latency.jsonl").splitlines()]
            ids=plan["query_ids"]
            assert len(ids)==len(set(ids))==s["objects"] and s["exclusive"] and plan["warmup"]==10
            assert [(q["phase"],q["arm"],q["id"]) for q in logs]==[
                (phase,arm,i) for phase in ("warmup","forward","reverse")
                for arm in (plan["arms"][::-1] if phase=="reverse" else plan["arms"])
                for i in (ids[:10] if phase=="warmup" else ids[::-1] if phase=="reverse" else ids)]
            n=read("checked.json")
            assert n["max_abs"]<1e-10 and len(logs)==n["rows"]
            observations=read("occupancy.json")["samples"]
            uuid=read("config.json")["hardware"]["uuid"]
            assert observations and all(not r["foreign"] and r["state"].split(",")[0]==uuid for r in observations)
            all_checks.append(dict(tag=tag,uuid=uuid,offset=s["offset"],occupancy_samples=len(observations),**n))
            for arm,stats in s["arms"].items():
                d=[x for x in logs if x["arm"]==arm and x["phase"]!="warmup"]
                assert len(d)==2*len(ids) and abs(sum(x["ms"] for x in d)-stats["total_ms"])<1e-5
                assert all(x["score"]==y["score"] for x,y in zip(d[:len(ids)],d[len(ids):][::-1]))
                blocks=[x["patch_blocks"] for x in d]
                lat.append(dict(tag=tag,arm=arm,patch_blocks=sum(blocks)/len(blocks) if min(blocks)!=max(blocks) else blocks[0],
                                top=d[0]["top"],**stats))
    lines.extend(["",f"共 {len(hours)} 个 Run，失败 {failed}，合计 {sum(hours):.5f} GPU h，最长 {max(seconds):.1f} s。",""])
    (HERE/"runs.md").write_text("\n".join(lines))
    save("latency.csv",lat)
    save("dispatch.csv",trace)
    save("timing_checks.csv",all_checks)


if __name__=="__main__":
    main()
