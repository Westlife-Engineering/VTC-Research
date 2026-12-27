"""Validate run receipts and reconstruct compact tables for the T4 report."""
import csv
from statistics import median
from hashlib import sha256
import json
from pathlib import Path

from kernels.export import verified

HERE=Path(__file__).resolve().parents[1]/"results"/"accelerated"


def emit(name,records):
    if not records:
        return
    with (HERE/name).open("w",newline="") as file:
        cols=list(dict.fromkeys(k for v in records for k in v))
        writer=csv.DictWriter(file,fieldnames=cols,lineterminator="\n")
        writer.writeheader()
        writer.writerows(records)


def main(group="T4"):
    prefix="" if group=="T4" else group+"-"
    ids=(HERE/(prefix+"index.txt")).read_text().splitlines()
    assert ids==sorted(set(ids))
    index=["# "+group+" · 运行登记","","|节点|Run|状态|墙时 s|GPU h|","|---|---|---|---:|---:|"]
    hours=0.;max_time=0.;failed=0
    rows=[]; stages=[]; stripes=[]; startup=[]; audits=[]; captures=[]; proofs=[]; cards=[]
    for rid in ids:
        meta=json.loads((HERE.parent/"runs"/(rid+".json")).read_bytes())
        root=Path(meta["artifact_uri"])
        assert rid==meta["run_id"] and root.name==rid
        tag=meta["tag"]
        assert tag.startswith(group)
        elapsed=meta["acceptance"]["wall_s"]
        assert elapsed<1800
        max_time=max(elapsed,max_time)
        hours+=meta["gpu_hours"]
        state=meta["status"]
        index.append(f"|{tag}|[{rid}](../runs/{rid}.json)|{state}|{elapsed:.1f}|{meta['gpu_hours']:.5f}|")
        receipts={Path(z["uri"]).name:z for z in meta["evidence"]}
        manifest=json.loads(verified(root/"artifacts.json",receipts["artifacts.json"]))
        def raw(name):
            return verified(root/name,manifest[name])
        def read(name):
            return json.loads(raw(name))
        for name in manifest:
            raw(name)
        cfg=read("config.json")
        assert cfg["run_id"]==rid and cfg["tag"]==tag
        assert cfg["source"]==sha256(raw("source.json")).hexdigest()
        for rel,digest in read("source.json").items():
            assert sha256((root/"source"/rel).read_bytes()).hexdigest()==digest
        if state=="failed":
            failed+=1
            continue
        assert state=="passed"
        s=json.loads(verified(root/"summary.json",receipts["summary.json"]))
        uuid=cfg["hardware"].get("uuid","")
        if tag.startswith(("T4c-","T4f-","T4g-","T4i-","T4k-","T4p-","T5b-","T5c-")) and uuid:
            for location in manifest:
                if not location.endswith("occupancy.json"):
                    continue
                obs=read(location)["samples"]
                assert obs and all(not r["foreign"] and r["state"].split(",")[0]==uuid for r in obs)
                arr=[[float(s) for s in x["state"].split(",")[1:]] for x in obs]
                card=dict(tag=tag,run=rid,subpath=location,uuid=uuid,samples=len(arr))
                for i,k in enumerate(("device_mib","util","temp_c","sm_mhz","mem_mhz","power_w")):
                    series=[r[i] for r in arr]
                    card.update({k+"_min":min(series),k+"_median":median(series),k+"_max":max(series)})
                cards.append(card)
        if tag=="T5a-probe":
            assert s["cells"]==249704 and s["calls"]==468 and s["maps"]==1274
        if tag in ("T4a-audit","T4a-dual"):
            items=read("checks.json")
            assert len(items)==s["pixels"]
            assert sum(len(d["taps"]) for d in items)==s["features"]
            assert sum(len(d["taps"]) for d in items if d["role"]=="dev")==s["maps"]
            audits.append(dict(tag=tag,digest=sha256(raw("checks.json")).hexdigest(),
                               n=s["n"],pixels=s["pixels"],features=s["features"],maps=s["maps"],declared=cfg["model"]))
        if tag=="T4a-stages":
            logs=[json.loads(line) for line in raw("stages.jsonl").splitlines()]
            assert len(logs)==252 and max(r["error"] for r in logs)<1e-11
            for item in s["stages"]:
                times=[r["ms"][item["stage"]] for r in logs if r["phase"]!="warm" and
                       (r["key"],r["mode"])==(item["key"],item["mode"])]
                assert len(times)==item["n"]==32 and abs(sum(times)-item["total_ms"])<1e-8
                stages.append(item)
        if tag.startswith("T4e-"):
            logs=[json.loads(line) for line in raw("pil.jsonl").splitlines()]
            assert len(logs)==s["rows"] and s["max_byte_count"]==0
            assert all(z["actual"]==z["expected"] and z["diff"]==0 for z in logs)
            for item in s["summaries"]:
                stripes.append(dict(tag=tag,side=item["side"],workers=item["workers"],
                                    changed=item["changed"],**{"wall_"+k:v for k,v in item["wall"].items()},
                                    **{"cpu_"+k:v for k,v in item["cpu"].items()}))
        if tag=="T4b-check":
            tests=read("stages.json")
            assert len(tests)==s["stages"]==55 and tests[:11]==tests[-11:]
            captures.extend(s["capture"])
            assert len(read("actions.json"))==s["actions"]
        if tag in ("T4k-plan","T4i-plan"):
            assert s["total"]==len(s["arms"])*506
        if tag in ("T4k-retry","T4i-binary"):
            assert s["total"]==len(s["schedule"])*1072
            lines=raw("latency.jsonl").splitlines()
            assert len(lines)==s["total"]
        if tag=="T4m-fourteen":
            assert s["n"]==602
            assert sum(len(read(k)["raw"]) for k in manifest if k.replace(".json",".npy") in manifest and k.endswith(".json"))==602
        if tag=="T4f-plan":
            assert s["total"]==9108
        if tag=="T4h-dual":
            assert s["pairs"]==336 and s["scenarios"]==504
            for path in ("paired.csv","scenarios.csv"):
                assert raw(path)==(HERE/("T4h-"+path)).read_bytes()
        if tag in ("T4b-verify","T4c-verify","T4f-verify","T4h-mixture","T4j-verify","T4l-verify","T4n-tail","T4q-verify","T5b-verify","T5c-verify","T5d-bridge"):
            for path in manifest:
                if path.endswith(".csv") and path!="seeds.csv":
                    (HERE/(tag[:3]+"-"+path)).write_bytes(raw(path))
        if tag.startswith("T4d-"):
            samples=[json.loads(line) for line in raw("checks.jsonl").splitlines()]
            assert len(samples)==s["n"]==len({q["id"] for q in samples})
            assert all(len(row["inputs"])==3 and len(row["stages"])==8 for row in samples)
            for d in s["products"]:
                subset=[r for r in samples if r["product"]==d["product"]]
                assert len(subset)==d["n"] and d["max_err"]<1e-11
                assert sum(len(x["sources"]) for r in subset for x in r["stages"])==d["captures"]
                assert d["patch_values"]==d["n"]*(10*784+2304)
                proofs.append(dict(tag=tag,uuid=uuid,**{k:v for k,v in d.items() if k!="graphs"}))
        if tag.startswith("T4g-"):
            for d in s["models"]:
                key=d["policy"]
                assert d==read(key+"/summary.json")
                setup=d["setup"]
                occ=read(key+"/occupancy.json")["samples"]
                assert occ and all(not x["foreign"] and x["state"].split(",")[0]==uuid for x in occ)
                fit=read(key+"/fit.json")
                events=read(key+"/scores.json")
                assert len(set(fit["references"]+fit["train"]))==24 and len(events)==96
                assert len(events)==d["calls"] and d["max_error"]<1e-11
                fwd,rev=events[10:53],events[53:][::-1]
                assert len(fwd)==len(rev)==43
                for a,b in zip(fwd,rev):
                    assert all(a[k]==b[k] for k in ("id","score","alert","called"))
                item=dict(tag=tag,uuid=uuid,arm=key,product=d["product"],**setup,
                          first_ms=d["first"],peak_mib=d["peak"],warmup_ms=d["warmup"]["total_ms"],
                          max_abs=d["max_error"],occupancy=len(occ),**d["stats"])
                startup.append(item)
    if len(audits)>=2:
        assert len({x["digest"] for x in audits})==1
    index.extend(["",f"共 {len(ids)} 个 Run，失败 {failed}，合计 {hours:.5f} GPU h，最长 {max_time:.1f} s。",""])
    (HERE/(prefix+"runs.md")).write_text("\n".join(index))
    emit("T4a-audits.csv",audits)
    emit("T4a-stages.csv",stages)
    emit("T4b-capture.csv",captures)
    emit("T4d-proofs.csv",proofs)
    emit("T4e-pil.csv",stripes)
    emit("T4g-cold.csv",startup)
    emit(group+"-devices.csv",cards)


if __name__=="__main__":
    main()
    if (HERE/"T5-index.txt").exists():
        main("T5")
