"""Validate receipts and the saved source snapshots before copying compact reports."""
from hashlib import sha256
import csv
import io
import json
from pathlib import Path
from kernels.export import verified

HERE=Path(__file__).resolve().parents[1]/"results"/"loadbound"


def main():
    ids=(HERE/"index.txt").read_text().splitlines()
    assert ids==sorted(set(ids))
    index=["# DINO21 · 运行登记","","|节点|Run|状态|墙时 s|GPU h|","|---|---|---|---:|---:|"]
    hours=0.; largest=0.; failed=0
    scanned=[]
    for run in ids:
        meta=json.loads((HERE.parent/"runs"/(run+".json")).read_bytes())
        tag=meta["tag"]
        root=Path(meta["artifact_uri"])
        assert tag.startswith("DINO21") and root.name==meta["run_id"]==run
        elapsed=meta["acceptance"]["wall_s"]
        assert elapsed<1800
        largest=max(largest,elapsed)
        hours+=meta["gpu_hours"]
        status=meta["status"]
        index.append(f"|{tag}|[{run}](../runs/{run}.json)|{status}|{elapsed:.1f}|{meta['gpu_hours']:.5f}|")
        records={Path(x["uri"]).name:x for x in meta["evidence"]}
        files=json.loads(verified(root/"artifacts.json",records["artifacts.json"]))
        def raw(name):
            return verified(root/name,files[name])
        for name in files:
            raw(name)
        cfg=json.loads(raw("config.json"))
        assert cfg["tag"]==tag and cfg["source"]==sha256(raw("source.json")).hexdigest()
        for rel,value in json.loads(raw("source.json")).items():
            assert sha256((root/"source"/rel).read_bytes()).hexdigest()==value
        if status=="failed":
            failed+=1
            continue
        assert status=="passed"
        s=json.loads(verified(root/"summary.json",records["summary.json"]))
        def selected(name,prefix,keep):
            rows=list(csv.DictReader(io.StringIO(raw(name).decode())))
            with (HERE/(prefix+name)).open("w",newline="") as stream:
                writer = csv.DictWriter(stream,fieldnames=list(rows[0]),lineterminator="\n")
                writer.writeheader()
                writer.writerows(r for r in rows if keep(r))
        if tag=="DINO21a":
            assert s["arms"]==107
            (HERE/"observed.csv").write_bytes(raw("macro.csv"))
            selected("products.csv","observed-",lambda r:"_" not in r["arm"] or "sym_12" in r["arm"])
            selected("paired.csv","observed-",lambda r:r["arm"].endswith(("sym5","veto5")))
        if tag=="DINO21b":
            assert s["repeats"]==16384
            selected("spread.csv","fit-",lambda r:r["scope"]=="P1" or r["arm"].endswith("sym5"))
            selected("contrast.csv","fit-",lambda r:r["scope"]=="P1")
            (HERE/"exceed.csv").write_bytes(raw("exceed.csv"))
        if tag=="DINO21c-time1":
            assert s["total"]==1072*len(s["arms"])
            scanned.append(run)
        if tag=="DINO21d":
            assert s["source"] in scanned and s["checks"]==1072*19
            for name in ("macro.csv","setup.csv","product.csv","fifo.csv","paired.csv"):
                (HERE/("time-"+name)).write_bytes(raw(name))
        if tag=="DINO21c-bridge":
            assert s["total"]==1072*4
            scanned.append(run)
        if tag.startswith("DINO21d-bridge"):
            assert s["source"] in scanned and s["checks"]==1072*4
            for name in ("macro.csv","product.csv","fifo.csv","paired.csv"):
                (HERE/("near-"+name)).write_bytes(raw(name))
        if tag=="DINO21e":
            assert s["replicates"]==16384
            for name in ("macro.csv","products.csv","exact.csv"):
                (HERE/("rank-"+name)).write_bytes(raw(name))
            selected("spread.csv","rank-",lambda r:r["scope"]=="P1" or r["arm"].startswith("far."))
            selected("paired.csv","rank-",lambda r:r["scope"]=="P1")
    index.extend(["",f"总计 {len(ids)} 个 Run，失败 {failed}，{hours:.5f} GPU h，最长 {largest:.1f} s。",""])
    (HERE/"runs.md").write_text("\n".join(index))


if __name__=="__main__":
    main()
