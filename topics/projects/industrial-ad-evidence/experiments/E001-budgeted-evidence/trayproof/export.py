"""Verify source and evidence hashes. Export only aggregate results, no images or model answers."""
import csv,io,json
from kernels.export import RESULT,verified
from repairqa.export import verify

OUT=RESULT/"trayproof"
KEEP=("panel","base","cost","change","repair","chains","step","remaining","health")


def main():
    ids=(OUT/"index.txt").read_text().splitlines()
    assert ids==sorted(set(ids))
    lines=["# OT · 运行登记","","gpu39。每条登记包含命令、模型与清单版本、父运行、源码快照和仓外原始证据位置。",
           "","|标签|运行|状态|秒|GPU·h|","|---|---|---|---:|---:|"]
    hours=0.
    written=set()
    for uid in ids:
        entry=json.loads((RESULT/"runs"/(uid+".json")).read_bytes())
        tag,status=entry["tag"],entry["status"]
        assert tag.startswith("OT0") and entry["run_id"]==uid and "trayproof/" in entry["command"]
        root,files=verify(entry)
        hours+=entry["gpu_hours"]
        lines.append(f"|{tag}|[{uid}](../runs/{uid}.json)|{status}|{entry['acceptance']['wall_s']:.1f}|{entry['gpu_hours']:.5f}|")
        if status!="passed" or tag=="OT02-score7":
            continue
        for key in KEEP:
            fn=key+".csv"
            if fn not in files:
                continue
            data=verified(root/fn,files[fn])
            rows=csv.DictReader(io.StringIO(data.decode()))
            assert set(rows.fieldnames).isdisjoint({"ticket","id","image","sha256","reply","raw","tokens"})
            assert fn not in written
            (OUT/fn).write_bytes(data)
            written.add(fn)
    assert len(written)==len(KEEP)
    lines.extend(["",f"共 {len(ids)} 条登记，合计 {hours:.5f} GPU·h。",""])
    (OUT/"RUNS.md").write_text("\n".join(lines))


if __name__=="__main__":
    main()
