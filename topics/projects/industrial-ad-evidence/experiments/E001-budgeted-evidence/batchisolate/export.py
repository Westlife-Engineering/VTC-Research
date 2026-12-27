"""Verify PP provenance, then copy allowlisted aggregate tables from the registered runs."""
import csv
import io
import json
import sys
from kernels.export import RESULT, verified
from repairqa.export import verify


def main():
    ids = sys.argv[1:]
    assert ids and ids == sorted(set(ids))
    dest = RESULT/"batchisolate"
    lines = ["# PP · 运行记录", "", "gpu39，点击各项查看原命令、环境、父链与证据位置。", "",
             "|节点|登记|状态|墙钟秒|GPU·h|", "|---|---|---|---:|---:|"]
    hours, tables = 0., set()
    for uid in ids:
        r = json.loads((RESULT/"runs"/(uid+".json")).read_text())
        tag = r["tag"]
        assert r["run_id"] == uid and tag.startswith("PP") and "batchisolate/" in r["command"]
        root, files = verify(r)
        hours += r["gpu_hours"]
        lines.append(f"|{tag}|[{uid}](../runs/{uid}.json)|{r['status']}|{r['acceptance']['wall_s']:.2f}|{r['gpu_hours']:.5f}|")
        if r["status"] != "passed":
            continue
        for name in ("moves.csv","paired.csv","edges.csv","index.csv","direct.csv","shifts.csv"):
            if name in files:
                assert name not in tables
                data = verified(root/name,files[name])
                rows = csv.DictReader(io.StringIO(data.decode()))
                assert set(rows.fieldnames).isdisjoint({"key","tokens","ticket","raw","sha256"})
                assert len(list(rows)) > 0
                (dest/name).write_bytes(data)
                tables.add(name)
    assert {"moves.csv","paired.csv","edges.csv","index.csv"} <= tables
    lines += ["",f"共 {len(ids)} 项，合计 {hours:.5f} GPU·h。按表序将完整编号作为[导出器](../../batchisolate/export.py)参数，可核对快照、原件与登记并导出汇总。", "",
              "原始输入来自 [OY00](../batchlogic/RUNS.md)。PP01-read 的 outputs.jsonl 含逐答及分段末层摘要，summary.json 含摘要计数和卡间分配。各表与仓外同名原件逐字节相同。证据在 gpu39 本机核过摘要，未另作异机备份。", ""]
    (dest/"RUNS.md").write_text("\n".join(lines))


if __name__ == "__main__":
    main()
