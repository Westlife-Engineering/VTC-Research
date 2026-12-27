"""OY. Verify final and pilot identity and publish only aggregate CSVs and the ledger."""
import csv
import io
import json
import sys

from kernels.export import RESULT, verified
from repairqa.export import verify


def main():
    runs = sys.argv[1:]
    assert runs and runs == sorted(set(runs))
    result = RESULT/"batchlogic"
    rows = ["# OY · 登记", "", "每项由 gpu39 的 E001 `./run` 登记。点击编号查看命令、父链、环境及证据地址。", "",
            "|阶段|编号|状态|墙钟秒|GPU·h|", "|---|---|---|---:|---:|"]
    early = {}
    hours = 0.
    tags = []
    for uid in runs:
        r = json.loads((RESULT/"runs"/(uid+".json")).read_bytes())
        tag = r["tag"]
        assert uid == r["run_id"] and tag.startswith("OY") and "batchlogic/" in r["command"]
        tags.append(tag)
        root, files = verify(r)
        hours += r["gpu_hours"]
        rows.append(f"|{tag}|[{uid}](../runs/{uid}.json)|{r['status']}|{r['acceptance']['wall_s']:.2f}|{r['gpu_hours']:.5f}|")
        if r["status"] != "passed":
            continue
        for name, obj in files.items():
            if name not in ["totals.csv", "fields.csv", "rules.csv", "transitions.csv", "scores.csv", "position.csv", "swaps.csv"]:
                continue
            data = verified(root/name, obj)
            reader = csv.DictReader(io.StringIO(data.decode()))
            assert set(reader.fieldnames).isdisjoint({"ticket", "key", "tokens", "raw", "sha256"})
            if tag == "OY02-score-y":
                early[name] = list(reader)
            elif tag == "OY03-score" or tag.startswith("OY04-"):
                if name in early:
                    assert early.pop(name) == [row for row in reader if row["scope"] == "Y"]
                if name in ("totals.csv", "fields.csv", "transitions.csv", "swaps.csv"):
                    (result/name).write_bytes(data)
    assert not early and "OY02-score-y" in tags and "OY03-score" in tags
    rows += ["", f"共 {len(runs)} 项，合计 {hours:.5f} GPU·h。已复核全部登记、快照与原件摘要，并核对全量表内黄色先导四表逐行复现。", "",
             "OY00 锁定 `queries.jsonl`、`targets.jsonl`，OY01 的 `answers.json` 为文字记录回答，OY02 的 `outputs.jsonl` 为三图逐题生成，均在对应编号的 `artifact_uri`。OC 单图来自 [OC01-read7](../runs/20261227T093921Z-gpu39-06462d0ad6194cb1972c7bca7a3c767b.json)。",
             "", "OY04 的 `outputs.jsonl` 记录换位前后回答。OY03 仓外另含逐条款 `rules.csv`、逐位 `position.csv` 和首词 `scores.csv`。按表序将编号作为 [导出器](../../batchlogic/export.py) 参数可复核和重建汇总。", ""]
    (result/"RUNS.md").write_text("\n".join(rows))


if __name__ == "__main__":
    main()
