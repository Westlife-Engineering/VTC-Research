"""PB. Verify all hashes and the original pilot before copying small aggregate tables."""
import csv
import io
import json
import sys

from kernels.export import RESULT, verified
from repairqa.export import verify


def main():
    runs = sys.argv[1:]
    assert runs and runs == sorted(set(runs))
    result = RESULT/"batchname"
    lines = ["# PB · 登记", "", "gpu39 E001。登记内有启动命令、父链、环境、原件及快照位置。",
             "", "|阶段|编号|状态|墙钟秒|GPU·h|", "|---|---|---|---:|---:|"]
    hours = 0.
    pilot = {}
    for uid in runs:
        r = json.loads((RESULT/"runs"/(uid+".json")).read_bytes())
        tag = r["tag"]
        assert uid == r["run_id"] and tag.startswith("PB") and "batchlogic/" in r["command"]
        root, files = verify(r)
        hours += r["gpu_hours"]
        lines.append(f"|{tag}|[{uid}](../runs/{uid}.json)|{r['status']}|{r['acceptance']['wall_s']:.2f}|{r['gpu_hours']:.5f}|")
        if r["status"] != "passed":
            continue
        s = json.loads((root/"summary.json").read_bytes())
        for name, obj in files.items():
            if name in ("moved.csv", "boundary.csv") and tag.startswith("PB02-"):
                (result/name).write_bytes(verified(root/name, obj))
                continue
            if name not in ("readout.csv", "delta.csv", "rotation.csv"):
                continue
            data = verified(root/name, obj)
            reader = csv.DictReader(io.StringIO(data.decode()))
            assert set(reader.fieldnames).isdisjoint({"ticket", "key", "tokens", "raw", "sha256"})
            key = s["layout"] + "-" + name
            if s["phase"] == "Y":
                pilot[key] = list(reader)
            elif s["phase"] == "YWR":
                if key in pilot:
                    assert pilot.pop(key) == [row for row in reader if row["scope"] in ("T", "Y")]
                (result/key).write_bytes(data)
    assert not pilot
    assert "PB00c-verify-r1" in [json.loads((RESULT/"runs"/(u+".json")).read_bytes())["tag"] for u in runs]
    lines += ["", f"共 {len(runs)} 项，合计 {hours:.5f} GPU·h。已复核登记、快照、产物摘要与全量内的先导行。", "",
              "PB00c 首次扩展核对在测试前因脚本固定解包两个父记录退出。重试明确区分两个源记录与附加父链，并校验初始清单、题面和五项测试。没有用失败任务作评分。", "",
              "PB00 冻结的名单在 `summary.json`，PB00t 文字输出在 `outputs.json`，视觉运行的逐题输出在 `outputs.jsonl`。按表序传入编号运行 [导出器](../../batchlogic/nameexport.py) 可重建本表及精简汇总。", ""]
    (result/"RUNS.md").write_text("\n".join(lines))


if __name__ == "__main__":
    main()
