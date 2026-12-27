"""Verify local snapshots and export only the frozen aggregate and final replay tables."""
import csv,io,json
from kernels.export import RESULT,verified
from repairqa.export import verify

OUT=RESULT/"matchref"
KEEP={"panel","answers","margins","swap","preference","field","check","work","product","change","axes","axes_product"}


def main():
    ids=(OUT/"index.txt").read_text().splitlines()
    assert ids==sorted(set(ids))
    lines=["# OL · 运行登记","","gpu39。命令、模型、版本、清单摘要、父运行、源码快照与仓外结果位置保存在每条登记。",
           "","|标签|运行|状态|秒|GPU·h|","|---|---|---|---:|---:|"]
    hours=0.
    written=set()
    early={}
    for uid in ids:
        entry=json.loads((RESULT/"runs"/(uid+".json")).read_bytes())
        tag,status=entry["tag"],entry["status"]
        assert tag.startswith("OL0") and entry["run_id"]==uid and "matchref/" in entry["command"]
        root,files=verify(entry)
        hours+=entry["gpu_hours"]
        lines.append(f"|{tag}|[{uid}](../runs/{uid}.json)|{status}|{entry['acceptance']['wall_s']:.1f}|{entry['gpu_hours']:.5f}|")
        if status!="passed":
            continue
        for key in sorted(KEEP):
            fn=key+".csv"
            if fn not in files:
                continue
            data=verified(root/fn,files[fn])
            rows=csv.DictReader(io.StringIO(data.decode()))
            assert set(rows.fieldnames).isdisjoint({"ticket","id","image","sha256","reply","raw","tokens"})
            if tag=='OL01-score-a':
                early[fn]=list(rows)
                continue
            if fn in early:
                assert early[fn]==[r for r in rows if r['fold']=='0']
            assert fn not in written
            (OUT/fn).write_bytes(data)
            written.add(fn)
    assert len(written)==len(KEEP) and len(early)==len(KEEP)-3
    lines.extend(["",f"共 {len(ids)} 条登记，合计 {hours:.5f} GPU·h。冻结配组由 OL00 生成，合并评分复核首套原指标后发布。",
      "","OL00 的 groups.jsonl、assets.jsonl 和 targets.jsonl 记录角色与标签。两次双卡推理保留 triples.jsonl 和 evidence.json。评分保留 decisions.jsonl。逐张记录不放入仓库。",""])
    (OUT/"RUNS.md").write_text("\n".join(lines))


if __name__=="__main__":
    main()
