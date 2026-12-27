"""Publish only the list of verified NW receipts and small aggregate tables."""
import csv,io,json
from kernels.export import RESULT,verified
from repairqa.export import verify


OUT=RESULT/"kvbinding"
ALLOW={
    "NW02-mm": ("PairMF",("read","drift","moves","checks","storage","directions")),
    "NW02-count": ("PairNO",("counts","drift","matched","checks","storage","directions")),
    "NW01-count": ("NO",("counts","drift","matched","checks")),
    "NW01-mm": ("MF",("read","drift","moves","checks")),
}


def main():
    ids=(OUT/"index.txt").read_text().splitlines()
    assert ids==sorted(set(ids))
    text=["# NW · 运行索引","","gpu39。每条登记包含命令、模型和清单版本、父本、源码快照和仓外原始输出的位置。",
          "","|标签|运行|状态|秒|GPU·h|","|---|---|---|---:|---:|"]
    hours=0.
    written=[]
    for uid in ids:
        entry=json.loads((RESULT/"runs"/(uid+".json")).read_bytes())
        tag,status=entry["tag"],entry["status"]
        assert tag.startswith("NW") and entry["run_id"]==uid and "kvbinding/" in entry["command"]
        root,files=verify(entry)
        hours+=entry["gpu_hours"]
        text.append(f"|{tag}|[{uid}](../runs/{uid}.json)|{status}|{entry['acceptance']['wall_s']:.1f}|{entry['gpu_hours']:.5f}|")
        if status=="passed" and tag in ALLOW:
            code,names=ALLOW[tag]
            for name in names:
                fn=name+".csv"
                data=verified(root/fn,files[fn])
                rows=csv.DictReader(io.StringIO(data.decode()))
                assert set(rows.fieldnames).isdisjoint({"ticket","id","image","sha256","reply","raw","tokens"})
                dest=code+"-"+fn
                assert dest not in written
                (OUT/dest).write_bytes(data)
                written.append(dest)
    text.extend(["",f"共 {len(ids)} 条登记，合计 {hours:.5f} GPU·h。仅导入分组表。",""])
    (OUT/"RUNS.md").write_text("\n".join(text))
    print(sorted(written))


if __name__=="__main__":
    main()
