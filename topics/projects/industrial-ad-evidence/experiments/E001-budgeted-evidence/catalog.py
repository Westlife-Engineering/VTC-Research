"""Publish whitelisted aggregate tables only, checking the receipt chain to the Run.

Run with --check to audit the existing exports instead of writing files.
"""
import argparse
import csv
import io
import json
from pathlib import Path
from common import parent_file, sha


def export(check=False):
    here=Path(__file__).resolve().parent
    base=here/"results"/"overview"
    if not check:
        base.mkdir(exist_ok=True)
    rows=["# E001 复核表", "",
          "表内为 gpu39 本地开发测量。由 [catalog.py](../../catalog.py) 按[白名单](../../catalog.json)复核登记、原始回执和文件哈希后导出，数值未改写。换行统一为 LF。核验使用 `python catalog.py --check`。", "",
          "| 表 | 来源 Run | 仓外文件 | 行数 | 仓外 SHA-256 |", "|---|---|---|---:|---|"]
    summary={}
    def emit(name,content):
        path=base/name
        if check:
            assert path.read_bytes()==content,path
        else:
            path.write_bytes(content)
    for key,(rid,name) in json.loads((here/"catalog.json").read_text()).items():
        assert Path(key).name==key and Path(name).name==name and name.endswith(".csv")
        entry=json.loads((here/"results"/"runs"/(rid+".json")).read_bytes())
        assert entry["status"]=="passed" and entry["run_id"]==rid
        source=Path(entry["artifact_uri"])
        ticket=next(x for x in entry["evidence"] if Path(x["uri"]).name=="artifacts.json")
        assert sha((source/"artifacts.json").read_bytes())==ticket["sha256"]
        path=parent_file(rid,name)
        assert path==source/name and path.stat().st_size<150000
        raw=path.read_bytes()
        payload=raw.replace(b"\r\n",b"\n")
        data=list(csv.DictReader(io.StringIO(payload.decode())))
        assert data and not set(data[0]).intersection(("id","group_id","group_key","ticket","sample","image","path"))
        if "pair" in data[0]:
            # Only aggregate measurements using this ambiguous heading.
            if key=="C08-response":
                assert {"pair_n","pair_lo","pair_hi"}<=set(data[0])
                assert all(int(r["pair_n"])==172 and float(r["pair_lo"])<=float(r["pair"])<=float(r["pair_hi"])
                           for r in data)
            elif key=="DINO37g-fixed":
                assert entry["tag"]=="DINO37g" and name=="fixed.csv" and len(data)==24
                arms=json.loads(parent_file(rid,"summary.json").read_bytes())["pairs"]
                assert len(arms)==12 and all(len(v)==2 for v in arms.values())
                assert {(r["pair"],r["policy"]) for r in data}=={
                    (label,"fixed."+str(z)) for label in arms for z in (0,1)}
                assert all(r["arm"]==r["pair"]+"."+r["policy"] and r["mode"]=="fixed"
                           and int(r["n"])==506 for r in data)
            else:
                assert key in {f"DINO29f1-{s}" for s in (280,392,588,784)}
                assert entry["tag"]==key and name=="macro.csv" and len(data)==7
                assert all(r["product"]=="all" and int(r["n"])==1012 and
                           int(r["pair"])==int(r["centers"])==int(r["alarms"])==0 for r in data)
        digest=sha(raw)
        emit(key+".csv",payload)
        tag=entry["tag"]
        rows.append(f"| [{key}]({key}.csv) | [{tag}](../runs/{rid}.json) | `{name}` | {len(data)} | `{digest}` |")
        summary[key]=len(data)
    emit("README.md",("\n".join(rows)+"\n").encode())
    assert {k.stem for k in base.glob("*.csv")}==set(summary)
    print(len(summary),"verified aggregate tables,",sum(summary.values()),"rows")


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--check",action="store_true")
    export(p.parse_args().check)
