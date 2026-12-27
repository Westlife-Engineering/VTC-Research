"""Publish only receipt-backed PH tables after verifying archived inputs and outputs."""
from hashlib import sha256
import json
from pathlib import Path
from kernels.export import verified

RESULTS = Path(__file__).resolve().parents[1]/"results"
HERE = RESULTS/"llavadepth"


def main():
    lines = ["# PH · gpu39 运行索引","","命令、父本、配置、源码指纹、设备及产物位置见各条登记。单次上限 1,800 秒。",
             "","|节点|Run|状态|时长 s|GPU h|","|---|---|---|---:|---:|"]
    total = 0
    n = 0
    for uid in (HERE/"index.txt").read_text().splitlines():
        m = json.loads((RESULTS/"runs"/(uid+".json")).read_bytes())
        tag = m["tag"]
        assert tag.startswith("PH") and uid==m["run_id"]
        assert m["split"]=="mmad" and m["samples"]["sha256"]=="7f66fdda6f3d3e8c872dd7f56e6339b00ce26344c823141fe5ae939ec0acd24b"
        assert m["dataset_revision"]=="jiang-cc/MMAD@13e5c0e403fb9c9a09babfab20027bc03736fb97+jam-cc/MMAD@49db95b39b49acd344c7b915d0b422b09d303102"
        assert m["model_revision"]=="liuhaotian/llava-v1.5-7b@4481d270cc22fd5c4d1bb5df129622006ccd9234+openai/clip-vit-large-patch14-336@ce19dc912ca5cd21c8a653c79e251e808ccabcd1"
        root = Path(m["artifact_uri"])
        evidence = {Path(r["uri"]).name:r for r in m["evidence"]}
        files = json.loads(verified(root/"artifacts.json",evidence["artifacts.json"]))
        for name,record in files.items():
            verified(root/name,record)
        assert m["config_hash"]==files["config.json"]["sha256"]
        assert m["working_tree_hash"]==files["source.json"]["sha256"]
        for name,h in json.loads((root/"source.json").read_bytes()).items():
            assert sha256((root/"source"/name).read_bytes()).hexdigest()==h
        if "pip-freeze-effective.txt" in files:
            assert files["pip-freeze-effective.txt"]["sha256"]=="7dccbec1d1b55b58ed79a1032432e2f2650efbce0337ebbcdf4d4dbcf0c88a79"
        if tag=="PH02-all" and m["status"]=="passed":
            for name in ("checks.csv","depth.csv","paired.csv","shared.csv"):
                (HERE/name).write_bytes(verified(root/name,files[name]))
            n += 1
        if tag.startswith("PH03-stop") and m["status"]=="passed":
            (HERE/"stop.csv").write_bytes(verified(root/"stop.csv",files["stop.csv"]))
        total += m["gpu_hours"]
        lines.append(f"|{tag}|[{uid}](../runs/{uid}.json)|{m['status']}|{m['acceptance']['wall_s']:.1f}|{m['gpu_hours']:.5f}|")
    assert n==1
    lines.extend(["",f"合计 {total:.5f} GPU h。主表来自 PH02-all，逐图原件保留在 PH01 的 depth.jsonl。停算表来自 PH03-stop，逐步记录在 generation.jsonl。",""])
    (HERE/"RUNS.md").write_text("\n".join(lines))


if __name__=="__main__":
    main()
