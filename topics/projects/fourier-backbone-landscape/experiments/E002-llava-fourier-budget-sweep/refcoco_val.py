"""Offline RefCOCO REC validation add-on for the five-arm gpu39 experiment."""
import argparse
import hashlib
import json
import os
import platform
import subprocess
import sys
import tempfile
from contextlib import ExitStack
from importlib.util import find_spec
from math import isclose, isfinite
from pathlib import Path

import pyarrow.parquet as pq
import pyarrow as pa

from dispatch import reserve_card, supervise
from pipeline import atomic
from protocol import ARMS, ASSETS, HERE, RUNS, REV, checkpoint, offline
from quality import answer, load, pair

DATA_REV = "a5dff0b3194715fda69b2d6a0d2aaafb41eaa407"
ROOT = RUNS / "refcoco-val-v1"
SOURCE = ASSETS / "datasets/RefCOCO" / DATA_REV / "data"
TASK = "refcoco_val_offline_rec"
N = 25080
SHAS = (
    "d5f1f1849b5189fda5f0b46676cd32e0197d20b4ebbc7b347793b8daa559d3e1",
    "50d8a99672f777a2e9b24f239504dd561543731ecde705f15a261d89a1f7abee",
    "8c760389f44415debce45dcdcb950ca5eea6bccf19f9692280132bc01824afea",
    "a51b29fdb0d1e2caafa64acbf6c87cb3632b0ef8583a8783f1009f9446e8a4b2",
)


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(4 << 20), b""):
            h.update(block)
    return h.hexdigest()


def prepare():
    # Native process_docs decodes images before expanding expressions in memory.
    # Bound that working set and give each restartable unit a stable source order.
    dest = ROOT / "inputs"
    if dest.exists():
        return json.loads((dest / "manifest.json").read_text())
    ROOT.mkdir(parents=True, exist_ok=True)
    native = Path(find_spec("lmms_eval").origin).parent / "tasks/refcoco"
    template = (native / "_default_template_bbox_rec_yaml").read_text()
    marker = "dataset_path: lmms-lab/RefCOCO"
    assert template.count(marker) == 1
    units = []
    with tempfile.TemporaryDirectory(dir=ROOT) as tmp:
        staging = Path(tmp) / "inputs"
        staging.mkdir()
        for i, sha in enumerate(SHAS):
            path = SOURCE / f"val-{i:05d}-of-00004.parquet"
            assert digest(path) == sha, path
            shard = pq.ParquetFile(path)
            for batch in shard.iter_batches(batch_size=256):
                key = f"{len(units):03d}"
                folder = staging / key
                folder.mkdir()
                table = pa.Table.from_batches([batch], schema=shard.schema_arrow)
                pq.write_table(table, folder / "raw.parquet")
                (folder / "utils_rec.py").symlink_to(native / "utils_rec.py")
                source = f"dataset_path: parquet\ndataset_kwargs:\n  data_files:\n    val: {dest / key / 'raw.parquet'}"
                (folder / "task.yaml").write_text(f"task: {TASK}\ntest_split: val\n" + template.replace(marker, source))
                units.append(dict(key=key, rows=len(table), n=sum(map(len, table["answer"].to_pylist()))))
        assert sum(u["rows"] for u in units) == 8811 and sum(u["n"] for u in units) == N
        (staging / "manifest.json").write_text(json.dumps(units, indent=2))
        staging.rename(dest)
    return units


def validate(folder, unit, arm):
    (samples,) = folder.glob("*_samples_*.jsonl")
    (result,) = folder.glob("*_results.json")
    rows = [json.loads(line) for line in samples.read_text().splitlines()]
    trace = [json.loads(line) for line in (folder / "trace.jsonl").read_text().splitlines()]
    expected = list(range(unit["n"]))
    for group in (rows, trace):
        assert sorted(r["doc_id"] for r in group) == expected
    assert all(r["projected"] == ARMS[arm] and r["vit"] == 576 for r in trace)
    native = json.loads(result.read_text())
    assert native["n-samples"][TASK]["effective"] == unit["n"]
    return {k.split(",")[0]: v for k,v in native["results"][TASK].items() if k.startswith("refcoco_") and k.endswith(",none") and "_stderr" not in k}


def run(arm, cards, units):
    from time import sleep, time
    def smi(i, field):
        return subprocess.check_output(["nvidia-smi", "-i", i, field, "--format=csv,noheader,nounits"], text=True).strip()
    assert len(cards) == 2 and len(set(cards)) == 2 and all(c.isdecimal() for c in cards)
    uuids = [smi(i,"--query-gpu=uuid") for i in cards]
    assert all("2080 Ti" in smi(i,"--query-gpu=name") for i in cards)
    assert len(set(uuids)) == 2
    drivers = [smi(i, "--query-gpu=driver_version") for i in cards]
    source_files = ("llava_entry.py", "llava_compat.py", "placement.py", "protocol.py")
    source_shas = {name: digest(HERE / name) for name in source_files}
    for u in units:
        parent = ROOT / arm / u["key"]
        parent.mkdir(parents=True, exist_ok=True)
        done = parent / "completed"
        if done.exists():
            validate(parent / done.read_text().strip(), u, arm)
            continue
        while True:
            with ExitStack() as leases:
                for uid in uuids:
                    lease = reserve_card(Path.home()/".cache/vtc-gpu-locks"/platform.node(),uid)
                    if lease is None:
                        break
                    leases.enter_context(lease)
                else:
                    if all(not smi(i,"--query-compute-apps=pid") and int(smi(i,"--query-gpu=memory.free")) >= 9000 for i in uuids):
                        folder = Path(tempfile.mkdtemp(prefix="attempt-",dir=parent))
                        env = dict(os.environ, CUDA_DEVICE_ORDER="PCI_BUS_ID", CUDA_VISIBLE_DEVICES=",".join(uuids),
                                   FOURIER_PLACEMENT="turing-pair", FOURIER_MIN_FREE_MIB="9000",
                                   FOURIER_NATIVE_SMOKE="0", TOKENIZERS_PARALLELISM="false",
                                   VTC_ATTEMPT=str(folder), VTC_TRACE=str(folder/"trace.jsonl"))
                        args = [sys.executable,str(HERE/"llava_entry.py"),"--model","llava","--model_args",f"arm={arm},conv_template=vicuna_v1,attn_implementation=sdpa,use_cache=true","--include_path",str(ROOT/"inputs"/u["key"]),"--tasks",TASK,"--batch_size","1","--log_samples","--output_path",str(folder)]
                        input_dir = ROOT / "inputs" / u["key"]
                        record = dict(arm=arm, chunk=u, path=str(folder), command=args, started=time(),
                                      devices=cards, uuids=uuids, drivers=drivers,
                                      placement="turing-pair/16+16", checkpoint=str(checkpoint(arm).resolve()),
                                      dataset_revision=DATA_REV, lmms_eval=REV,
                                      source_shas=source_shas, input_sha256=digest(input_dir / "raw.parquet"),
                                      task_sha256=digest(input_dir / "task.yaml"),
                                      scorer_sha256=digest(input_dir / "utils_rec.py"))
                        atomic(folder / "started.json", record)
                        print(arm, u["key"], "starting", ",".join(cards), str(folder), flush=True)
                        with (folder/"run.log").open("w") as log:
                            child = subprocess.Popen(args, env=env, stdout=log, stderr=subprocess.STDOUT,
                                                     start_new_session=True)
                            supervise(child, folder, lambda: None, atomic, 1800)
                        metrics = validate(folder,u,arm)
                        atomic(folder / "accepted.json", dict(record, ended=time(), metrics=metrics))
                        marker=folder/"completed"
                        marker.write_text(folder.name)
                        marker.replace(done)
                        print(arm,u["key"],"passed",flush=True)
                        break
            sleep(10)


def summary(units):
    from lmms_eval.utils import load_yaml_config

    native_path = Path(find_spec("lmms_eval").origin).parent / "tasks/refcoco"
    template = load_yaml_config(str(native_path / "_default_template_bbox_rec_yaml"), mode="full")
    scorers = {metric["metric"]: metric["aggregation"] for metric in template["metric_list"]}
    totals = {arm: dict.fromkeys(scorers, 0.0) for arm in ARMS}
    samples_per_arm = dict.fromkeys(ARMS, 0)
    for u in units:
        source = pq.read_table(ROOT / "inputs" / u["key"] / "raw.parquet",
                               columns=["question_id", "answer", "bbox"]).to_pylist()
        expected = [(row["question_id"], expression, row["bbox"])
                    for row in source for expression in row["answer"]]
        assert len(expected) == u["n"], u["key"]
        vanilla = None
        for arm in ARMS:
            parent = ROOT / arm / u["key"]
            folder = parent / (parent/"completed").read_text().strip()
            metrics = validate(folder, u, arm)
            assert metrics.keys() == scorers.keys(), (u["key"], arm)
            current = load(folder, TASK, u["n"])
            if arm == "vanilla":
                vanilla = current
            native_items = []
            for i, (question_id, expression, box) in enumerate(expected):
                pair(vanilla, current, i)
                row = current[0][i]
                target = json.loads(row["target"]) if isinstance(row["target"], str) else row["target"]
                width, height = current[1][i]["size"]
                x, y, w, h = box
                normalized = (x / width, y / height, (x + w) / width, (y + h) / height)
                assert len(target) == 4 and all(
                    isclose(v, t, rel_tol=1e-7, abs_tol=1e-8)
                    for v, t in zip(normalized, target)
                ), (u["key"], arm, i, "normalized target")
                doc = dict(question_id=question_id, answer=expression, bbox=target)
                assert row["input"] == template["doc_to_text"](doc), (u["key"], arm, i, "expression")
                replay = template["process_results"](doc, [answer(row)])
                assert all(row[k] == v for k, v in replay.items()), (u["key"], arm, i, "scorer payload")
                native_items.append(replay["refcoco_IoU"])
            for k, scorer in scorers.items():
                observed = metrics[k]
                replayed = scorer(native_items)
                assert isfinite(observed) and isclose(observed, replayed, abs_tol=1e-12), (u["key"], arm, k)
                totals[arm][k] += observed * u["n"]
            samples_per_arm[arm] += u["n"]
        print("verified chunk", u["key"], u["n"], "expressions across five arms", flush=True)
    assert all(n == N for n in samples_per_arm.values()), samples_per_arm
    mean_scores = {arm: {k: v / N for k, v in sums.items()} for arm, sums in totals.items()}
    record = dict(dataset_revision=DATA_REV, lmms_eval=REV, split="val", chunks=len(units),
                  expressions_per_arm=N, samples_per_arm=samples_per_arm, metrics=mean_scores)
    atomic(ROOT / "summary.json", record)
    print(json.dumps(record,indent=2))


if __name__ == "__main__":
    import fcntl
    offline()
    parser=argparse.ArgumentParser(description=__doc__)
    sub=parser.add_subparsers(dest="command",required=True)
    sub.add_parser("prepare")
    sub.add_parser("summary")
    r=sub.add_parser("run")
    r.add_argument("arm",choices=ARMS)
    r.add_argument("--gpus",required=True,help="Two physical gpu39 indices separated by comma")
    r.add_argument("--chunk", help="Run or revalidate just this manifest key")
    args=parser.parse_args()
    ROOT.mkdir(parents=True,exist_ok=True)
    with (ROOT/"prepare.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        units=prepare()
    if args.command=="run":
        if args.chunk is not None:
            units = [u for u in units if u["key"] == args.chunk]
            if not units:
                r.error(f"Unknown chunk key: {args.chunk}")
        with (ROOT/(args.arm+".lock")).open("a") as lock:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            run(args.arm,args.gpus.split(","),units)
    elif args.command=="summary":
        summary(units)
    else:
        print(len(units),"units;",sum(u["n"] for u in units),"expressions",ROOT)

