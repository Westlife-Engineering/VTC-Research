"""Record and verify one GPU41 run without modifying the shared topic index.

The dispatch account and acceptance proofs are issued before registration.
The final snapshot includes the working sources and the research log. GPU
stages each retain their own earlier immutable archive and command record.
"""
import argparse
from collections import Counter
import csv
import json
from pathlib import Path
import platform
import sys
import subprocess

from .config import EXP, digest, load_pilot
from .inc_account import intervals, read
from .inc_dispatch import snapshot
from .runlog import write_json


def uri(p):
    assert p.is_absolute() and p.exists()
    return "ssh://gpu41"+str(p)


def checked(path):
    return dict(uri=uri(path),state="available",retention="key",
                size_bytes=path.stat().st_size,sha256=digest(path))


def inclusion(file):
    parts = file.parts
    # Exclude compiled code caches, disposable CPU dry runs and transient locks.
    if any(k in parts for k in ("tmp","compiled","cuda","__pycache__",".pytest_cache","progress")):
        return False
    return file.name not in ("MANIFEST.increment.sha256",".lock") and file.name!="inc.lock"


def inventory(root):
    out = root/"MANIFEST.increment.sha256"
    assert not out.with_suffix(".part").exists()
    keep = sorted(f for f in root.rglob("*") if inclusion(f.relative_to(root)) and f.is_file())
    count = Counter()
    n_bytes = 0
    with out.with_suffix(".part").open("x") as h:
        for f in keep:
            rel = f.relative_to(root)
            assert f.resolve().is_relative_to(root) and not f.is_symlink()
            print(digest(f),rel.as_posix(),file=h,sep="  ")
            count[rel.parts[0]]+=1
            n_bytes+=f.stat().st_size
    if out.exists():
        if digest(out)!=digest(out.with_suffix(".part")):
            raise ValueError(f"archive changed under {root}")
        out.with_suffix(".part").unlink()
    else:
        out.with_suffix(".part").rename(out)
    return dict(files=len(keep),size_bytes=n_bytes,groups=dict(count),manifest=checked(out))


def resources(acct,root):
    a=read(acct/"account.json")
    assert str(root) in a["roots"] and not a["stages"]
    def records(name):
        path = acct/name
        assert digest(path)==a["outputs"][name]
        with path.open() as f:
            return [z for z in csv.DictReader(f) if z["run"]==root.name]
    waves,jobs = records("waves.csv"),records("workers.csv")
    statuses = {r["stage"]:r["outcome"] for r in waves}
    assert len(waves)==len(statuses) and set(statuses)=={
           f.name.removesuffix(".queue.json") for f in (root/"config").glob("*.queue.json")}
    window=intervals([(float(z["start"]),float(z["end"])) for z in jobs])
    commands = []
    queues = {}
    for z in waves:
        stage = z["stage"]
        path = root/"config"/(stage+".queue.json")
        assert z["queue_sha256"]==digest(path)
        queues[stage]=z["queue_sha256"]
        if z["dispatch_sha256"] and int(z["workers"]):
            commands.append(["$E002_PY","-B","-u","-m","e002.inc_dispatch",stage])
    config = root/"provenance/configuration.json"
    write_json(config,dict(initial=digest(root/"provenance/initial.json"),queues=queues,
                           files={f.name:digest(f) for f in sorted((root/"config").glob("*.json"))}))
    failed = [z["stage"]+"/"+z["job"] for z in jobs if not int(z["passed"])]
    cost = lambda rows: sum(float(t["worker_s"]) for t in rows)/3600
    figures = dict(**window,gpu_hours=cost(jobs),failed_gpu_hours=cost(z for z in jobs if not int(z["passed"])),
                  stages=dict(Counter(statuses.values())),workers=len(jobs),failures=failed,
                  accepted_answer_records=sum(int(z["answer_rows"])*int(z["passed"]) for z in jobs),
                  sampled_peak_mib=max(int(z["peak_sampled_mib"]) for z in jobs),
                  captures=len([z for z in waves if z.get("holds")]))
    return config,commands,figures

def prepare(root,acct,hold,suffix="final"):
    orig = read(root/"provenance/initial.json")
    pilot = load_pilot()
    rids = orig["parent_run_ids"]
    host = orig["hardware"]
    run = root.name
    assert host=="gpu41" and run==orig["run_id"] and root==Path(orig["run"]) and rids
    assert not (EXP/"results/runs"/(run+".json")).exists()
    assert orig["head"]==subprocess.check_output(["git","-C",str(EXP),"rev-parse","HEAD"]).decode().strip()
    assert orig["plan_sha256"]==digest(EXP/"PLAN.md")==digest(root/"provenance/PLAN.md")
    assert digest(root/"provenance/pilot.json")==digest(EXP/"pilot.json")
    parent = Path(orig["parent"])
    manifest = (root/"dataset" if (root/"dataset").is_dir() else parent)/"data/MANIFEST.sha256"
    audit = read(hold)
    assert audit["complete"] and sorted(map(int,audit["cards"]))==sorted(orig["cards"])
    for entry in audit["cards"].values():
        assert entry["mib"]>=12000 and entry["account"]=="zengzx"
    origin = root/"provenance/initial.json"
    environment = root/"provenance/pip.freeze"
    config,commands,figures=resources(acct,root)
    source = root/"provenance"/suffix
    if not source.exists():
        snapshot(root,suffix)
    pack = source/"source.tar.gz"
    proof = read(source/"source.json")
    assert proof["tar_sha256"]==digest(pack) and proof["head"]==orig["head"]
    assert all(digest(EXP/k)==s for k,s in proof["files"].items())
    audit_files = sorted((root/"summary").glob("*/audit.json"))
    manifest_digest = digest(manifest)
    mode = "expansion" if (root/"dataset").exists() else "parent"
    samples = root/"acceptance"/(mode+".json")
    critical = [origin,config,manifest,samples,environment,source/"source.json",pack,hold,
                acct/"account.json",acct/"waves.csv",acct/"workers.csv"]
    if (root/"config/preregistered.json").exists():
        critical.append(root/"config/preregistered.json")
    if mode=="expansion":
        critical.extend([root/"acceptance"/("cache-"+k+".json") for k in ("R1","R2")])
    relative = EXP.relative_to(EXP.parents[4])/"results/increment"
    release = read(EXP/"results/increment/manifest.json")
    tag, = [k for k,v in release["roots"].items() if v==str(root)]
    assert release["roots"][tag]==str(root)
    from .inc_release import STUDIES,destination
    deferred = release["deferred"]
    assert "account" not in deferred
    for key in deferred:
        path = Path(release["roots"][destination(key)])/"summary"/STUDIES[key]/"audit.json"
        assert not path.exists(),f"missing accepted study {path}"
    files = sorted(t+".csv" for t,rec in release["outputs"].items() if tag in rec["runs"])
    files += ["compare.html","windows.html","manifest.json","README.md"]
    assert len(files)==len(set(files)) and "waves.csv" in files
    critical.append(EXP/"results/increment/manifest.json")
    records = [str(relative/name) for name in files]
    cost = [dict(task="resources",split="discovery",name=k,arm="all",
                 value=figures[k],unit=unit,source=str(relative/"waves.csv"))
            for k,unit in (("gpu_hours","GPU·h"),("elapsed_s","s"),("failed_gpu_hours","GPU·h"))]
    primary = dict(R="history",X="x-native",Y="y-native",W="w-native")[tag]
    assert primary in release["outputs"]
    if primary in release["outputs"]:
        f = EXP/"results/increment"/(primary+".csv")
        assert digest(f)==release["outputs"][primary]["sha256"]
        with f.open() as s:
            for x in csv.DictReader(s):
                if x["arm"].removesuffix(".r2") not in ("q16.pool","core12.pool","core12.avg64",
                         "late24.avg64","q16.full","full.full","late24.avg144"):
                    continue
                for k,unit in (("n","pairs"),("hits","count"),("fp","count"),("within_auc","AUROC"),
                               ("batch_hit10","count"),("batch_fp10","count")):
                    if tag=="R":
                        k=k.removeprefix("batch_")
                    if k in x and x[k]:
                        cost.append(dict(task="binary",split="discovery-"+tag,arm=x["arm"],name=k,
                            value=float(x[k]) if k=="within_auc" else int(x[k]),unit=unit,
                            source=str(relative/f.name)))
    for s in records:
        assert (EXP.parents[4]/s).is_file(),s
    if tag=="W":
        critical += [root/"config/t6-sensitivity.json",root/"config/t7-one-call.json",root/"config/t8-protocol.json"]
        assert any(t.startswith("latency-") for t in files)
        assert {"candidate-folds.csv","candidate-examples.csv"}<=set(files)
        assert ("candidate-traces.csv" in files)==("entry" not in deferred)
    assets=inventory(root)
    return dict(run_id=run,parent_run_ids=rids,experiment_id="E002",kind="inference",status="passed",
        artifact_uri=uri(root),source_records=records,branch="gpu41/lightweight-training-e002",
        git_commit=orig["head"],working_tree_hash=digest(pack),snapshot_uri=uri(pack),
        config_hash=digest(config),command=commands,dispatch_env=dict(E002_RUN=str(root)),
        model_revision={k:pilot["revisions"][k] for k in (("qwen","ad_copilot") if tag in "RX" else ("qwen",))},
        dataset_revision=dict(revision=pilot["revisions"]["real_iad"],split="Real-IAD train discovery",
                              manifest_sha256=manifest_digest),
        evaluator_revision=dict(scoring_sha256=digest(EXP/"e002/scoring.py"),primary="first-token",
                       choice="strict",parse_rule_sha256=digest(parent/"acceptance/parse-rule.json")),
        hardware=dict(host=host,gpu_model="GeForce RTX 3090",cards={k:z["uuid"] for k,z in audit["cards"].items()}),
        environment=dict(python=platform.python_version(),pip_freeze_uri=uri(environment),
                         pip_freeze_sha256=digest(environment)),
        gpu_hours=figures["gpu_hours"],accounting=figures,
        acceptance=dict(deferred_studies=[k for k in deferred if destination(k)==tag],
                        verified_cards=sorted(map(int,audit["cards"])),audits=len(audit_files),
                        held_after_all_stages=audit["time"],manifest=manifest_digest,
                        archive_sha256=assets["manifest"]["sha256"],archive_files=assets["files"],
                        attempted_workers=figures["workers"],failed_attempts=len(figures["failures"])),
        evidence=[checked(f) for f in critical]+[assets["manifest"]],metrics=cost,
        note="Exploratory, original 18 discovery products. Includes unsuccessful attempts and their time. "
             "Each wave has its own command, input fingerprints and source archive. "
             "See REPORT-INCREMENT.md and RUNBOOK-INCREMENT.md for corrected analyses and negative evidence.")

def check_archive(root,manifest):
    known=set()
    for line in manifest.read_text().splitlines():
        signature,rel=line.split("  ",1)
        path=root/rel
        assert rel not in known and path.resolve().is_relative_to(root)
        assert digest(path)==signature, rel
        known.add(rel)
    actual={p.relative_to(root).as_posix() for p in root.rglob("*")
            if inclusion(p.relative_to(root)) and p.is_file()}
    assert known==actual, known.symmetric_difference(actual)
    return len(known)


def confirm(dst,root,raw):
    data=read(dst)
    assert data["artifact_uri"]==uri(root)
    for row in data["evidence"]:
        assert row["uri"].startswith("ssh://gpu41/")
        f=Path(row["uri"].removeprefix("ssh://gpu41"))
        assert row==checked(f),f
    if raw:
        assert check_archive(root,root/"MANIFEST.increment.sha256")==data["acceptance"]["archive_files"]
    return data


def run(hold=None,raw=False):
    repo=EXP.parents[4]
    sys.path.insert(0,str(repo/"tools"))
    import repository
    import build_index
    from .inc_release import verify

    assert repository.ROOT==repo
    release=EXP/"results/increment"
    n,m=verify(release)
    active=read(release/"manifest.json")["roots"]
    assert set(active)==set("RXYW")
    roots=[Path(active[key]) for key in "RXYW"]
    names=[EXP/"results/runs"/(p.name+".json") for p in roots]
    acct=roots[0]/"summary/account"
    assert read(acct/"account.json")["roots"]==list(map(str,roots))
    before=build_index.summaries(repo,EXP,"E002",{})
    assert set(before)=={EXP/"results"/k for k in ("acceptance.json","runs.jsonl","metrics.csv")}
    if hold:
        assert hold.resolve()==hold and hold.is_file() and hold.parent in {d/"logs" for d in roots}
        assert hold.name.startswith("holds-")
        assert not any(p.exists() for p in names)
        assert all(p.read_text()==s for p,s in before.items())
    previous=None
    new={}
    for path,r in zip(names,roots,strict=True):
        if hold:
            doc=prepare(r,acct,hold)
        else:
            doc=confirm(path,r,raw)
        repository.verify_run(path,doc,"E002",repo)
        if previous is not None:
            assert doc["parent_run_ids"]==[previous]
        for parent in doc["parent_run_ids"]:
            assert (path.parent/(parent+".json")).is_file() or parent==previous
        previous=doc["run_id"]
        new[path]=doc
        print(previous,doc["gpu_hours"],doc["acceptance"],flush=True)
    if hold:
        for f,v in new.items():
            assert not f.exists()
            write_json(f,v)
        for f,v in build_index.summaries(repo,EXP,"E002",{}).items():
            assert f in before and f.read_text()==before[f]
            f.write_text(v)
    after=build_index.summaries(repo,EXP,"E002",{})
    assert all(p.read_text()==s for p,s in after.items())
    assert all(read(f)==v for f,v in new.items())
    print(f"E002 registrations {len(new)}, evidence tables {n}, input signatures {m}")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    group=parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--register",metavar="FINAL_HOLD_REPORT",type=Path)
    group.add_argument("--verify",action="store_true")
    parser.add_argument("--raw",action="store_true")
    args=parser.parse_args()
    assert not args.raw or args.verify
    run(args.register,args.raw)
