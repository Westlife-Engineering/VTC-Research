"""Record the final E002 discovery continuation. No Git operations or shared-index edits.

The initial plan and immutable parent remain byte-identical. Each dispatch
has its own archived code and command. Only the experiment's local run record
and the three repository-derived E002 tables are written on registration.
"""
import argparse
import csv
from pathlib import Path
import platform
import shlex
import subprocess
import sys

from . import inc_close as base, inc_continue_release as release
from .config import EXP, digest, load_pilot
from .inc_account import read
from .inc_continue_init import verify_child
from .inc_dispatch import snapshot
from .inc_fuse import require
from .inc_resume import history
from .runlog import write_json

REPO = EXP.parents[4]
REL = release.OUT.relative_to(REPO)
REQUIRED = {"history","spacing","sender","compete","affinity"}


def check_receipts(root):
    """Recheck every study input and every audit-backed output, including the large raw tables."""
    seen = {}
    for study in sorted(REQUIRED):
        for folder in (study,study+"-stats"):
            f = root/"summary"/folder/"audit.json"
            doc = read(f)
            require(doc["n"]==(351 if study=="sender" else 360) and
                    doc["manifest"]==digest(root/"dataset/data/MANIFEST.sha256"), "source population "+folder)
            if folder.endswith("-stats"):
                require(doc["draws"]==4000 and doc["seed"]==42, "inference spec")
            require(doc["inputs"] and doc["sha"] and doc["command"],"audit content")
            for name,h in doc["inputs"].items():
                path = Path(name)
                require(path.is_absolute() and seen.setdefault(path,h)==h, "conflicting inputs "+name)
            for leaf,h in doc["sha"].items():
                path = f.with_name(leaf)
                require(seen.setdefault(path,h)==h, "conflicting table "+leaf)
    for path,h in seen.items():
        require(digest(path)==h, "audit input changed "+str(path))
    return len(seen)


def metric_rows(figures):
    """Store rates in [0,1] or signed differences. D has within-model log-score units."""
    def emit(source,task,arm,key,value,unit):
        return dict(source=str(REL/source),task=task,split="discovery-X-reuse",arm=arm,
                    name=key,value=float(value),unit=unit)
    for key,unit in (("gpu_hours","GPU·h"),("elapsed_s","s"),("failed_gpu_hours","GPU·h")):
        yield emit("cost.csv","resources","all",key,figures[key],unit)

    def values(file):
        with (release.OUT/file).open() as f:
            yield from csv.DictReader(f)
    filename = "sender-main.csv"
    for r in values(filename):
        if (r["stratum"]=="all" and r["contrast"]=="O.V-N" and r["kind"] in ("k","v","kv")
                and r["term"]=="E" and r["metric"] in ("W","yes") and r["model"] in ("ad","qwen")):
            yield emit(filename,"V1",".".join(r[k] for k in ("model","support","kind")),
                       "T_minus_P_"+r["metric"],r["value"],"rate difference")
    filename = "compete-arms.csv"
    for r in values(filename):
        if r["arm"] in ("a","y") and r["metric"] in ("within_auc","N_yes","V_binary","hit10","fp10"):
            yield emit(filename,"V7",r["support"]+"."+r["arm"],r["metric"],r["value"],"rate")
    for study,key in (("history","O5"),("spacing","O6")):
        filename = study+"-main.csv"
        for r in values(filename):
            if r["model"] not in ("ad","qwen") or len(r["contrast"])!=1:
                continue
            if (r["term"],r["metric"]) in (("same","D"),("A","D"),("same","within_auc")):
                yield emit(filename,key,".".join(r[k] for k in ("model","support","contrast")),
                    r["term"]+"_"+r["metric"],r["value"],"log-score" if r["metric"]=="D" else "AUROC")
    filename = "affinity-main.csv"
    for r in values(filename):
        if (r["model"] in ("ad","qwen") and r["metric"]=="H" and r["term"]=="A" and r["gap"] in ("26","102")
                and r["phase"] in ("live","center") and r["role"]=="normal"):
            yield emit(filename,"O7",".".join(r[k] for k in ("model","support","gap","phase")),
                       "normal_same_minus_shift_H",r["value"],"conditional probability difference")


def prepare(root,release_proof):
    orig = read(root/"provenance/initial.json")
    pilot = load_pilot()
    x = history(root)
    require(x!=root and orig["run_id"]==root.name and orig["parent_run_ids"]==[x.name] and
            orig["head"]==subprocess.check_output(["git","-C",str(EXP),"rev-parse","HEAD"],text=True).strip()
            and orig["hardware"]=="gpu41","continuation identity")
    parent = read(root/"acceptance/parent.json")
    require(verify_child(x,root)==parent,"input copy")
    require(orig["plan_sha256"]==digest(EXP/"PLAN.md")==digest(root/"provenance/PLAN.md")
            and digest(EXP/"pilot.json")==digest(root/"provenance/pilot.json"), "plan or protocol drift")
    parse = Path(read(x/"provenance/initial.json")["parent"])/"acceptance/parse-rule.json"
    require(digest(parse)==read(EXP/"results/runs"/(x.name+".json"))["evaluator_revision"]["parse_rule_sha256"],
            "parent parser changed")
    release_doc = read(release_proof)
    require(release_proof==root/"logs/released-final.json" and release_doc["complete"]
            and sorted(map(int,release_doc["cards"]))==orig["cards"] and
            all(not z["hold"] and not z["own_workers"] for z in release_doc["cards"].values()) and
            not list((root/"logs").glob("gpu-*-restore.json")), "final GPU checks")
    again = read(root/"logs/release-recheck.json")
    require(again["complete"] and all(again[k]==release_doc[k] for k in ("host","root","stage","supervisor"))
            and again["cards"].keys()==release_doc["cards"].keys() and
            all(not z["hold"] and not z["own_workers"] and
                all(z[field]==release_doc["cards"][k][field] for field in
                    ("account","uuid","controller","controller_start","workers")) for k,z in again["cards"].items()),
            "independent recheck required")
    account = root/"summary/account"
    cfg,commands,figures = base.resources(account,root)
    terminal = [v for v in commands if v[-1]==release_doc["stage"]]
    require(len(terminal)==1,"missing final dispatch")
    terminal[0].append("--release-on-success")
    audits = sorted((root/"summary").glob("*/audit.json"))
    require(len(audits)==10 and {v.parent.name for v in audits}==REQUIRED|{k+"-stats" for k in REQUIRED},
            "missing study audit")
    for f in audits:
        argv = shlex.split(read(f)["command"])
        require("-m" in argv and argv[argv.index("-m")+1].startswith("e002.inc_") and
                argv[argv.index("--root")+1]==str(root), "analysis provenance "+str(f))
        commands.append(argv)
    manifest = release.OUT/"manifest.json"
    files = sorted(t+".csv" for t in read(manifest)["outputs"])
    files += ["readout.html","manifest.json","README.md"]
    require(all((release.OUT/k).is_file() for k in files), "missing output")
    release_records = [str(REL/k) for k in files]
    release_records += [str(REL.parents[1]/k) for k in ("RESUME.md","REPORT-RESUME.md","RUNBOOK-RESUME.md","ROUTING.md")]
    require(all((REPO/p).is_file() for p in release_records),"missing notes")
    metrics = list(metric_rows(figures))
    counts = {task:sum(z["task"]==task for z in metrics) for task in {z["task"] for z in metrics}}
    require(counts=={"resources":3,"V1":24,"V7":20,"O5":48,"O6":48,"O7":16},"metric coverage "+str(counts))
    source = root/"provenance/final"
    if not source.exists():
        snapshot(root,"final")
    pack = source/"source.tar.gz"
    proof = read(source/"source.json")
    require(proof["head"]==orig["head"] and digest(pack)==proof["tar_sha256"] and
            all(digest(EXP/k)==v for k,v in proof["files"].items()),"final snapshot drift")
    env = root/"provenance/pip.freeze"
    critical = [root/"provenance/initial.json",cfg,env,root/"dataset/data/MANIFEST.sha256",
                root/"acceptance/parent.json",source/"source.json",pack,release_proof,
                root/"logs/release-recheck.json",account/"account.json",account/"waves.csv",
                account/"workers.csv",manifest,*audits]
    evidence = check_receipts(root)
    archive = base.inventory(root)
    return dict(run_id=root.name,parent_run_ids=[x.name],experiment_id="E002",kind="inference",status="passed",
        artifact_uri=base.uri(root),source_records=release_records,branch="gpu41/lightweight-training-e002",
        git_commit=orig["head"],working_tree_hash=digest(pack),snapshot_uri=base.uri(pack),
        config_hash=digest(cfg),command=commands,dispatch_env=dict(E002_RUN=str(root)),
        model_revision={k:pilot["revisions"][k] for k in ("qwen","ad_copilot")},
        dataset_revision=dict(revision=pilot["revisions"]["real_iad"],split="Real-IAD train discovery X reuse",
                              manifest_sha256=parent["data"]),
        evaluator_revision=dict(scoring_sha256=digest(EXP/"e002/scoring.py"),primary="first-token",
                                choice="strict",parse_rule_sha256=digest(parse)),
        hardware=dict(host="gpu41",gpu_model="GeForce RTX 3090",
                      cards={k:v["uuid"] for k,v in release_doc["cards"].items()}),
        environment=dict(python=platform.python_version(),pip_freeze_uri=base.uri(env),pip_freeze_sha256=digest(env)),
        gpu_hours=figures["gpu_hours"],accounting=figures,
        acceptance=dict(studies=["V7","V1","O5","O6","O7"],new_pairs=0,manifest=parent["data"],
                        verified_cards=orig["cards"],released_after_last_stage=release_doc["time"],
                        attempted_workers=figures["workers"],failed_attempts=len(figures["failures"]),
                        audits=len(audits),audit_artifacts=evidence,
                        archive_sha256=archive["manifest"]["sha256"],archive_files=archive["files"]),
        evidence=[base.checked(f) for f in critical]+[archive["manifest"]],metrics=metrics,
        note="Real-IAD X reused within 18 training discovery products. O7 is a CPU diagnostic. "
             "Preserve all failed attempts. All authorized holds released after final O6. "
             "See REPORT-RESUME.md and RUNBOOK-RESUME.md for interpretation, limitations and evidence.")


def main(register=False,raw=False):
    sys.path.insert(0,str(REPO/"tools"))
    import repository,build_index
    require(__debug__ and repository.ROOT==REPO,"repository")
    n,m = release.verify(release.OUT)
    root = Path(read(release.OUT/"manifest.json")["roots"]["Z"])
    dest = EXP/"results/runs"/(root.name+".json")
    before = build_index.summaries(REPO,EXP,"E002",{})
    require(set(before)=={EXP/"results"/k for k in ("acceptance.json","metrics.csv","runs.jsonl")}
            and all(f.read_text()==v for f,v in before.items()),"repository summaries differ")
    if register:
        require(not dest.exists() and not raw, "register once")
        doc = prepare(root,root/"logs/released-final.json")
        repository.verify_run(dest,doc,"E002",REPO)
        write_json(dest,doc)
        for f,v in build_index.summaries(REPO,EXP,"E002",{}).items():
            require(f in before and f.read_text()==before[f], "unrelated changes to index")
            f.write_text(v)
    doc = base.confirm(dest,root,raw)
    repository.verify_run(dest,doc,"E002",REPO)
    require(doc["parent_run_ids"]==[history(root).name],"lineage")
    if raw:
        require(check_receipts(root)==doc["acceptance"]["audit_artifacts"],"raw audit coverage")
    require(all(f.read_text()==v for f,v in build_index.summaries(REPO,EXP,"E002",{}).items()), "index drift")
    print(doc["run_id"],doc["acceptance"],f"{n} tables, {m} input signatures")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    group=parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--register",action="store_true")
    group.add_argument("--verify",action="store_true")
    parser.add_argument("--raw",action="store_true")
    args=parser.parse_args()
    main(args.register,args.raw)
