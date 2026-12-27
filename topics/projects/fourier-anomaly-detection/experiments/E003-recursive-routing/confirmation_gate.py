"""Once-only access to a signed-off, retrospective evaluation. No manifest reads at import."""
from __future__ import annotations

from collections import Counter
import os

from control import E,R,get,put,sha,digest,now,lock,holding,occupied,disks
import research_limit as window

# Tags and paths are fixed in records/CB01.md, including the single timing retry for OOM.
MARK=R/"state/opened-B.json"
FREEZE=E/"configs/CB01_lock.json"
ROLES={"CB01q":["B"],"CB01t":["latency_warm","latency_B"],
       "SCB01":["B","calibration","latency_B","latency_warm"]}
ROLES.update(CB01tr=ROLES["CB01t"],SCB01r=ROLES["SCB01"])
END=R/"state/closed-B.json"
HIDDEN={"B","latency_B"}
GPU=("CB01q","CB01t","CB01tr")
SCORES=("SCB01","SCB01r")
TIMING_ERROR="attempt-001/shard-00/error.json"
READS={"CB01t":("CB01q",),"CB01tr":("CB01q",),
       "SCB01":("CB01q","CB01t"),"SCB01r":("CB01q","CB01tr")}


def sync_directory(path):
    fd=os.open(path,os.O_DIRECTORY|os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def member(obj,cfg):
    name=cfg["name"]
    assert name in ROLES and cfg["samples"]==ROLES[name]
    assert obj["version"]==1 and obj["batch"]=="B01"
    assert obj["configs"][name]==digest(cfg) and cfg["confirmation"]==obj["key"]
    assert cfg["decision"]=="records/CB01.md"
    if name=="CB01q":
        assert cfg["stage"]=="confirmation" and cfg["level"]=="complete"
    elif name in ("CB01t","CB01tr"):
        assert cfg["stage"]=="latency" and cfg["pool"]=="latency_B"
    else:
        assert cfg["kind"]=="score-only" and cfg["program"]=="confirmation_report.py"
    return obj


def bundle():
    """Read the immutable opening proof. Also usable for terminal accounting after stop."""
    if not MARK.is_file() or not FREEZE.is_file():
        raise PermissionError("confirmation is sealed")
    opened=get(MARK)
    assert opened["lock"]==sha(FREEZE) and opened["deadline"]==window.END
    seal=get(FREEZE)
    assert opened["key"]==seal["key"] and opened["candidate"]==seal["candidate"]
    assert opened["batch"]==seal["batch"]=="B01"
    return seal


def registered(root,name,status,config_hash,*files):
    """Verify both copies of the registered evidence before accepting a terminal state."""
    reg=get(root/"register.json")
    assert reg==get(E/"results/runs"/(root.name+".json"))
    assert reg["run_id"]==root.name and reg["phase"]==name and reg["status"]==status
    assert reg["config_hash"]==config_hash
    for k in files:
        path=root/k
        links=[a for a in reg["evidence"] if a["uri"]=="ssh://gpu41"+str(path)]
        assert len(links)==1 and links[0]["sha256"]==sha(path)
    return reg


def gpu_record(seal,name):
    assert name in GPU
    frozen=get(R/"queue"/(name+".json"))
    root=R/"runs"/frozen["run_id"]
    assert frozen==get(root/"frozen.json") and frozen["config"]["name"]==name
    member(seal,frozen["config"])
    assert frozen["assets"]==seal["assets"] and frozen["config_hash"]==seal["configs"][name]
    assert frozen["environment"]==seal["environment"]
    state=get(root/"state.json")
    assert state["run_id"]==root.name
    status={"verified":"passed","failed":"failed","incomplete":"incomplete"}[state["status"]]
    files=["frozen.json","state.json"]
    if status=="passed":
        assert state["receipt"]==sha(root/"review.json")
        files.append("review.json")
    reg=registered(root,name,status,frozen["config_hash"],*files)
    if name=="CB01t":
        error=root/TIMING_ERROR
        signed=[a["sha256"] for a in reg["evidence"] if a["uri"]=="ssh://gpu41"+str(error)]
        assert signed==([sha(error)] if error.is_file() else []),"unverified timing failure"
    return root,state


def retryable(root,state):
    """Only the first timing job can consume this exception. Never start a job here."""
    error=root/TIMING_ERROR
    return (state["status"]=="failed" and len(state["workers"])==1
            and type(state["workers"][0]["rc"]) is int and state["workers"][0]["rc"]!=0
            and not (root/"interference.jsonl").exists()
            and error.is_file() and get(error)["oom"] is True)


def _score_guard(name):
    for tag in SCORES:
        path=R/"analyses"/(tag+".json")
        if path.exists():
            item=get(path)
            if (item["status"]!="running" or tag!=name
                    or item["pid"] not in (os.getpid(),os.getppid())):
                raise PermissionError("confirmation scoring already claimed or terminal")
            if (R/"runs"/item["run_id"]/"receipt.json").exists():
                raise PermissionError("confirmation receipt already written")


def check(cfg):
    window.admit(R)
    if END.exists():
        raise PermissionError("confirmation is sealed")
    seal=bundle()
    member(seal,cfg)
    _score_guard(cfg["name"])
    if cfg["name"] in ("CB01tr","SCB01r"):
        assert retryable(*gpu_record(seal,"CB01t"))
    assert all(sha(E/path)==h for path,h in seal["files"].items())
    assert sha(R/"provenance/assets.json")==seal["environment"]
    return seal


def verify_assets(cfg,paths):
    """Call after launch.allocation hashes every GPU asset, at freeze and precheck."""
    assert cfg["name"] in GPU
    seal=check(cfg)
    assert set(paths)=={str(R/k) for k in cfg["assets"]}
    assert paths==seal["assets"],"confirmation asset drift after seal"


def _phase(seal,name,*,reading=False):
    """No fresh manifest access for a completed phase, even before terminal closure."""
    if name in GPU:
        path=R/"queue"/(name+".json")
        if path.exists():
            frozen=get(path)
            assert frozen["config"]["name"]==name
            member(seal,frozen["config"])
            root=R/"runs"/frozen["run_id"]
            assert frozen==get(root/"frozen.json") and frozen["assets"]==seal["assets"]
            assert frozen["environment"]==seal["environment"]
            state=get(root/"state.json")
            assert state["run_id"]==root.name
            allowed=("running","needs-review") if reading else ("ready","running","needs-review")
            if state["status"] not in allowed:
                raise PermissionError("GPU phase no longer active")
        elif reading:
            raise PermissionError("GPU phase has not started")
    elif reading:
        # Study claims are written after the admission hashes, before dispatch.
        # check() already verified the active issuer PID and absence of a receipt.
        if not (R/"analyses"/(name+".json")).is_file():
            raise PermissionError("confirmation score has not been claimed")
    if name!="CB01q":
        assert gpu_record(seal,"CB01q")[1]["status"]=="verified"
    if name in SCORES:
        source="CB01tr" if name=="SCB01r" else "CB01t"
        assert gpu_record(seal,source)[1]["status"]=="verified"


def parent_input(tag,scope,*,metadata=False):
    """Restrict even registered predictions to the exact frozen child and phase."""
    name=scope.get("name") if isinstance(scope,dict) else None
    if tag not in READS.get(name,()) or (metadata and name not in SCORES):
        raise PermissionError("not an authorized confirmation parent")
    seal=check(scope)
    if metadata and any((R/"analyses"/(s+".json")).exists() for s in SCORES):
        raise PermissionError("confirmation score already claimed")
    _phase(seal,name,reading=not metadata)
    root,state=gpu_record(seal,tag)
    assert state["status"]=="verified"
    if name in SCORES:
        assert tag in scope["parents"]
        if not metadata:
            claim=get(R/"analyses"/(name+".json"))
            job=get(R/"runs"/claim["run_id"]/"study.json")
            assert job["run_id"]==claim["run_id"] and job["config"]==scope
            assert job["parents"][scope["parents"].index(tag)]==root.name
            assert job["receipts"][tag]==state["receipt"]
    else:
        # The timing worker is blind. Only post-run acceptance can join quality rows.
        frozen=get(R/"queue"/(name+".json"))
        if get(R/"runs"/frozen["run_id"]/"state.json")["status"]!="needs-review":
            raise PermissionError("cannot read quality predictions during timing")
        assert root.name in frozen["parent_run_ids"] and set(scope["quality"].values())=={tag}
    return root,state


def closed_report(tag):
    """Receipt of the one terminal score, for the aggregate exporter only."""
    from close_confirmation import _score
    if tag not in SCORES or not END.is_file():
        raise PermissionError("no closed confirmation report")
    end=get(END)
    if end.get("phase")!=tag or end.get("registered")!="passed":
        raise PermissionError("no accepted score for this terminal phase")
    seal=bundle()
    assert end["opened"]==sha(MARK) and end["freeze"]==sha(FREEZE)
    assert end["key"]==seal["key"] and end["candidate"]==seal["candidate"]
    proof=_score(seal,tag,get(R/"analyses"/(tag+".json")))
    assert all(end[k]==v for k,v in proof.items())
    root=R/"runs"/proof["run_id"]
    return root,get(root/"receipt.json")["outputs"]


def path_for(key,cfg,*,reading=False):
    """Only the exact frozen jobs can opt in. A-only callers have no B read path."""
    from launch import SPLIT,SPLIT_SHA
    seal=check(cfg)
    assert key in HIDDEN and key in cfg["samples"]
    _phase(seal,cfg["name"],reading=reading)
    assert sha(SPLIT)==seal["split"]==SPLIT_SHA
    f=R/"manifests"/(key+".jsonl")
    meta=get(SPLIT)["files"][f.name]
    assert meta==seal["locks"][key] and f.stat().st_size==meta["bytes"]
    assert sha(f)==meta["sha256"]
    return f


def verified_rows(key,cfg):
    from verify_run import readlines
    data=list(readlines(path_for(key,cfg,reading=True)))
    assert key in HIDDEN
    assert len(data)==len({s["id"] for s in data})==len({s["group_id"] for s in data})
    assert all(r["role"]=="B" for r in data)
    want={"B":{"MVTec":860,"VisA":646},"latency_B":{"MVTec":100,"VisA":100}}
    assert Counter(r["dataset"] for r in data)==want[key]
    if key=="latency_B":
        assert Counter((r["dataset"],r["label"]) for r in data)=={(ds,y):50 for ds in want[key] for y in (0,1)}
    return data


def open_frozen(seal):
    """After both A regressions and a second full A admission check. No B access in here."""
    from launch import FROZEN
    from study import INDEX
    with lock("registration",wait=True):
        window.admit(R,3*3600)
        assert holding() and not occupied("workers") and not occupied("scheduler")
        assert not MARK.exists() and not END.exists()
        assert not any(get(p)["status"]=="running" for p in INDEX.glob("*.json"))
        assert all(not (folder/(k+".json")).exists() for folder in (INDEX,FROZEN) for k in ROLES)
        assert set(seal["configs"])==set(ROLES) and set(seal["locks"])==HIDDEN
        assert all(sha(E/path)==h for path,h in seal["files"].items())
        assert seal["assets"] and all(sha(k)==v for k,v in seal["assets"].items())
        assert sha(R/"provenance/assets.json")==seal["environment"]
        assert seal["ranking"][0]==seal["candidate"] and seal["candidate"]==seal["entry"]["candidate"]
        for k in ROLES:
            cfg=get(E/"configs"/(k+".json"))
            member(seal,cfg)
            if k in GPU:
                assert {str(R/path) for path in cfg["assets"]}==set(seal["assets"])
        disks(5_000_000_000,enforce=True)
        if FREEZE.exists():
            assert get(FREEZE)==seal
        else:
            put(FREEZE,seal,new=True)
        sync_directory(FREEZE.parent)
        window.admit(R,3*3600)
        put(MARK,dict(utc=now(),lock=sha(FREEZE),deadline=window.END,key=seal["key"],
                      candidate=seal["candidate"],batch="B01"),new=True)
        sync_directory(MARK.parent)
        assert sha(FREEZE)==get(MARK)["lock"]
        return sha(MARK)


def sequence(arms,warm,data,pool):
    """Exactly the A round robin, using B's own locked ordering and untouched roles."""
    assert pool=="latency_B" and len(data)==200 and len(warm)==10
    assert arms and "shuffle" not in arms and len(arms)==len(set(arms))
    assert len({s["id"] for s in [*warm,*data]})==210
    assert not {s["group_id"] for s in data} & {s["group_id"] for s in warm}
    assert all(s["role"]=="latency_warm" for s in warm) and all(s["role"]=="B" for s in data)
    assert Counter(s["dataset"] for s in data)==dict(VisA=100,MVTec=100)
    for k,group in ((-1,warm),(0,data),(1,data)):
        order=range(len(group))
        for i in (reversed(order) if k==1 else order):
            offset=i%len(arms)
            cycle=[*arms[offset:],*arms[:offset]]
            yield k,group[i]["id"],cycle[::-1] if k==1 else cycle
