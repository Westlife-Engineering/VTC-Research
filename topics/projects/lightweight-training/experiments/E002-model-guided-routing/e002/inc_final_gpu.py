"""Final O6 exit on gpu41. The operator explicitly requested that all holds end.

Call only after the last worker exits successfully. Keep the existing card
leases until the group is drained. Check the exact suspended controller set,
process identities and supervisor before retiring the holds. Never signal an
NVIDIA process, a process group or an unverified PID here.
"""
from contextlib import ExitStack,contextmanager
import ctypes
import json
import os
from pathlib import Path
import platform
import select
import shutil
import signal
import socket
import subprocess
import time

from . import deep_gpu as gpu
from .config import digest
from .inc_fuse import require
from .runlog import now,write_json

CARDS = set(range(8))
BENCH_SHA = "1c2372fe000326643fea773274e527ca3c6faf1b0d95f18780f63b413f01abc7"


def _call(number,*args):
    # GPU41 has Linux 5.4, but its Python build predates the libc pidfd wrappers.
    require((platform.system(),platform.machine())==("Linux","x86_64"),"unrecognized pidfd ABI")
    libc = ctypes.CDLL(None,use_errno=True)
    rc = libc.syscall(number,*args)
    if rc<0:
        err = ctypes.get_errno()
        raise OSError(err,os.strerror(err))
    return rc


@contextmanager
def pin(pid,expected):
    fd = _call(434,pid,0)  # pidfd_open
    try:
        require(expected is not None and gpu.process(pid)==expected, "identity changed while opening pidfd")
        _call(424,fd,0,None,0)  # pidfd_send_signal, permission and liveness only
        yield fd
    finally:
        os.close(fd)


def retire(fd,stopped):
    ready = select.poll()
    ready.register(fd,select.POLLIN)
    if ready.poll(0):
        return
    try:
        _call(424,fd,signal.SIGTERM,None,0)
    except ProcessLookupError:
        require(ready.poll(1000), "process disappeared without exit")
        return
    if stopped:
        try:
            _call(424,fd,signal.SIGCONT,None,0)
        except ProcessLookupError:
            pass
    require(ready.poll(20000),"supervisor or card loop did not exit")


def children(pid):
    return set(map(int,Path(f"/proc/{pid}/task/{pid}/children").read_text().split()))


def identify(root,leases):
    """Read-only preflight. Controllers have only reaped-or-defunct GPU holds."""
    require(__debug__ and socket.gethostname()=="gpu41" and Path.home()==Path("/home/zengzx") and
            os.getuid()==Path.home().stat().st_uid and root.resolve()==root and set(leases)==CARDS,
            "not the complete gpu41 handover")
    script = Path(gpu.BENCH_SCRIPT)
    require(not script.is_symlink() and script.stat().st_uid==os.getuid() and digest(script)==BENCH_SHA,
            "unexpected benchmark supervisor")
    pane = subprocess.check_output(["tmux","list-panes","-t","=llava_latency_benchmark","-F","#{pane_pid}"],
                                   text=True).splitlines()
    require(len(pane)==1 and pane[0].isdigit(), "ambiguous supervisor")
    pid = int(pane[0])
    parent = gpu.process(pid)
    require(parent is not None and parent[0]==["bash",gpu.BENCH_SCRIPT,"run"] and parent[2] in ("S","R")
            and os.getpgid(pid)==pid, "supervisor identity")
    mask = [p for p in Path(f"/proc/{pid}/environ").read_bytes().split(b"\x00") if p.startswith(b"GPUS=")]
    require(mask in ([],[b"GPUS=0,1,2,3,4,5,6,7"]), "supervisor covers other devices")
    initial = json.loads((root/"logs/holds-initial.json").read_bytes())
    require(initial["complete"] and set(map(int,initial["cards"]))==CARDS,"initial lease scope")
    controls = {}
    for card in sorted(leases):
        lease = leases[card]
        p,t = lease.worker
        u = lease.uid
        record = root/f"logs/gpu-{card}-restore.json"
        require(lease.root==root and lease.card==card and lease.recovery==record and record.is_file()
                and not record.is_symlink() and record.stat().st_uid==os.getuid()
                and json.loads(record.read_bytes())==dict(card=card,uuid=u,pid=p,start=t)
                and initial["cards"][str(card)]["uuid"]==u, "invalid lease marker")
        marker = gpu.BENCH/f"gpu{card}.pgid"
        require(not marker.is_symlink() and marker.stat().st_uid==os.getuid() and
                gpu.parent(card,u)==lease.worker and os.getpgid(p)==p, "card loop identity")
        proc = gpu.process(p)
        require(proc==(["bash",gpu.BENCH_SCRIPT,"card",str(card),u],pid,"T",t), "holder not suspended")
        require(all((q:=gpu.process(c)) and q[2]=="Z" for c in children(p)),"new child under card controller")
        controls[p] = proc
    require(len(controls)==8 and pid not in controls, "controller collision")
    kids = children(pid)
    require(set(controls)<=kids,"controller parent")
    for p in kids-set(controls):
        z = gpu.process(p)
        # The supervisor periodically sleeps between scans. A scan may be
        # transiently in progress and must finish before handoff.
        require(z is None or z[2]=="Z" or z[0] in (["sleep","5"],["/bin/sleep","5"]),
                "supervisor busy or has other workers")
    return pid,parent,controls


def resolved(pid,stamp):
    z = gpu.process(pid)
    return z is None or z[3]!=stamp or z[2]=="Z"


def absence(root,scope):
    """A new tenant does not invalidate exit. Only the studied PIDs and holds must be gone."""
    require(set(map(int,scope["cards"]))==CARDS and scope["host"]=="gpu41" and
            scope["root"]==str(root) and scope["script_sha"]==BENCH_SHA, "release binding")
    snap = gpu.snapshot()
    report = {}
    supervisor = scope["supervisor"]
    require(resolved(supervisor["pid"],supervisor["start"]), "supervisor still present")
    for label,old in scope["cards"].items():
        card = int(label)
        uid,free,apps = snap[card]
        require(uid==old["uuid"] and resolved(old["controller"],old["controller_start"])
                and not gpu.parent(card,uid), "holder still present")
        require(not (set(old["workers"]) & set(apps)) and not any(gpu.is_child(p,card,old["controller"])
                for p in apps), "retained compute process")
        report[label] = dict(old,free_mib=free,other_compute_processes=len(apps),own_workers=0,hold=False)
    return dict(scope,cards=report,time=now(),free_bytes=shutil.disk_usage(root).free,complete=True)


def verify(root):
    doc = json.loads((root/"logs/released-final.json").read_bytes())
    require(doc["complete"] and doc["stage"] in ("spacing01","spacing01b"), "no successful terminal wave")
    return absence(root,doc)


class FinalGroup:
    """The regular restoration path remains in force for all failed waves."""
    def __init__(self,root,spec):
        require(spec["stage"] in ("spacing01","spacing01b") and spec["run"]==str(root)
                and set(spec["cards"])==CARDS and len(spec["jobs"])==32
                and all(j["cmd"][0]=="e002.inc_spacing" for j in spec["jobs"])
                and not (root/"logs/released-final.json").exists(),"terminal O6 only")
        self.root,self.spec,self.leases = root,spec,{}
        self.committed = False

    def collect(self,lease):
        require(lease.card not in self.leases,"duplicate final lease")
        self.leases[lease.card] = lease

    def release(self):
        root,leases = self.root,self.leases
        workers = {k:[] for k in leases}
        for job in self.spec["jobs"]:
            doc = json.loads((Path(job["run"])/"logs/latest.json").read_bytes())
            require(doc["passed"] and doc["code"]==0 and doc["stage"]==self.spec["stage"]
                    and doc["uuid"]==leases[doc["gpu"]].uid and doc["name"]==job["name"], "unfinished O6")
            workers[doc["gpu"]].append(doc["pid"])
        require(all(workers.values()), "idle card outside O6")
        until = time.monotonic()+20
        while True:
            try:
                scope = self.checked_exit(workers)
                break
            except (ValueError,FileNotFoundError,ProcessLookupError):
                # Retry only the read-only ownership checks, e.g. while
                # the supervisor polls its own card controllers.
                if self.committed or time.monotonic()>=until:
                    raise
                time.sleep(.35)
        report = absence(root,scope)
        for k,v in sorted(leases.items()):
            v.recovery.unlink()
            v.lock.close()
            gpu.note(root,"released",card=k,uuid=v.uid,controller=v.worker[0])
        write_json(root/"logs/released-final.json",report)
        gpu.note(root,"verified-release",requested=sorted(leases),tag=report["tag"],cards=report["cards"],
                 free_bytes=report["free_bytes"],complete=report["complete"])

    def checked_exit(self,workers):
        root,leases = self.root,self.leases
        pid,parent,controls = identify(root,leases)
        scope = dict(stage=self.spec["stage"],root=str(root),host="gpu41",tag="released-final",
                     script_sha=BENCH_SHA,supervisor=dict(pid=pid,start=parent[3]),
                     cards={str(k):dict(uuid=v.uid,controller=v.worker[0],controller_start=v.worker[1],
                            account=Path.home().name,workers=workers[k]) for k,v in sorted(leases.items())})
        with ExitStack() as stack:
            handles = {p:stack.enter_context(pin(p,proc)) for p,proc in controls.items()}
            # The supervisor must be sleeping while identities are pinned.
            top = stack.enter_context(pin(pid,parent))
            live = gpu.snapshot()
            require(all(live[k][0]==v.uid and not set(live[k][2]).intersection(workers[k]) and
                        gpu.parent(k,v.uid)==v.worker for k,v in leases.items()),"worker still attached")
            require(identify(root,leases)==(pid,parent,controls),"changed final process tree")
            write_json(root/"logs/release-scope.json",scope)
            self.committed = True
            retire(top,False)
            for p,fd in handles.items():
                retire(fd,True)
        return scope

    def __enter__(self):
        return self

    def __exit__(self,*exc):
        self.restore_if_pending()

    def restore_if_pending(self):
        if not self.committed:
            from .inc_dispatch import audit
            from .inc_hold_recover import release
            for k,v in sorted(self.leases.items()):
                if not v.lock.closed:
                    release(v)
                    audit(self.root,[k],f"{self.spec['stage']}-{k}-{time.time_ns()}")
