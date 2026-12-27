"""D65c. Verify the sealed worker and launch, without private labels or predictions."""
import copy
import json
from pathlib import Path
import re
from blind.guard import require,digest,fetch,stable
from sealproof.build import TRUSTED
from sealstage.rules import binary,trusted

HEX=re.compile("[0-9a-f]{64}")


def canonical_runtime(actual,package):
    m=copy.deepcopy(actual)
    require(set(m)=={"algorithms","binary","capability","cpu_threads","cuda","cudnn","device","files","flags",
        "interpreter","origins","python","roots","tf32","torch","unresolved"},"module manifest schema")
    require((m["torch"],m["cuda"],m["device"],m["capability"])==
            ("2.5.1+cu118","11.8","NVIDIA GeForce RTX 2080 Ti",[7,5]),"device context")
    require(m["tf32"] is False and m["cudnn"] is False and m["cpu_threads"]==1,"precision or threads")
    require(m["roots"][0]=="@/." and m["unresolved"]==[],"unknown module")
    name="_remote_module_non_scriptable"
    temp=m["origins"][name]
    require(re.fullmatch(r"/tmp/tmp[A-Za-z0-9_-]+/_remote_module_non_scriptable\.py",temp),"template origin")
    require({k for k,f in m["origins"].items() if f.startswith("/tmp/")}=={name},"temporary modules")
    require([k for k in m["files"] if k.startswith("/tmp/")]==[temp],"temporary sources")
    normalized="<torch-generated>/_remote_module_non_scriptable.py"
    require(normalized not in m["files"],"duplicate generated source")
    # Torch also appends exactly this one template directory to sys.path.
    require([x for x in m["roots"] if x.startswith("/tmp/")]==[str(Path(temp).parent)]
            and m["roots"][-1]==str(Path(temp).parent),"template import root")
    m["roots"][-1]=str(Path(normalized).parent)
    m["origins"][name]=normalized
    m["files"][normalized]=m["files"].pop(temp)
    require(set(m["origins"].values())<=set(m["files"]),"unhashed import")
    require(all(HEX.fullmatch(v) for v in m["files"].values()),"bad module hash")
    local={p[2:]:sig for p,sig in m["files"].items() if p.startswith("@/")}
    require(local=={k:v for k,v in package.items() if k.endswith((".py",".so"))},"loaded code")
    known={"__main__":"receiver.py","__mp_main__":"receiver.py",
           "layers":"layers.py","device":"device.py","fastpixels":"fastpixels/__init__.py",
           "fastpixels.coeff":"fastpixels/coeff.py","fastpixels.runtime":"fastpixels/runtime.py"}
    require({k:v[2:] for k,v in m["origins"].items() if v.startswith("@/")}==known,"local origins")
    return digest(stable(m))


def hash_sources(chain,locked):
    sources=json.loads(binary(chain,"source.json").read_bytes())
    for name,sig in locked.items():
        p=chain[0]/"source"/name
        require(p.is_file() and not p.is_symlink() and p.resolve().is_relative_to((chain[0]/"source").resolve()),"source path")
        require(digest(p.read_bytes())==sig==sources[name],"source mismatch "+name)


def verify_host(run,mode,pack,policy,h,pilot):
    suffix="2-probe" if mode=="probe" else "3-"+mode
    chain=trusted(run,"DINO65b"+suffix)
    config=json.loads(binary(chain,"config.json").read_bytes())
    summary=json.loads(binary(chain,"summary.json").read_bytes())
    parents=[pack,policy["export"],policy["check"]]+([] if mode=="probe" else [pilot])
    require(config["parent_run_ids"][:len(parents)]==parents,"session ancestry")
    require(config["run_id"]==run and config["command"][-2:]==[str(chain[0]/"source/sealproof/session.py"),mode],"session arguments")
    require(config["manifest_sha256"]==policy["panel"],"input manifest")
    require((summary["build"],summary["export"],summary["check"])==tuple(parents[:3]),"summary ancestry")
    require(summary["mode"]==mode and summary["contract"]==h,"session contract")
    hash_sources(chain,{p:policy["source"][p] for p in TRUSTED})
    package=policy["package"]
    actor={k[6:] for k in chain[1] if k.startswith("actor/")}
    require(actor==set(package)|{"occupancy.json","runtime.json"},"actor extras")
    for k,sig in package.items():
        require(digest(binary(chain,"actor/"+k).read_bytes())==sig,"package hash "+k)
    require(summary["runtime"]==chain[1]["actor/runtime.json"]["sha256"],"runtime binding")
    runtime=canonical_runtime(fetch(chain,"actor/runtime.json"),package)
    launch=fetch(chain,"launch.json")
    require(set(launch)=={"entry","environment","flags"} and launch["entry"]=="receiver.py" and
        launch["flags"]==["-I","-u","-B"],"actor command")
    require(not set(launch["environment"]).intersection({"PYTHONPATH","IED_EXP","IED_MANIFEST","IED_ROOT"}),"project exposure")
    init=fetch(chain,"init.json")
    require(set(init)=={"head","ready"} and init["head"]==package["head.npz"] and
            set(init["ready"])=={"model","resize","programs"},"startup")
    use=fetch(chain,"actor/occupancy.json")
    require(use==fetch(chain,"occupancy.json") and use["samples"],"hardware receipt")
    uuid=config["hardware"]["uuid"]
    require(config["env"]["CUDA_VISIBLE_DEVICES"]==uuid and "," not in uuid,"device lock")
    previous=0.
    for obs in use["samples"]:
        require(not obs.get("error") and obs["foreign"]==[] and obs["state"].split(",")[0]==uuid,"exclusive GPU")
        require(obs["time"]>previous,"nonmonotone sample")
        for line in obs["processes"].splitlines():
            require(int(line.split(",")[0])==use["pid"],"wrong owner")
        previous=obs["time"]
    require(chain[1]["journal.jsonl"]["sha256"]==summary["journal"],"request journal")
    return chain,dict(mode=mode,run=run,runtime=runtime,launch=digest(stable(launch)),pid=use["pid"],gpu=uuid,
                observations=len(use["samples"]),journal=summary["journal"],count=summary["count"])


def package(build,export,check):
    chain=trusted(build,"DINO65b1-build")
    c=fetch(chain,"contract.json")
    h=chain[1]["contract.json"]["sha256"]
    require((c["version"],c["export"],c["check"])==("D65b/1",export,check),"build")
    info=json.loads(binary(chain,"summary.json").read_bytes())
    require(info["contract"]==h and info["tickets"]==829 and info["batch_count"]==6,"build receipts")
    require(c["plans"]==chain[1]["plans.json"]["sha256"],"plan signatures")
    hash_sources(chain,c["source"])
    for name,sig in c["package"].items():
        require(digest(binary(chain,"bundle/"+name).read_bytes())==sig,"original bundle")
    return chain,c,h
