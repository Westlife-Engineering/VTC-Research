"""CPU-only closeout. Rebuild privately, verify independently, publish once after review."""
import argparse
import shutil
from common_eff import *
import register_eff as reg
from quality_eff import evidence, sources, library, pareto
from metrics_eff import process,common_u


def code():
    return [ref(f) for f in sorted(F.iterdir()) if f.suffix in (".py",".cpp",".sh")]


def assemble():
    assert not os.environ["CUDA_VISIBLE_DEVICES"]
    for name in ("matrix","accepted","cost"):
        assert load(U/(name+".json"))["run_id"]==U.name
    path=U/"analysis"/run_id()
    folder=path/"results"
    folder.mkdir(parents=True)
    print("analysis",path,flush=True)
    initial=code()
    copy=path/"source"
    copy.mkdir()
    for r in initial:
        shutil.copyfile(r["path"],copy/Path(r["path"]).name)
    receipt(path/"start.json",dict(source=initial, cpu=sorted(os.sched_getaffinity(0)),
            cost=ref(U/"cost.json"),matrix=ref(U/"matrix.json"),accepted=ref(U/"accepted.json"),
            numpy_bootstrap=ref(U/"bootstrap.json")))
    preexisting=reg.archive(folder)
    stats=reg.timeline(folder)
    reg.stage_receipts(folder)
    reg.budgets(folder)
    reg.validation(folder)
    reg.traces(folder)
    tests=evidence()
    quality=sources(folder,tests)
    library(folder)
    speed=process(folder)
    pareto(folder,quality,speed)
    common_u(folder,tests)
    from report_tables import details
    (folder/"DETAILS.md").write_text(details(folder))
    from charts_eff import render
    render(folder)
    index=reg.evidence(folder)
    cmd=[sys.executable,"-B","-u",str(F/"independent.py"),str(folder)]
    with (path/"audit.log").open("xb") as log:
        a=subprocess.run(cmd,stdout=log,stderr=subprocess.STDOUT)
    contents=(path/"audit.log").read_text()
    print(contents,flush=True)
    assert a.returncode==0
    audit=json.loads(contents.strip().splitlines()[-1])
    assert audit["status"]=="passed" and initial==code()
    reg.register(folder,stats,index,preexisting,audit)
    receipt(path/"passed.json",dict(status="passed", start=ref(path/"start.json"),
          verification=dict(command=cmd,exit=a.returncode,log=ref(path/"audit.log")),
          outputs=[ref(p) for p in sorted(folder.iterdir())]))
    print("verified",path,flush=True)
    return path


def publish(path):
    path=Path(path).resolve()
    assert path.parent==U/"analysis" and path.is_dir()
    passed=load(path/"passed.json")
    assert passed["status"]=="passed" and passed["run_id"]==U.name
    assert passed["outputs"]==[ref(p) for p in sorted((path/"results").iterdir())]
    assert load(path/"start.json")["source"]==code()
    target=F/"results"
    assert not target.exists()
    for item in passed["outputs"]:
        p=Path(item["path"])
        assert p.suffix in (".csv",".png",".json",".md") and p.stat().st_size<2**20
    target.mkdir()
    for item in passed["outputs"]:
        original=Path(item["path"])
        dest=target/original.name
        with original.open("rb") as a,dest.open("xb") as b:
            shutil.copyfileobj(a,b)
        assert hashfile(dest)==item["sha256"]
    receipt(path/"published.json",dict(from_receipt=ref(path/"passed.json"),execution=ref(target/"execution.json")))
    print("published",target,len(passed["outputs"]),flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    args=parser.add_mutually_exclusive_group()
    args.add_argument("--publish",type=Path)
    args.add_argument("--compare",type=Path)
    opt=parser.parse_args()
    if opt.publish:
        publish(opt.publish)
    else:
        path=assemble()
        if opt.compare:
            # execution.json contains the timestamp and current disk footprint.
            a,b=[load(p/"execution.json") for p in [path/"results",opt.compare]]
            assert a["files"]==b["files"] and a["audit"]==b["audit"]
            for name,value in b["files"].items():
                assert hashfile(opt.compare/name)==value,name
            print("byte-identical tables, figures and verification",len(a["files"]))
