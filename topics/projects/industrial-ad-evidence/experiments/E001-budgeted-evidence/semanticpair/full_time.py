"""C14c. CPU only, from each existing raster or from its two emitted peak positions."""
import json,os,time
import numpy as np
from common import OUT,expired,save,parent_file,read_jsonl,sha
from scorecard import read,parents,table
from semanticpair.full_box import maps,P
from semanticpair.dino_box import paired,points,optimal,places,peak_menu,mass,NAMES,SIDES

ARMS=("peak","safe","QS","AD","plus_peak","plus_safe","plus_QS","plus_AD")


def request(x,point,s,a):
    if a.startswith("plus_"):
        point=points(paired(x),len(x))
        a=a[5:]
    if a=="peak":
        return places(point[0],s)[0].tolist()
    if a=="safe":
        first,middle,k,ok=peak_menu(point,s)
        return (middle[k] if ok else first[0]).tolist()
    rect,i,_=optimal(mass(x),s,square_only=a=="QS")
    return rect[i].tolist()


def main():
    source=parents()[0]
    cfg=read(source)
    curve,h01=map(read,cfg["parents"][:2])
    obs={r["id"]:r for r in read_jsonl(parent_file(source,"predictions.jsonl"))}
    shas={}
    examples=[]
    start=time.perf_counter()
    for p,run in zip(P,h01["sources"],strict=True):
        rows,data=maps(curve,run,p)
        for i,row in enumerate(rows[16:],16):
            uid=row["id"]
            record=obs[uid]
            out={}
            for name,x in data.items():
                raster=x[i].copy()
                r=record["maps"][name]
                assert sha(raster.tobytes())==r["sha"]
                pt=points(paired(raster),len(raster))
                assert pt.tolist()==r["points"]
                out[name]=raster,pt
            examples.append((uid,record,out))
    examples.sort(key=lambda item:sha(("C14t/"+item[0]).encode()))
    prep=time.perf_counter()-start
    assert len(examples)==506
    save("protocol.json",dict(source=source,threads={k:os.environ.get(k) for k in
        ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS")},cpus=sorted(os.sched_getaffinity(0)),
        loadavg=os.getloadavg(),setup_s=prep,ids=[e[0] for e in examples],warmup=10,
        time="Wall perf_counter_ns and thread_time_ns. No CPU exclusivity. All inputs on host."))
    report=[]
    checks=0
    with (OUT/"durations.jsonl").open("x") as f:
        for phase in ("forward","reverse"):
            def seq(data):
                return data if phase=="forward" else data[::-1]
            for name in seq(NAMES):
                for s in seq(SIDES):
                    for arm in seq(ARMS):
                        expired()
                        key=arm.removeprefix("plus_")
                        wall=[]
                        cpu=[]
                        for ix,(uid,record,raster) in enumerate(seq(examples)[:10]+seq(examples)):
                            x,pt=raster[name]
                            t=time.thread_time_ns()
                            t0=time.perf_counter_ns()
                            got=request(x,pt,s,arm)
                            delta=time.perf_counter_ns()-t0
                            used=time.thread_time_ns()-t
                            assert got==record["arms"][str(s)][name]["rect"][key]
                            checks+=1
                            if ix>=10:
                                wall.append(delta)
                                cpu.append(used)
                        x=np.asarray(wall)*.001
                        report.append(dict(phase=phase,name=name,side=s,arm=arm,n=len(x),mean_us=x.mean(),
                             p50_us=np.median(x),p95_us=np.percentile(x,95),cpu_us=np.mean(cpu)*.001))
                        print(json.dumps(dict(name=name,side=s,phase=phase,arm=arm,wall_ns=wall,cpu_ns=cpu)),file=f)
                    print(phase,name,s,flush=True)
    table("cpu.csv",report)
    save("summary.json",dict(source=source,checks=checks,n=len(examples),arms=ARMS,loadavg=os.getloadavg(),
        note="plus includes rerunning peak search. Otherwise peaks available, full maps resident in host RAM."))
if __name__=="__main__":
    main()
