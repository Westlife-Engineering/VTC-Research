"""Rebuild the small continuation evidence from sealed parent X and child Z."""
import argparse
from collections import Counter,defaultdict
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from . import inc_release
from .config import EXP,digest
from .inc_fuse import require
from .inc_resume import history
from .runlog import write_json

STUDIES = ("compete","affinity","sender","history","spacing","account")
OUT = EXP/"results/continuation"
TABLES = {
    "compete": ("compete","compete-stats"),
    "affinity": ("affinity","affinity-stats"),
    "sender": ("sender","sender-stats"),
    "history": ("history","history-stats"),
    "spacing": ("spacing","spacing-stats"),
}


def cross_tasks(cases):
    """Count every V7 binary change and every location gain/loss. Keep the union."""
    by = {}
    for z in cases:
        if z["arm"] not in ("a","y"):
            continue
        point = z["support"],z["pair_id"],z["arm"]
        require(point not in by, "repeated V7 case")
        by[point] = z
    require(len(by)==1440, "V7 crossing")
    events,summary = [],[]
    for s in ("R1","R2"):
        counts = Counter()
        for sp,i,k in sorted(by):
            if sp!=s or k!="a":
                continue
            x,y = by[s,i,k],by[s,i,"y"]
            names = ("product","batch","camera","bin","code","V_location_truth")
            require(all(x[j]==y[j] for j in names),"V7 task mismatch")
            changes = {name:int(y[name])-int(x[name]) if x[name]!="" else 0
                       for name in ("V_binary","N_binary","V_type","V_location","V_joint")}
            counts["n"] += 1
            counts["V_location_n"] += int(bool(x["V_location"]))
            for name,delta in changes.items():
                require((x[name]=="")== (y[name]==""),"missing outcome on one side")
                counts[name+"_saved"] += int(delta>0)
                counts[name+"_lost"] += int(delta<0)
            tie = int(x["V_location_tie"]=="1" or y["V_location_tie"]=="1")
            binary = any(changes[name] for name in ("V_binary","N_binary"))
            counts["binary_pairs"] += int(binary)
            counts["location_with_binary"] += int(binary and bool(changes["V_location"]))
            counts["location_with_tie"] += int(tie and bool(changes["V_location"]))
            if any(changes.values()):
                rec = dict(support=s,pair_id=i,**{j:x[j] for j in names},**changes)
                for arm,item in (("a",x),("y",y)):
                    for field in ("V_location_pred","V_location_tie","V_location_library_changed",
                                  "V_binary_pred","N_binary_pred","V_type_pred","v","n"):
                        rec[arm+"_"+field] = item[field]
                events.append(rec)
        require(counts["n"]==360,"V7 task count")
        summary.append(dict(support=s,**counts))
    return events,summary


def paired_flips(pairs):
    """Only differing yes/no/invalid outcomes, including both actual roles."""
    keys = ("model","support","camera_mode","pair_id")
    meta = ("product","batch","camera","bin","code")
    base = {tuple(z[k] for k in keys):z for z in pairs if z["arm"]=="a"}
    arms = {z["arm"] for z in pairs}
    require(arms in (set("absr"),set("aimt")) and len(base)==2880 and len(pairs)==11520,"full image panel")
    require(len({tuple(z[k] for k in (*keys,"arm")) for z in pairs})==len(pairs), "duplicate full endpoint")
    require(all(tuple(z[k] for k in keys) in base for z in pairs), "unmatched full endpoint")
    for z in pairs:
        if z["arm"]=="a":
            continue
        a = base[tuple(z[k] for k in keys)]
        require(all(a[k]==z[k] for k in meta),"different physical case")
        for side in "VN":
            def state(r):
                return "invalid" if int(r[side+"_invalid"]) else ("Yes" if int(r[side+"_yes"]) else "No")
            before,after = state(a),state(z)
            if before==after:
                continue
            row = {k:z[k] for k in (*keys,*meta,"arm")}
            row.update(side=side,before=before,after=after,a_m=a["m"+side],arm_m=z["m"+side],
                       a_tie=a[side+"_tie"],arm_tie=z[side+"_tie"])
            yield row


def doses(rows,groups,quantities):
    """Aggregate first-pair and ordinary groups with their actual frequencies."""
    pool = defaultdict(list)
    for z in rows:
        pool[tuple(z[k] for k in groups.split())].append(z)
    for key,items in sorted(pool.items()):
        n = sum(int(x["n"]) for x in items)
        rec = dict(zip(groups.split(),key,strict=True))
        rec.update(n=n,min_changed=min(int(x["min_changed"]) for x in items),
                   max_changed=max(int(x["max_changed"]) for x in items))
        for name in quantities.split():
            rec[name] = sum(float(x[name])*int(x["n"]) for x in items)/n
        yield rec


class Release(inc_release.Bundle):
    def take(self,name,run,source,**params):
        # Reuse the historical selectors without rewriting any X path.
        label = "X" if source.startswith("sender-input/") else "Z"
        return super().take(name,label,source,**params)

    def compete(self):
        self.competition()
        cases = self.read("Z","compete/cases.csv")
        events,summary = cross_tasks(cases)
        for key,rows in (("compete-task-deltas",events),("compete-task-overlap",summary)):
            self.write(key,rows,"Z/summary/compete/cases.csv")

    def affinity(self):
        folder = "affinity-stats/"
        for name in ("decision","regions"):
            self.take("affinity-"+name,"Z",folder+name)
        self.take("affinity-main","Z",folder+"main",accept=lambda z:z["metric"]=="H" or
                  (z["phase"]=="live" and z["role"]!="N-V" and z["gap"]!="102-26" and z["model"]!="ad-qwen"))
        for name in ("products","examples"):
            self.take("affinity-"+name,"Z",folder+name,accept=lambda z:z["model"]!="ad-qwen" and z["phase"]!="live-roll")
        self.take("affinity-heads","Z",folder+"heads",accept=lambda z:z["phase"]=="live")

    def full(self,key):
        folder = key+"-stats/"
        for name in ("decision","answers","examples","direction"):
            self.take(key+"-"+name,"Z",folder+name)
        self.take(key+"-readers","Z",key+"/readers")
        self.take(key+"-main","Z",folder+"main",accept=lambda z:z["metric"] in {
            "D","C","mN","mV","rank","rank_tie","rank_half","within_auc","V_yes","N_yes","N_correct",
            "yes_sep","both_correct","N_contrib_minus_V","batch_fp10","batch_hit10","control_fp10","control_hit10"})
        self.take(key+"-changes","Z",folder+"changes",accept=lambda z:z["product"]=="all")
        self.take(key+"-products","Z",folder+"products",keep="model support contrast term product n mV mN D C "
                  "V_yes N_yes N_correct yes_sep rank within_auc batch_hit10 batch_fp10")
        pairs = self.read("Z",folder+"pairs.csv")
        self.write(key+"-flips",paired_flips(pairs),"Z/summary/"+folder+"pairs.csv")
        groups = "model support camera_mode arm role layer"
        if key=="history":
            fields = dict(capture="earlier_before earlier_after later_after self_before self_after "
                          "prefix_before prefix_after delta_l2 changed",
                          delivery="k_changed v_changed changed delta_l2")
        else:
            self.take("spacing-first","Z",folder+"first")
            fields = dict(layers="mass_before mass_after cell_before cell_after region_before region_after "
                          "window_before window_after mass_l1 cond_tv tv delta_l2 actual_l2 changed logit_l1")
        for stage,keep in fields.items():
            src = key+"/"+stage+".csv"
            raw = self.read("Z",src)
            self.write(key+"-"+stage,doses(raw,groups,keep),"Z/summary/"+src)

    def cost(self):
        sig = self.file("Z","account/account.json")
        receipt = json.loads(sig.read_bytes())
        require(receipt["roots"]==[str(self.roots["Z"])] and not receipt.get("stages"),"incomplete account")
        for f,h in receipt["outputs"].items():
            self.file("Z","account/"+f,h)
        self.take("waves","Z","account/waves",mode="plain")
        self.take("workers","Z","account/workers",mode="plain",keep="stage job gpu worker_s peak_sampled_mib "
            "peak_allocated_mib pairs passed process_exit answer_rows worker_record record_sha256")
        self.write("cost",[{k:receipt[k] for k in ("first","last","elapsed_s","busy_s","uncovered_s",
            "worker_gpu_h","failed_gpu_h","occupancy","attempted","failed","accepted_job_answer_rows")}],
            "Z/summary/account/account.json")


def assemble(root,out,studies=STUDIES,page=True):
    require(__debug__ and root.resolve()==root and history(root)!=root and not out.exists(),"output must be new")
    require(studies and set(studies)<=set(STUDIES) and len(studies)==len(set(studies)),"unknown studies")
    require(out!=OUT or tuple(studies)==STUDIES and page,"full release only")
    roots = {"X":history(root),"Z":root}
    bundle = Release(roots,out)
    for name in studies:
        for src in TABLES.get(name,()):
            doc = json.loads(bundle.file("Z",src+"/audit.json").read_bytes())
            require(doc.get("root",str(root))==str(root) and doc.get("n",360) in (351,360),"audit identity")
        if name in ("history","spacing"):
            bundle.full(name)
        elif name=="account":
            bundle.cost()
        else:
            getattr(bundle,name)()
    extras = {}
    scripts = {k:digest(EXP/"e002"/k) for k in ("inc_continue_release.py","inc_release.py","inc_account.py")}
    if page:
        from .inc_continuation_page import build, guide
        scripts["inc_continuation_page.py"] = digest(EXP/"e002/inc_continuation_page.py")
        for leaf,body in (("readout.html",build(out)),("README.md",guide(bundle.written))):
            dest = out/leaf
            dest.write_text(body,encoding="utf-8")
            extras[dest.name] = digest(dest)
    write_json(out/"manifest.json",dict(schema="continuation/v1",roots={k:str(r) for k,r in roots.items()},
        studies=studies,scripts=scripts,inputs=bundle.sources,outputs=bundle.written,extras=extras))
    return len(bundle.written),len(bundle.sources)


def verify(folder):
    record = json.loads((folder/"manifest.json").read_bytes())
    require(record["schema"]=="continuation/v1" and record["studies"]==list(STUDIES),
            "expected a full continuation release")
    for leaf,item in record["outputs"].items():
        require(digest(folder/(leaf+".csv"))==item["sha256"],"published table changed")
    require({p.stem for p in folder.glob("*.csv")}==set(record["outputs"]), "extra table")
    require(set(record["extras"])=={"readout.html","README.md"}, "incomplete extras")
    require({p.name for p in folder.iterdir()}==set(record["extras"])|
            {k+".csv" for k in record["outputs"]}|{"manifest.json"}, "unexpected output in evidence")
    for name,h in record["extras"].items():
        require(digest(folder/name)==h,"changed standalone page")
    with TemporaryDirectory() as scratch:
        copy = Path(scratch)/"check"
        n,m = assemble(Path(record["roots"]["Z"]),copy)
        require((copy/"manifest.json").read_bytes()==(folder/"manifest.json").read_bytes(),
                "published evidence does not reproduce")
    return n,m


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    args=p.add_mutually_exclusive_group(required=True)
    args.add_argument("--root",type=Path)
    args.add_argument("--verify",type=Path)
    p.add_argument("--out",type=Path)
    p.add_argument("--preview",nargs="+",choices=STUDIES)
    a=p.parse_args()
    if a.verify:
        require(not a.preview and not a.out,"verify only")
        n,m=verify(a.verify)
    else:
        require(a.out is not None and a.out.resolve()==a.out,"absolute output")
        if a.preview:
            require(a.out.is_relative_to(a.root/"tmp"), "preview in scratch only")
        n,m=assemble(a.root,a.out,a.preview or STUDIES,not a.preview)
    print(f"{n} tables and {m} source signatures")
