"""Compact E002 incremental evidence. Raw evidence stays at the execution host.

Run only on accepted, immutable files. Do not substitute pooled thresholds for
batch-wise leave-one-product-out estimates. Present counts on their exact masks.
"""
import argparse
import csv
import json
from collections import Counter
from pathlib import Path
from math import isclose

from .config import digest
from .inc_account import table
from .runlog import write_json


def point(n, value):
    """Recover integer counts only for nonmissing binary observations."""
    value = int(n) * float(value)
    if abs(value-round(value)) > 1e-6:
        raise ValueError(f"not an empirical count: {value}")
    return round(value)


def pack(raw, paired):
    keys = ("hits fp mean_D mean_C pair_wins pair_ties auc within_auc mean_coverage "
            "V_type N_type V_location N_location V_joint N_joint type_rank1 location_rank1").split()
    gates = "batch_hit10 batch_fp10 batch_hit5 batch_fp5 frozen_hit10 frozen_fp10 frozen_hit5 frozen_fp5".split()
    output = []
    index = {}
    for row in paired:
        if row["reference"]:
            continue
        a,k = row["arm"],row["metric"]
        assert (a,k) not in index
        index[a,k] = row
    for z in raw:
        a,n = z["arm"],int(z["n"])
        d = dict(arm=a,n=n)
        for k in keys:
            if z.get(k,""):
                d[k] = z[k]
                if k+"_n" in z:
                    d[k+"_n"] = z[k+"_n"]
        for k,m in (("D","mean_D"),("C","mean_C"),("rank","pair_wins"),("within_auc","within_auc"),
                    *((k,k) for k in ("V_type","N_type","V_location","N_location","V_joint","N_joint",
                                     "type_rank1","location_rank1"))):
            if m not in d:
                continue
            t = index[a,k]
            size = int(d.get(m+"_n",n))
            assert size == int(t["n"])
            v = float(d[m]) / (1 if k in ("D","C","within_auc") else size)
            assert isclose(v,float(t["value"]),abs_tol=1e-9), (a,k,v,t)
        for k in ("camera_auc","batch_within_auc"):
            if (a,k) in index:
                d[k] = index[a,k]["value"]
        for k in gates:
            if (a,k) not in index:
                assert k.startswith("frozen")
                continue
            v = index[a,k]
            assert int(v["n"])==n
            d[k] = point(n,v["value"])
        output.append(d)
    assert set(z["arm"] for z in output)==set(a for a,k in index)
    return output


def sensitivity(rows):
    keep = ("_invalid","_tie","_lib_changes","_first_correct","_library_correct","_yes")
    for z in rows:
        yield {k:v for k,v in z.items() if k in ("arm","n") or
               k.endswith(keep) or k in ("V_type_n","V_location_n","N_type_n","N_location_n")}


class Bundle:
    def __init__(self, roots, out):
        self.out = out
        self.roots = roots
        self.sources = {}
        self.written = {}
        out.mkdir(parents=True,exist_ok=False)

    def file(self, run, name, expected=None):
        src = self.roots[run]/"summary"/name
        path = run+"/summary/"+name
        signature = digest(src)
        if expected is not None:
            assert signature==expected, src
        assert self.sources.setdefault(path,signature)==signature
        return src

    def read(self, run, name, mode="audit"):
        folder, leaf = name.rsplit("/",1)
        sig = None
        if mode=="audit":
            info = json.loads(self.file(run,folder+"/audit.json").read_bytes())
            items = info.get("sha") or info.get("tables") or info.get("outputs")
            sig = items.get(leaf) or items[Path(leaf).stem]
        elif mode=="ci":
            info = json.loads(self.file(run,name[:-3]+"json").read_bytes())
            sig = info["table"]
            self.file(run,folder+"/cases.csv",info["cases"])
        elif mode!="plain":
            raise ValueError(mode)
        with self.file(run,name,sig).open() as f:
            return list(csv.DictReader(f))

    def write(self, name, rows, source=None):
        rows = list(rows)
        assert rows and name not in self.written
        dest = self.out/(name+".csv")
        table(dest,rows)
        self.written[name] = dict(sha256=digest(dest),records=len(rows))
        if source is not None:
            assert source in self.sources
            self.written[name]["source"] = source

    def native(self, name, run, folder, stats):
        raw = self.read(run,folder+"/main.csv")
        paired = [z for fn in stats.split() for z in self.read(run,folder+"/"+fn+".csv","ci")]
        if folder=="global":
            # G9 included G7's negative gap controls as raw references only.
            prior = self.read(run,"search/main.csv")
            controls = {z["arm"] for z in raw if z["arm"].startswith("gap")}
            assert len(controls)==4
            old = {z["arm"]:z for z in prior}
            for z in raw:
                if z["arm"] in controls:
                    assert all(z[k]==old[z["arm"]][k] for k in
                               ("n","mean_C","mean_D","hits","fp","V_type","V_location"))
            paired.extend(z for n in (1,2) for z in self.read(run,f"search/paired{n}.csv","ci")
                          if z["arm"] in controls)
        self.write(name,pack(raw,paired))
        self.write(name+"-scoring",sensitivity(raw))
        return paired
    def take(self, name, run, source, mode="audit", accept=None, keep=None):
        rows = self.read(run,source+".csv",mode)
        if accept:
            rows = [z for z in rows if accept(z)]
        if keep:
            rows = [{k:row[k] for k in keep.split()} for row in rows]
        self.write(name,rows,source=run+"/summary/"+source+".csv")
        return rows

    def few(self):
        recs = [z for n in (1,2) for z in self.read("X",f"few-joined/paired{n}.csv","ci")]
        wanted = {z["arm"] for z in recs}
        by = {}
        for file in ("few","short","mid"):
            for row in self.read("X",file+"/main.csv"):
                name = row["arm"]
                if name in wanted:
                    if name in by:
                        for k in ("hits","fp","mean_D","mean_C","V_type","V_location","type_rank1"):
                            assert by[name][k]==row[k], (name,k,by[name][k],row[k])
                    else:
                        by[name]=row
        assert set(by)==wanted
        self.write("few",pack(list(by.values()),recs))
        self.write("few-scoring",sensitivity(list(by.values())))
        return recs

    def diagnostic(self, prefix, run, folder, arms, include_baselines=True):
        raw = self.read(run,folder+"/ci.csv")
        keys = ("alarm","fp","located_joint","located","raw_joint","raw_loc",
                "type_correct","gated_loc","gated_joint","fp_native")
        # Preserve measured denominators, not just the nominal cohort sizes.
        grouped = {}
        for z in raw:
            if z["reference"] or z["metric"] not in keys:
                continue
            root = ("policy","support","target","arm","method")
            case = tuple(z[k] for k in root)
            d = grouped.setdefault(case,dict(zip(root,case)))
            k = z["metric"]
            assert k not in d and int(z["count"])==point(z["n"],z["value"])
            d[k]=z["count"]
            d[k+"_n"]=z["n"]
        self.write(prefix,list(grouped.values()))
        keep = []
        for z in raw:
            if not z["reference"] or z["arm"] not in arms:
                continue
            if z["metric"] not in ("alarm","fp","located_joint","located","type_correct","raw_joint"):
                continue
            if z["target"]!="10" and z["metric"] not in ("alarm","fp"):
                continue
            if z["method"] not in ("m","m+g16"):
                continue
            if not ((z["reference"] in ("q16.pool","core12.pool") and z["method"]==z["ref_method"])
                    or (include_baselines and z["arm"]==z["reference"] and z["ref_method"]=="m")):
                continue
            if z.get("added") and z.get("dropped"):
                assert int(z["count"])-int(z["ref_count"])==int(z["added"])-int(z["dropped"])
            keep.append(z)
        self.write(prefix+"-contrasts",keep)

    def first(self):
        ad=self.native("ad","X","ablate","paired")
        self.native("slots","X","slot","paired")
        readers=self.native("readers","X","readers","paired1 paired2")
        kv=self.native("kv","X","kv","paired1 paired2")
        self.native("textkv","X","textkv","ci")
        few=self.few()
        self.take("bank-allocation","X","bank-allocation/main")
        for name,folder in (("source","source-policy"),("camera","camera-policy"),("bank-source","bank-policy")):
            self.take(name,"X",folder+"/main")
            def test(z):
                if name=="camera":
                    return z["contrast"].startswith(("same.","cross.","all.","same-cross."))
                return True
            self.take(name+"-effects","X",folder+"/factor",accept=test)
        self.take("camera-strata","X","camera-detail/main")
        self.take("source-flips","X","source-strata/changes")
        self.take("checkpoint","R","checkpoint/main")
        self.take("disagreements","R","examples/original")
        self.take("disagreements-summary","R","examples/summary")
        self.take("coverage-flips","R","examples/coverage")
        self.take("transport","R","examples/transport",accept=lambda z:z["subset"] in ("all","confirm","ad_only14","reverse"))
        self.take("history","R","context/main")
        self.take("representatives","R","r3/main",accept=lambda z:z["arm"].startswith("q16."))
        self.take("residual","R","r4b3/main",accept=lambda z:z["arm"].startswith("q16.pool"))
        self.take("amplify","R","amplify/main")
        self.take("amplify-geometry","R","amplify/geometry_summary")
        self.take("reflect","R","reflect/main")
        self.take("mass","R","mass/main")
        self.take("mass-effects","R","mass/factor","plain")
        for model in ("ad","qwen"):
            self.take("window-"+model,"X","window-"+model+"/main")
        self.take("label-images","X","label-stats/images")
        self.take("label-rates","X","label-stats/main",
                  accept=lambda z:z["subset"]=="all" or z["menu"]=="joint")
        self.take("label-contrasts","X","label-stats/factor",
                  accept=lambda z:(z["subset"]=="all" and z["menu"]=="joint") or z["metric"]=="both")
        self.take("label-flips","X","label-stats/flips")
        self.take("label-products","X","label-stats/product",accept=lambda z:z["menu"]=="joint")
        self.take("type-focus","X","typefocus/main")
        routed=self.native("x-native","X","short","paired1 paired2")
        self.native("x-search","X","global","paired1 paired2")
        self.native("x-shrink","X","shrink","paired1 paired2")
        self.native("x-blind","X","blind","paired1 paired2")
        self.take("x-geometry","X","geom-fuse/main")
        self.take("x-bank-geometry","X","geom-few/main")
        self.diagnostic("x-diagnosis","X","diagnosis-stats",("core12.pool","core12.avg64","late24.avg64"))
        self.diagnostic("x-bank-diagnosis","X","few-post-stats",("bank.all",))
        return {"x-native":routed,"ad":ad,"kv":kv,"readers":readers,"few":few}

    def label_examples(self):
        cases = {}
        for z in self.read("X","label-stats/score.csv"):
            if z["arm"] not in ("SS","DD"):
                continue
            item = z["left"],z["right"]
            edge = cases.setdefault(item,{k:z[k] for k in ("product","camera","left","A","right","B","equal_bin")})
            assert z["A"]==edge["A"] and z["B"]==edge["B"]
            key = ".".join([z["model"],z["arm"],z["menu"]])
            assert key not in edge
            edge[key] = int(z["both"])
            edge[key+".rank"] = int(z["both_rank1"])
            edge[key+".correct"] = int(z["both_correct"])
        assert len(cases)==355
        counts,disagreements = [],[]
        for model in ("ad","qwen"):
            for arm in ("DD","SS"):
                item=model+"."+arm
                sets=Counter()
                for edge in cases.values():
                    a,b = edge[item+".base"],edge[item+".shift"]
                    edge[item]=min(a,b)
                    sets[a,b]+=1
                counts.append(dict(model=model,arm=arm,comparison="base_to_shift",
                        both=sets[1,1],added=sets[0,1],dropped=sets[1,0],none=sets[0,0]))
            sets=Counter((e[model+".DD"],e[model+".SS"]) for e in cases.values())
            counts.append(dict(model=model,arm="joint",comparison="DD_to_SS",
                    both=sets[1,1],added=sets[0,1],dropped=sets[1,0],none=sets[0,0]))
        for edge in cases.values():
            for good,bad in (("ad","qwen"),("qwen","ad")):
                if all(edge[good+"."+a] and not edge[bad+"."+a] for a in ("SS","DD")):
                    disagreements.append(dict(only=good,**edge))
        assert Counter(z["only"] for z in disagreements)==dict(ad=51,qwen=3)
        self.write("label-changes",counts)
        self.write("label-disagreements",disagreements)

    def intervals(self, datasets):
        refs = {"ad":{"ad-paired","ad-h24-paired"},"kv":{"kv24.thin","kv24.dense"},
                "w-native":{"q16.pool","core12.pool","core12.avg64","late4.pool"},"x-native":{"q16.pool"},"y-native":{"q16.pool","core12.pool","core12.avg64"},
                "readers":{"000","111"},"few":{"core12.pool","odds.all","late24.avg144"}}
        all_metrics=("batch_hit10","batch_fp10","batch_hit5","batch_fp5","within_auc","camera_auc",
                     "rank","V_type","V_location","V_joint","N_type","N_location","type_rank1","location_rank1")
        select = []
        for name,stats in datasets.items():
            for z in stats:
                strip=lambda a:a.removesuffix(".r2")
                a=strip(z["arm"])
                if strip(z["reference"]) not in refs[name] or z["metric"] not in all_metrics:
                    continue
                if name=="few" and a!="bank.all":
                    continue
                if name=="kv" and not a.startswith("kv24"):
                    continue
                if name=="y-native" and z["reference"].startswith("core12") and a not in (
                   "late24.pool","q16.full","core12.pool","core12.avg64","late24.avg144","late24.avg64"):
                    continue
                select.append(dict(dataset=name,**z))
        self.write("paired",select)

    def words(self):
        self.take("word-images","X","word-stats/main")
        self.take("word-edges","X","word-stats/edges",accept=lambda z:z["menu"]=="joint")
        self.take("word-effects","X","word-stats/ci",accept=lambda z:z["menu"]=="joint")
        self.take("word-strata","X","word-stats/strata",
                  accept=lambda z:z["group"]=="truth_letter" or (z["group"]!="product" and z["menu"]=="joint"))
        self.take("semantic-geometry","X","semantic-geometry/main",
                  accept=lambda z:z["metric"] in ("V-N","V","N","positive_gap") and
                    (z["subset"]=="all" or (not z["reference"] and z["metric"]=="V-N")) and
                    ".base." not in z["name"] and ".shift." not in z["name"])

    def type_evidence(self):
        self.words()
        self.take("strength","X","strength/main")
        self.take("strength-strata","X","strength/slices",
                  accept=lambda z:z["subset"] in ("both_m_opposite","both_g_opposite","both_m_same","both_g_same")
                  and z["name"] in ("Z.sel","L21.mean.stem","L21.mean.pred","Scores.mean.centered"))
        self.take("ordinal-counts","X","ordinal/counts")
        select=[]
        for name,category in (("main","two_products"),("single","one_product")):
            for z in self.read("X","ordinal/"+name+".csv"):
                if z["role"]=="V-N" and z["method"]!="excess":
                    continue
                if z["role"]!="V-N" and (z["method"]=="excess" or z["model"]=="ad-qwen"):
                    continue
                select.append(dict(scope=category,**z))
        self.write("ordinal",select)
        self.take("lens","X","lens/main",accept=lambda z:z["menu"]=="joint")
        self.take("lens-contrasts","X","lens/change",accept=lambda z:z["menu"]=="joint")
        self.take("zoom-design","X","zoom-design/main")

    def interventions(self):
        for name,src in (("group","group-stats"),("zoom","zoom-stats")):
            self.take(name+"-images","X",src+"/main")
            self.take(name+"-effects","X",src+"/ci",accept=lambda z:z["menu"]=="joint"
                      and z["metric"] in ("correct","rank1","margin","concrete","gate"))
            self.take(name+"-edges","X",src+"/edges")
            self.take(name+"-paired","X",src+"/edge_ci",accept=lambda z:z["metric"] in ("both","normal_both","separate","both_correct"))
        self.take("zoom-strata","X","zoom-stats/strata")
        self.take("group-spread","X","group-stats/spread",accept=lambda z:z["menu"]=="joint")
    def y(self, datasets):
        datasets["y-native"]=self.native("y-native","Y","short","paired1 paired2")
        self.take("y-geometry","Y","geom-fuse/main")
        self.take("y-geometry-contrast","Y","geom-fuse/ci")
        self.take("y-single-geometry","Y","gonly/main")
        self.diagnostic("y-diagnosis","Y","diagnosis-stats",
                        ("core12.pool","core12.avg64","late24.avg64","q16.full","full.full"))
        self.take("y-diagnosis-extra","Y","diagnosis-stats/ci",
            accept=lambda z:z["arm"] in ("core12.pool","core12.avg64","late24.avg64")
            and z["method"]=="m+g16" and z["target"]=="10" and z["metric"] in ("alarm","fp","located")
            and z["ref_method"] in ("gg","m+h16"))
        self.take("y-votes","Y","diagnosis/changes",
            accept=lambda z:z["arm"] in ("core12.pool","core12.avg64","late24.avg64","q16.pool","q16.full","full.full"))
        self.take("y-bias","Y","bias/main")
        self.take("y-escalation","Y","triage/main")
        self.take("y-middle","Y","mid-comparison/contrast")
        primary=("core12.pool","core12.avg64","late24.avg64","full.full","q16.full")
        plain=lambda name:name.removesuffix(".r2")
        self.take("y-changes","Y","short-tail/counts",accept=lambda z:z["arm"] in primary)
        self.take("y-answers","Y","short/flips",accept=lambda z:z["reference"] in ("q16.pool","q16.pool.r2")
                  and z["arm"].endswith(".r2")==z["reference"].endswith(".r2") and plain(z["arm"]) in primary)
        self.take("y-products","Y","short/product",accept=lambda z:plain(z["arm"]) in (*primary,"q16.pool"),
                  keep="arm product n auc mean_D mean_C V_binary N_binary V_type V_type_n V_location V_location_n V_joint V_joint_n N_type N_location N_joint rank")
        stats = [z for n in (1,2) for z in self.read("Y",f"corners/paired{n}.csv","ci")]
        arms = {z["arm"] for z in stats}
        base = [z for z in self.read("Y","corners/main.csv") if z["arm"] in arms]
        self.write("corners",pack(base,stats))
        self.write("corners-scoring",sensitivity(base))
        self.write("corners-factor",[dict(support="R"+str(n),**z) for n in (1,2)
                  for z in self.read("Y",f"corners/interaction{n}.csv","ci")])
        cert = json.loads(self.file("Y","corners/corner-identity.json").read_bytes())
        assert cert["passed"] and cert["rows"]==51240 and cert["audit"]==digest(self.file("Y","corners/audit.json"))
        self.write("corners-contrasts",[z for z in stats if z["reference"] and
                   plain(z["reference"]) in ("full.pool","core12.pool","core12.full")
                   and z["metric"] in ("D","C","batch_hit10","batch_fp10","within_auc","V_type","V_location","V_joint")])
        self.take("corners-flips","Y","corners/flips",accept=lambda z:z["arm"] in arms and
                  z["reference"] in arms and z["arm"].endswith(".r2")==z["reference"].endswith(".r2"))

    def exit_stats(self, root):
        prefix = root.lower()+"-exit"
        for source in ("main","ci","cost","visible_ci"):
            self.take(prefix+"-"+source.replace("_","-"),root,"exit/"+source)
        self.take(prefix+"-products",root,"exit/strata",accept=lambda z:z["policy"]=="frozen" and
                  z["arm"] in ("fixed28","all28","exit28","all20"))
        self.take(prefix+"-losses",root,"exit/errors",accept=lambda z:z["policy"]=="frozen" and
                  z["arm"]=="fixed28" and z["target"]=="10",
                  keep="support pair_id role product camera batch code bin g16 h16 arm call hit10 base10 target change")

    def additions(self):
        self.take("order-decision","X","prefix-order-stats/decision")
        self.take("order-effects","X","prefix-order-stats/ci",accept=lambda z:z["menu"]=="joint")
        self.take("order-strata","X","prefix-order-stats/slice_ci",accept=lambda z:z["menu"]=="joint")
        self.take("corners-allocation","Y","corner-strata/allocation")
        self.take("corners-transitions","Y","corner-strata/transitions",
                  accept=lambda z:z["metric"] in ("hit10","fp10") and z["segment"]=="12_576")
        self.take("corners-products","Y","corner-strata/product",accept=lambda z:
                  z["stratum"]=="all" and z["effect"]=="QR_12_576" and
                  z["metric"] in ("D","C","camera_auc","within_auc","batch_hit10","batch_fp10"))
        self.take("corners-effects","Y","corner-strata/effects",accept=lambda z:
                  z["stratum"]=="all" or (z["effect"]=="QR_12_576" and z["metric"] in
                  ("D","C","within_auc","camera_auc","batch_hit10","batch_fp10")))
        self.take("corners-subsets","Y","corner-strata/flips",accept=lambda z:
                  z["metric"] in ("hit10","fp10","rank") and z["before"].startswith("core12.")
                  and z["after"].startswith("full."))
        self.take("corners-fixed-fp","Y","corner-strata/matched_fp")

    def cascade(self,root):
        prefix=root.lower()+"-cascade"
        self.take(prefix,root,"cascade/main")
        for source in ("main","ci","cost","products","screen"):
            self.take(prefix+"-"+source,root,"cascade-outcomes/"+source)

    def surround(self):
        for source in ("main","effects","flips"):
            self.take("surround-"+source,"Y","surround-stats/"+source)
        records=self.read("Y","surround/geometry.csv")
        groups=[]
        for s in ("R1","R2"):
            for side in ("normal","visible"):
                subset=[x for x in records if x["role"]==side and x["support"]==s]
                assert len(subset)==720
                groups.append(dict(support=s,role=side,n=len(subset),**{
                    k:sum(float(x[k]) for x in subset)/len(subset) for k in ("mean_distance","inversion_rate")}))
        self.write("surround-geometry",groups)
        self.write("surround-scoring",sensitivity(self.read("Y","surround/main.csv")))
        self.take("surround-products","Y","surround-stats/products",accept=lambda z:
                  z["reference"]=="interaction" and z["metric"] in ("D","C","within_auc","batch_hit10","batch_fp10"))

    def guard(self,root):
        prefix=root.lower()+"-guard-"
        for source in ("main","screen","cost"):
            self.take(prefix+source,root,"guard-band/"+source)
        self.take(prefix+"ci",root,"guard-band/ci",accept=lambda z:z["target"]=="10" and
             z["arm"]=="guard" and z["metric"] in
             ("hit","fp","hit_QS","hit_nonQS","n_type_wrong","joint","located","type_correct"))
        self.take(prefix+"products",root,"guard-band/strata",accept=lambda z:
             z["target"]=="10" and z["axis"]=="product" and z["arm"]=="guard",
             keep="target support arm axis level n hit hit_lost fp fp_lost located located_n joint joint_n type_correct type_correct_n n_type_wrong V_binary N_binary")
        self.take(prefix+"change",root,"guard-band/flips",accept=lambda z:z["target"]=="10" and
                  z["arm"]=="guard" and z["reference"]=="fixed28")

    def w(self,datasets):
        datasets["w-native"]=self.native("w-native","W","short","paired1 paired2")
        self.take("w-geometry","W","geom-fuse/main")
        self.take("w-geometry-contrast","W","geom-fuse/ci")
        self.diagnostic("w-diagnosis","W","diagnosis-stats",
                        ("core12.pool","core12.avg64","late24.avg64","late4.pool","full.full"))
        self.take("w-votes","W","diagnosis/changes")
        self.take("w-changes","W","short-tail/counts")
        self.take("w-answers","W","short/flips",accept=lambda z:z["reference"] in ("q16.pool","q16.pool.r2")
                  and z["arm"].endswith(".r2")==z["reference"].endswith(".r2"))
        self.take("w-products","W","short/product",
                  keep="arm product n auc mean_D mean_C V_binary N_binary V_type V_type_n V_location V_location_n V_joint V_joint_n N_type N_location N_joint rank")

    def carrier(self):
        self.take("carrier-responses","Y","carrier-stats/main",accept=lambda z:z["stratum"]=="all")
        self.take("carrier-flips","Y","carrier-stats/flips",accept=lambda z:z["stratum"]=="all")
        self.take("carrier-effects","Y","carrier-stats/effects",accept=lambda z:
                  z["stratum"]=="all" or (z["reference"]=="delta" and z["mask"] in ("V","V-B")
                  and z["metric"] in ("K","O","K_on_T","O_on_T","K_removed","K_insert",
                     "D_self","D_S","K_minus_D_S","D_S_minus_D_self","A8_D","joint_net")))
        self.take("carrier-products","Y","carrier-stats/products",accept=lambda z:
                  z["stratum"]=="all" and z["mask"] in ("V","V-B") and z["metric"] in
                  ("K","O","K_on_T","K_minus_D_S","D_S_minus_D_self","A8_D","joint_net"))

    def text_reader(self):
        self.take("text-source","X","text-effects/main",accept=lambda z:
                  z["subset"]=="all" and z["menu"]=="joint")
        self.take("text-flips","X","text-effects/transitions",accept=lambda z:
                  z["metric"] in ("corrected_both","both","flip","rank1","concrete","correct"))
        self.take("text-effects","X","text-effects/effects",accept=lambda z:
                  (z["menu"]=="joint" and z["subset"]=="all")
                  or z["metric"] in ("corrected_both","flip_minus_normal","both_minus_normal"))
        self.take("text-products","X","text-effects/products",accept=lambda z:
                  z["metric"]=="corrected_both" and z["contrast"] in ("menu","stem","tail","all"))

    def account(self):
        meta=json.loads(self.file("R","account/account.json").read_bytes())
        assert [str(n) for n in self.roots.values()]==meta["roots"] and not meta["stages"]
        for name,sig in meta["outputs"].items():
            self.file("R","account/"+name,sig)
        rows=self.take("waves","R","account/waves","plain")
        for tag,path in self.roots.items():
            active=[z for z in rows if z["run"]==path.name]
            assert {z["stage"]+".queue.json" for z in active}=={p.name for p in (path/"config").glob("*.queue.json")}
            for z in active:
                assert digest(path/"config"/(z["stage"]+".queue.json"))==z["queue_sha256"]
        assert sum(int(z.get("answer_rows_passed") or 0) for z in rows)==meta["accepted_job_answer_rows"]
        self.write("cost",[{k:v for k,v in meta.items() if isinstance(v,(str,float,int))}])

    def one_call(self,root):
        prefix=root.lower()+"-one-"
        for table in ("main","cost","screen"):
            self.take(prefix+table,root,"one-call/"+table)
        self.take(prefix+"ci",root,"one-call/ci",accept=lambda z:z["target"]=="10" and
                 z["arm"] in ("fixed_one","all_one"))
        self.take(prefix+"changes",root,"one-call/changes",accept=lambda z:
                 z["arm"]=="fixed_one" and z["reference"]=="fixed28" and z["target"]=="10" and z["support"]=="both")
        self.take(prefix+"strata",root,"one-call/strata",accept=lambda z:
                 z["target"]=="10" and z["support"]=="both" and z["metric"] in ("hit","fp","n_type_wrong","joint"))

    def exit76(self,root):
        name=root.lower()+"-76-"
        for item in ("main","screen","cost","swaps"):
            self.take(name+item,root,"exit76/"+item)
        self.take(name+"ci",root,"exit76/ci",accept=lambda z:z["arm"]=="fixed76")
        self.take(name+"flips",root,"exit76/flips",accept=lambda z:z["support"]=="both"
                  and z["reference"]=="fixed28")
        self.take(name+"strata",root,"exit76/strata",accept=lambda z:z["axis"]=="product" and
                  z["reference"]=="fixed28" and z["support"]=="both")
        self.take(name+"swap-cases",root,"exit76/swap_cases",
                  accept=lambda z:len({z[k] for k in ("HH","HG","HV","GV")})>1)

    def switches(self,root):
        p=root.lower()+"-switch-"
        doc=json.loads(self.file(root,"switch-stats/audit.json").read_bytes())
        assert doc["simulated"] is False
        self.take(p+"margins",root,"switch-stats/margins")
        self.take(p+"effects",root,"switch-stats/effects",accept=lambda z:
                  z["subset"]=="all" or (z["target"]=="10" and z["arm"]=="core12.pool"))
        self.take(p+"camera",root,"switch-stats/camera",accept=lambda z:z["product"]=="*" or
                  (z["target"]=="10" and z["arm"]=="core12.pool" and
                  (z["product"]=="toy" or z["camera"]=="*")))
        self.write(p+"scoring",self.switch_counts(root))

    def switch_counts(self,root):
        rows=self.read(root,"switch/cases.csv")
        for s in ("R1","R2"):
            for r in ("R1","R2"):
                for side in ("V","N"):
                    q=[z for z in rows if (z["S"],z["R"],z["role"])==(s,r,side)]
                    assert len(q)==len({z["pair_id"] for z in q})==len(rows)//8
                    y=dict(S=s,R=r,role=side,n=len(q),invalid=sum(z["valid"]=="0" for z in q),
                           ties=sum(z["tie"]=="1" for z in q),changes=sum(z["library"]!=z["first"] for z in q),
                           reuse=sum(int(z["original"]) for z in q))
                    for k in ("pred","period","strict","library"):
                        y[k+"_yes"]=sum(z[k]==("9454" if k=="library" else "Yes") for z in q)
                        y[k+"_invalid"]=sum(z[k] not in (("9454","2753") if k=="library" else ("Yes","No")) for z in q)
                    yield y

    def hot(self,root,folder="hot",name="latency"):
        for f in ("main","hardware","ci","repeats"):
            self.take(name+"-"+f,root,folder+"/"+f)
        self.take(name+"-strata",root,folder+"/strata",
                  accept=lambda z:z["axis"] in ("gpu","alarm","early","batch"))
        rows = self.read(root,folder+"/cases.csv")
        by = {}
        for z in rows:
            i = z["support"],z["pair_id"],z["role"]
            q = by.setdefault(i,{})
            assert z["arm"] not in q
            q[z["arm"]] = z
        assert len(by)==1440 and all(len(q)==10 for q in by.values())
        out=[]
        for s in ("both","R1","R2"):
            for early in (0,1):
                w=[q for (sup,_,_),q in by.items() if (s=="both" or s==sup)
                   and int(q["fixed28"]["early"])==early]
                for a in ("fixed28","all28","all20"):
                    assert all(q["fixed28"]["worker"]==q[a]["worker"] for q in w)
                    out.append(dict(support=s,early_fixed28=early,n=len(w),arm=a,
                                    ms=sum(float(q[a]["ms"]) for q in w)/len(w),
                                    alarms=sum(int(q[a]["alarm"]) for q in w),
                                    tokens=sum(int(q[a]["tokens"]) for q in w)))
        self.write(name+"-paths",out)

    def region(self):
        for file in ("transitions","product"):
            self.take("region-"+file,"X","region-stats/"+file)
        self.take("region-effects","X","region-stats/effects",accept=lambda z:
                  z["subset"]=="all" or z["metric"] in ("f","net","net125","first","response"))

    def wordswap(self):
        for file in ("main","effects"):
            self.take("wordswap-"+file,"X","wordswap-stats/"+file,accept=lambda z:
                      (z["menu"]=="joint" and z["subset"]=="all")
                      or z["metric"] in ("corrected_both","flip_minus_normal"))
        self.take("wordswap-flips","X","wordswap-stats/transitions")
        self.take("wordswap-products","X","wordswap-stats/products",
                  accept=lambda z:z["metric"]=="corrected_both")

    def field(self):
        for file in ("main","effects"):
            self.take("field-"+file,"X","field-stats/"+file,accept=lambda z:
                      (z["menu"]=="joint" and z["subset"]=="all") or
                      (z["metric"] in ("corrected_both","flip_minus_normal","rank1","correct") and
                       z.get("contrast","late") in ("late","early","joint")))
        self.take("field-flips","X","field-stats/flips")
        self.take("field-products","X","field-stats/products",accept=lambda z:
                  z["metric"]=="corrected_both" and z["contrast"] in ("late","early","joint")
                  and z["route"]=="own")
        images=self.read("X","field-stats/images.csv")
        grouped=[]
        for m in ("ad","qwen"):
            for route,direction in (("own","next"),("own","prev"),("matched","next")):
                for role in (("V","N") if route=="own" else ("N",)):
                    for a in ("00","01","10","11"):
                        key=dict(model=m,route=route,direction=direction,role=role,arm=a)
                        x=[r for r in images if all(r[k]==v for k,v in key.items())]
                        assert len(x)==360
                        grouped.append(dict(**key,n=len(x),**{k:sum(float(z[k]) for z in x)/len(x)
                                            for k in ("angle","l2","windows","changed")}))
        self.write("field-doses",grouped)

    def crop(self,root="X",name="crop",source="crop"):
        scores=self.read(root,source+"/main.csv")
        self.write(name+"-scoring",sensitivity(scores))
        paired=self.take(name+"-paired",root,source+"-stats/paired")
        self.write(name+"-native",pack(scores,paired))
        self.take(name+"-answers",root,source+"/flips")
        for k in ("cost","main"):
            self.take(name+"-"+k,root,source+"-stats/"+k)
        self.take(name+"-flips",root,source+"-stats/flips",accept=lambda z:
                  z["target"]=="10" and z["policy"]=="batch" and z["method"]=="m")

    def triage(self):
        """T10: joint native answers under the three Y policies discussed before close."""
        original=self.read("Y","short/cases.csv")
        by={(z["arm"],z["pair_id"]):z for z in original}
        exit_rows=self.read("Y","cascade/cases.csv")
        early={(z["support"],z["pair_id"],z["role"]):int(z["early"]) for z in exit_rows}
        ids=sorted({pid for _,pid,_ in early})
        assert len(ids)==720 and len(early)==len(exit_rows)==2880 and len(by)==len(original)
        out=[]
        for role,prefix in (("visible","V"),("normal","N")):
            keys=[prefix+"_"+q for q in ("binary","type","location")]
            counts=Counter()
            for pid in ids:
                decisions=[]
                for support,suffix in (("R1",""),("R2",".r2")):
                    just=by["late4.pool"+suffix,pid]
                    spread=[by[a+suffix,pid] for a in ("core12.avg64","late24.avg64","q16.pool")]
                    answers=[z[k] for z,k in zip(spread,keys,strict=True)]
                    assert all(bool(just[k])==bool(z) for z,k in zip(answers,keys,strict=True))
                    if not all(answers):
                        continue
                    x=all(int(just[k]) for k in keys)
                    y=all(map(int,answers))
                    stop=early[support,pid,role]
                    decisions.append([x if stop else y,role=="normal" if stop else y,y])
                if not decisions:
                    continue
                assert len(decisions)==2
                hits=[int(a and b) for a,b in zip(*decisions,strict=True)]
                counts[tuple(hits)]+=1
            assert sum(counts.values())==(670 if role=="visible" else 720)
            for (tiny,skip,fixed),n in sorted(counts.items()):
                out.append(dict(role=role,tiny=tiny,skip=skip,fixed=fixed,count=n))
        self.write("y-triage",out)

    def candidate(self):
        """Release frozen parameters and compact W examples, never a prediction dump."""
        from .inc_candidate import Gate
        keep="product support n_fit fit_sha g16_median m_mean m_sd g16_mean g16_sd original_t10".split()
        folds={}
        gates={}
        for pool,n in (("Y",720),("W",1080)):
            keys=Counter()
            for z in self.read(pool,"exit/folds.csv"):
                if z["policy"]!="frozen":
                    continue
                k=(z["product"],z["support"])
                keys[k]+=1
                record={a:z[a] for a in keep}
                assert z["n_fit"]=="340" and folds.setdefault(k,record)==record
                gates[k]=Gate.from_row(record)
            assert len(keys)==36 and set(keys.values())=={n//180}
            always={(z["support"],z["pair_id"]):z for z in self.read(pool,"geom-fuse/cases.csv")
                    if z["arm"]=="core12.pool" and z["method"]=="m+g16" and z["policy"]=="frozen"}
            assert len(always)==2*n
            records=self.read(pool,"cascade/cases.csv")
            assert len(records)==4*n
            seen=set()
            selected=set()
            outputs=[]
            for z in sorted(records,key=lambda v:(v["pair_id"],v["support"],v["role"])):
                k=(z["product"],z["support"])
                a=always[z["support"],z["pair_id"]]
                key=(z["pair_id"],z["support"],z["role"])
                assert key not in seen
                seen.add(key)
                assert all(z[c]==a[c] for c in ("support_view","product","camera","batch"))
                suffix={"visible":"v","normal":"n"}[z["role"]]
                g,m=float(a["g16_"+suffix]),float(a["margin_"+suffix])
                rule=gates[k]
                call=rule.keep(g)
                assert rule.score(g,m)==float(a[suffix]) and rule.original_t10==float(a["t10"])
                baseline=rule.score(g,m)>rule.original_t10
                alarm=rule.decide(g,m if call else None)
                assert (call,alarm,baseline,baseline and not alarm)==tuple(
                    int(z[c]) for c in ("binary_call","original_t10","full10","lost10"))
                if pool=="W" and (alarm!=baseline or k not in selected):
                    outputs.append(dict(product=k[0],support=k[1],pair_id=z["pair_id"],role=z["role"],
                                        g16=g,audit_m=m,binary_call=int(call),always=int(baseline),alarm=int(alarm)))
                    selected.add(k)
        self.write("candidate-folds",[folds[k] for k in sorted(folds)])
        self.write("candidate-examples",outputs)

    def products(self):
        records=[]
        primary=[]
        keep="arm product n auc mean_D mean_C V_binary N_binary V_type V_type_n V_location V_location_n V_joint V_joint_n".split()
        for run,root in self.roots.items():
            meta=json.loads(self.file(run,"products-v2/audit.json").read_bytes())
            assert meta["root"]==str(root) and meta["module"]==digest(Path(__file__).with_name("inc_product_audit.py"))
            for name,v in sorted(meta["tables"].items()):
                for f,sig in v["inputs"].items():
                    assert self.file(run,name+"/"+Path(f).name,sig)==Path(f)
                source=self.file(run,"products-v2/"+name+"/product.csv",v["output_sha256"])
                records.append(dict(run=run,table=name,rows=v["rows"],verdict=v["verdict"],
                                    sha256=v["output_sha256"]))
                if name!=("context" if run=="R" else "short"):
                    continue
                with source.open() as stream:
                    rows=list(csv.DictReader(stream))
                assert len(rows)==v["rows"]
                for z in rows:
                    if z["arm"].removesuffix(".r2") in ("core12.pool","core12.avg64","q16.pool",
                             "q16.full","late24.avg64","late4.pool","full.full","div.pool"):
                        primary.append(dict(run=run,**{k:z.get(k,"") for k in keep}))
        assert {z["run"] for z in primary}==set(self.roots)
        self.write("products-audit",records)
        self.write("products",primary)

    def populations(self):
        """Verify raw manifests and pair exclusivity. Do not load isolation lists."""
        from hashlib import sha256
        objects=set()
        all_support={}
        fingerprints={}
        output=[]
        for key,root in self.roots.items():
            if key=="R":
                base=Path(json.loads((root/"provenance/initial.json").read_bytes())["parent"])/"data"
                population="P"
            else:
                base=root/"dataset/data"
                population=key
            path=base/"MANIFEST.sha256"
            manifest=digest(path)
            self.sources[population+"/data/MANIFEST.sha256"]=manifest
            ids={name:sig for sig,name in (s.split("  ",1) for s in path.read_text().splitlines())}
            def checked(name):
                raw=(base/name).read_bytes()
                assert sha256(raw).hexdigest()==ids[name]
                self.sources[population+"/data/"+name]=ids[name]
                return list(map(json.loads,raw.splitlines()))
            pairs=checked("pairs.jsonl")
            items=checked("items.jsonl")
            supports=checked("supports.jsonl")
            questions=checked("questions.jsonl")
            by_id={z["view_id"]:z for z in items}
            assert 2*len(pairs)==len(by_id)==len(items)
            assert len(questions)==len({q["question_id"] for q in questions})
            assert set(q["view_id"] for q in questions)==set(by_id)
            qs={(z["view_id"],z["kind"]) for z in questions}
            assert len(qs)==len(questions)
            if key!="R":
                f=root/"acceptance/expansion.json"
                self.sources[key+"/acceptance/expansion.json"]=digest(f)
                audit=json.loads(f.read_bytes())
                assert audit["manifest"]==manifest
            for z in supports:
                assert all_support.setdefault(z["view_id"],(z["group_id"],z["image_sha256"]))==(
                    z["group_id"],z["image_sha256"])
            batches=sorted({z.get("batch","parent") for z in pairs})
            for b in batches:
                block=[z for z in pairs if z.get("batch","parent")==b]
                assert len(block)==180 and set(Counter(z["product"] for z in block).values())=={10}
                counts=Counter()
                for z in block:
                    assert len(set(z["support"].values()))==2 and set(z["support"].values())<=set(all_support)
                    for side in ("normal","visible"):
                        view=z[side]["view_id"]
                        item=by_id[view]
                        oid=item["group_id"]
                        assert oid==z[side]["group_id"] and oid not in objects
                        assert item["pair_id"]==z["pair_id"] and item["role"]==side
                        assert item["camera"]==z["camera"] and item["product"]==z["product"]
                        objects.add(oid)
                        for k in ("image_sha256","rgb_sha256","resized_sha256"):
                            assert fingerprints.setdefault((k,item[k]),oid)==oid
                        assert (view,"binary") in qs
                        counts["exposed"]+=int(item["s0_exposed"])
                        if side=="visible":
                            counts["type"]+=(view,"type") in qs
                            counts["location"]+=(view,"location") in qs
                            counts["both"]+=all((view,t) in qs for t in ("location","type"))
                            counts["tiny"]+=item["area_bin"]=="tiny"
                        else:
                            assert all((view,t) in qs for t in ("location","type"))
                extra={}
                if key!="R":
                    doc=audit["cohorts"][b]
                    assert counts["exposed"]==doc["s0_exposed_views"]
                    extra["s0_groups"]=doc["s0_exposed_groups"]
                output.append(dict(pool=population,batch=b,pairs=len(block),images=2*len(block),
                              questions=4*len(block)+counts["type"]+counts["location"],**counts,**extra,
                              manifest=manifest,ordered_ids=sha256("\n".join(z["pair_id"] for z in block).encode()).hexdigest()))
        assert len(objects)==4680 and len(output)==13
        assert objects.isdisjoint(z[0] for z in all_support.values())
        assert len(all_support)==180
        self.write("populations",output)

    def intercell(self):
        for file in ("main","effects"):
            self.take("intercell-"+file,"X","intercell-stats/"+file,accept=lambda z:
                      (z["menu"]=="joint" and z["subset"]=="all")
                      or z["metric"] in ("corrected_both","flip_minus_normal"))
        self.take("intercell-flips","X","intercell-stats/transitions")
        self.take("intercell-products","X","intercell-stats/products",
                  accept=lambda z:z["metric"]=="corrected_both")
        self.take("intercell-trace","X","intercell/trace")

    def natural(self):
        for name in ("photometry/main","photometry/product","natural/days-main","natural/days-time",
                     "natural/days-coverage","natural/straddle-main"):
            out=[]
            for tag in "XYW":
                for z in self.read(tag,name+".csv"):
                    if name=="natural/straddle-main" and z["subset"]!="all" and z["signal"] not in ("f28","f28-ffull"):
                        continue
                    out.append(dict(pool=tag,**z))
            self.write(name.replace("/","-").removeprefix("natural-"),out)
        self.take("tone-main","X","tone/main")
        self.take("tone-float","X","tone-float/main")
        for file in ("main","product"):
            out=[]
            for tag in "XYW":
                for z in self.read(tag,"outside/"+file+".csv"):
                    if file=="main" or (z["metric"]=="auc_h7_mean" and z["subset"] in ("clear","all")):
                        out.append(dict(pool=tag,**z))
            self.write("outside-"+file,out)

    def gain(self):
        for name in ("main","dosage"):
            self.take("gain-input-"+name,"X","gain-input/"+name)
        self.take("gain-main","X","gain-stats/main")
        self.take("gain-transitions","X","gain-stats/transitions",accept=lambda z:z["product"]=="all")
        self.take("gain-products","X","gain-stats/product",accept=lambda z:
                  z["metric"] in ("V_gate_f","N_gate_f","V_m","N_m","V_g16","N_g16","V_yes","N_yes"))

    def corner(self):
        self.take("corner-coverage","X","corner-stats/coverage")
        self.take("corner-main","X","corner-stats/main",accept=lambda z:
                  (z["subset"] in ("clear","no_corner") and
                   (z["role"] in ("visible","normal") or z["metric"] in ("m","f","g16")))
                  or (z["role"] in ("visible","normal") and z["route"] in ("all28","fixed28","full","ad")
                      and z["metric"] in ("m","gate_f")))
        self.take("corner-flips","X","corner-stats/flips",accept=lambda z:
                  z["subset"] in ("clear","no_corner","matched","matched_no_corner"))
        self.take("corner-products","X","corner-stats/product",accept=lambda z:
                  (z["route"]=="fixed28" and z["subset"]=="no_corner" and z["metric"]=="m")
                  or (z["route"] in ("all28","full","ad") and z["subset"]=="clear" and
                      z["metric"] in ("m","gate_f")))

    def entry(self):
        self.take("candidate-traces","W","entry/checks")

    def crop_counts(self):
        raw=self.read("X","crop/cost.csv")
        assert len(raw)==2880
        out=[]
        for width in sorted(set(int(z["windows"]) for z in raw)):
            rows=[z for z in raw if int(z["windows"])==width]
            out.append(dict(windows=width,n=len(rows),**{k+"_"+col:v
                for k in ("h31","control") for col,v in (
                ("exact",sum(int(x[k+"_changed"])==0 for x in rows)),
                ("peak",max(float(x[k+"_max_abs"]) for x in rows)))}))
        self.write("crop-width",out)

    def padded(self,root):
        name=root.lower()+"-pad-"
        path="pad/"
        scores=self.read(root,path+"scores.csv")
        self.write(name+"scoring",sensitivity(scores))
        paired=self.take(name+"paired",root,path+"paired")
        self.write(name+"native",pack(scores,paired))
        for k in ("main","drift","changes"):
            self.take(name+k,root,path+k)
        self.take(name+"flips",root,path+"flips",accept=lambda z:
            z["target"]=="10" and z["policy"]=="batch" and z["method"]=="m")

        for k in ("decision","tiny","products"):
            self.take(name+k,root,"pad-stats/"+k)

    def visual_time(self):
        for k in ("hardware","main","ci","strata","repeats","decision","answers"):
            self.take("w-visual-"+k,"W","visual-cost/"+k)

    def regrid(self):
        raw=self.read("X","regrid/main.csv")
        self.write("regrid-scoring",sensitivity(raw))
        self.write("regrid-answers",[{k:z[k] for k in z if k in
                 "arm n mean_D mean_C within_auc V_type N_type V_location N_location V_location_n "
                 "V_joint N_joint hits fp pair_wins mean_coverage".split()} for z in raw])
        for k in ("decision","cost","main","paired","strata"):
            self.take("regrid-"+k,"X","regrid-stats/"+k)
        self.take("regrid-changes","X","regrid/flips")

    def cycles(self):
        for k in ("main","paired","product","transitions","numerics","decision"):
            self.take("cycle-"+k,"X","cycle-stats/"+k)

    def bypass(self):
        scores=self.read("X","bypass/main.csv")
        scores.extend(z for z in self.read("X","short/main.csv") if z["arm"] in
                      ("full.full","full.full.r2","q16.pool","q16.pool.r2"))
        assert len(scores)==16
        paired=self.take("bypass-paired","X","bypass-stats/paired",accept=lambda z:
            z["reference"]=="" or z["metric"] in
            ("batch_hit10","batch_fp10","V_type","V_location","within_auc","camera_auc","D","C",
             "batch_hit5","batch_fp5","V_joint","N_type","N_location","N_joint","batch_tiny_hit10","V_vote"))
        self.write("bypass-scoring",sensitivity(scores))
        self.write("bypass-native",pack(scores,paired))
        for k in ("main","cost","decision"):
            self.take("bypass-"+k,"X","bypass-stats/"+k)
        self.take("bypass-strata","X","bypass-stats/strata",accept=lambda z:
            z["axis"] in ("all","bin","code") or
            (z["axis"]=="product" and z["mode"] in ("b","c","d") and
             z["reference"] in ("core12.pool","core12.pool.r2")))
        self.take("bypass-changes","X","bypass/flips")

    def ownership(self):
        for k in ("decision","answers","main","pairs","product"):
            self.take("slot-order-"+k,"X","ownership-stats/"+k)

    def mlp(self):
        for k in ("main","cross","decision","answers","flips","matched","joint"):
            self.take("mlp-"+k,"X","mlp-stats/"+k)
        self.take("mlp-coverage","X","mlp/coverage")
        self.take("mlp-doses","X","mlp/doses")
        self.take("mlp-products","X","mlp-stats/products",accept=lambda z:z["mode"] in ("a","g","u","b"))

    def registration(self):
        for k in ("main","support","hist"):
            self.take("shift-input-"+k,"X","shift-input/"+k)
        for k in ("main","answers","blocks","decision","cross","dose"):
            self.take("shift-"+k,"X","shift-stats/"+k)
        self.take("shift-flips","X","shift-stats/flips",accept=lambda t:t["cell"]=="10")
        self.take("shift-paired","X","shift-stats/paired",accept=lambda t:
                  t["cell"] in ("10","aligned") and t["metric"] not in ("retained_mask","V_changed","N_changed"))
        self.take("shift-strata","X","shift-stats/strata",accept=lambda t:t["cell"]=="10" and
                  t["reference"]=="00" and t["metric"].split("__")[1] in
                    ("D","V_yes","N_yes","coverage","batch_m+g16_hit10","batch_m+g16_fp10",
                     "fixed_m+g16_hit10","fixed_m+g16_fp10"))
        self.take("shift-products","X","shift-stats/product",accept=lambda t:t["cell"] in ("00","10"))

    def subspace(self):
        for k in ("main","decision","diagnostics","dose"):
            self.take("subspace-design-"+k,"X","subspace-design/"+k)
        self.take("subspace-restored","X","subspace-proof/main")
        proof=json.loads(self.file("X","subspace-proof/audit.json").read_bytes())
        gate=proof["gate"]
        if any(gate.values()):
            for k in ("main","answers","decision","flips","paired","strata"):
                self.take("subspace-"+k,"X","subspace-stats/"+k)
            self.take("subspace-products","X","subspace-stats/product",accept=lambda t:t["arm"] in ("a","r"))
            if all(gate.values()):
                self.take("subspace-cross","X","subspace-stats/cross")


    def charge(self):
        for k in ("main","blocks"):
            self.take("charge-design-"+k,"W","charge-design/"+k)
        for k in ("main","decision","answers","product","flips","blocks"):
            self.take("charge-"+k,"W","charge-stats/"+k)

    def isolation(self):
        prior=json.loads(self.file("X","shift-stats/audit.json").read_bytes())
        if prior["promote"]:
            return
        for k in ("main","excluded","residuals","change"):
            self.take("isolated-input-"+k,"X","isolate-input/"+k)
        self.take("isolated-physical","X","isolate/dose")
        for k in ("main","dose","answers"):
            self.take("isolated-"+k,"X","isolate-stats/"+k)
        self.take("isolated-product","X","isolate-stats/product",
                  accept=lambda t:t["metric"] in ("m_rank","m_rank_tie","m_D","V_yes","N_yes"))

    def shared(self):
        self.take("shared-cohort","X","shared-input/cohort")
        self.take("shared-dose","X","shared/main")
        self.take("shared-proposals","X","shared/proposals")
        for k in ("decision","primary","answers","effects","mixture","strata","product"):
            self.take("shared-"+k,"X","shared-stats/"+k)

    def gram(self):
        for k in ("overview","decision"):
            self.take("gram-input-"+k,"X","gram-input/"+k)
        old=json.loads(self.file("X","gram-input/audit.json").read_bytes())
        assert old["gate"] is False
        for k in ("overview","decision"):
            self.take("gram-complete-"+k,"X","gram-complete/"+k)
        info=json.loads(self.file("X","gram-complete/audit.json").read_bytes())
        assert old["sha"]["packets.bin"]==info["sha"]["packets.bin"]
        if info["gate"]:
            for k in ("main","decision","superiority","answers","product","paired","strata","flips"):
                self.take("gram-"+k,"X","gram-stats/"+k)

    def axes(self):
        for k in ("main","columns","cases"):
            self.take("axes-"+k,"X","axes/"+k)

    def compact(self,run,study='compact'):
        tag=run.lower()+"-"+study+"-"
        scores=self.read(run,study+"/main.csv")
        scores.extend(z for z in self.read(run,"short/main.csv") if z["arm"] in
                      ("full.full","full.full.r2","q16.pool","q16.pool.r2"))
        assert len(scores)==(12 if study=="compact" else 16)
        paired=self.take(tag+"paired",run,study+"-stats/paired",accept=lambda z:
            z["reference"]=="" or z["metric"].startswith("fixed_") or z["metric"] in
            ("batch_hit10","batch_fp10","V_type","V_location","within_auc","camera_auc","D","C",
             "batch_hit5","batch_fp5","V_joint","N_type","N_location","N_joint","batch_tiny_hit10","V_vote"))
        self.write(tag+"scoring",sensitivity(scores))
        self.write(tag+"native",pack(scores,paired))
        for k in ("main","decision","flips"):
            self.take(tag+k,run,study+"-stats/"+k)
        self.take(tag+"strata",run,study+"-stats/strata",accept=lambda z:
            z["axis"] in ("all","bin","code") or
            (z["axis"]=="product" and z["mode"]!="a" and
             z["reference"] in ("core12.pool","core12.pool.r2")))
        self.take(tag+"changes",run,study+"/flips")
        self.take(tag+"drift",run,study+"/drift")
        if study=="pairgrid":
            self.take(tag+"advantage",run,study+"-stats/advantage")

    def terminal(self):
        ref=("a","A0","F0","J0")
        for k in ("gate","natural","geometry"):
            self.take("terminal-"+k,"X","terminal/"+k)
        raw=self.read("X","terminal/main.csv")
        assert len(raw)==148
        self.write("x-terminal-scoring",[dict(v,model=z["model"],support=z["support"])
                   for z,v in zip(raw,sensitivity(raw),strict=True)])
        for k in ("decision","contrasts","cross","joint"):
            self.take("terminal-"+k,"X","terminal-stats/"+k)
        for k in ("arms","answers","changes"):
            self.take("terminal-"+k,"X","terminal-stats/"+k,
                      accept=lambda z:z["arm"] in ref or (k=="arms" and z["metric"] in
                          ("D","C","yes_gap","hit10","fp10","within_auc","selected32","h32")))
        self.take("terminal-strata","X","terminal-stats/strata",accept=lambda z:z["axis"]!="product_camera")
        self.take("terminal-flips","X","terminal-stats/flips",accept=lambda z:
                  z["component"]=="J" and (int(z["V_binary"]) or int(z["N_yes"])))

    def restore(self):
        for k in ("main","degrees"):
            self.take("restore-input-"+k,"X","restore-input/"+k)
        self.take("restore-parsers","X","restore/parsers")
        for k in ("decision","rows","answers","changes"):
            self.take("restore-"+k,"X","restore-stats/"+k)
        self.take("restore-main","X","restore-stats/main",accept=lambda z:
            (z["stratum"]=="all" and z["term"] in ("a","t","p","rt","rp","E","rt-t","rp-p","t-a","p-a")
             and z["metric"] in ("rank","rank_tie","D","C","yes_sep","V_yes","N_yes")) or
            (z["term"]=="E" and z["metric"] in ("rank","D","yes_sep")))
        self.take("restore-product","X","restore-stats/product",accept=lambda z:z["term"]=="E")
        self.take("restore-examples","X","restore-stats/examples",accept=lambda z:
                  z["method"]=="original" and z["model"]=="ad" and z["route"] in ("u","d","k"))
        self.take("restore-ceiling","X","restore-ceiling/main")

    def offer(self):
        for k in ("sensitivity","hardware","projections"):
            self.take("offer-"+k,"W","offer/"+k)
        for k in ("main","screen","conditional","ci","cost","drift","timing","timing_strata"):
            self.take("offer-"+k.replace("_","-"),"W","offer-stats/"+k)
        self.take("offer-strata","W","offer-stats/strata",accept=lambda z:z["axis"]!="product_camera")
        audit=json.loads(self.file("W","offer-stats/audit.json").read_bytes())
        if "changes.csv" in audit["sha"]:
            self.take("offer-changes","W","offer-stats/changes")

    def recipient(self):
        for k in ("parsers","geometry"):
            self.take("recipient-"+k,"X","recipient/"+k)
        for k in ("decision","substitute","answers","model_diff"):
            self.take("recipient-"+k.replace("_","-"),"X","recipient-stats/"+k)
        self.take("recipient-main","X","recipient-stats/main",accept=lambda z:
            (z["stratum"]=="all" and z["metric"] in ("rank","D","C","yes_sep","V_yes","N_yes","V_m","N_m"))
            or (z["term"]=="E" and z["metric"] in ("rank","D","yes_sep") and z["contrast"].startswith("r-")))
        self.take("recipient-changes","X","recipient-stats/changes",accept=lambda z:z["stratum"]=="all")
        self.take("recipient-product","X","recipient-stats/product",accept=lambda z:
                  z["term"]=="E" and z["metric"] in ("rank","D") and z["contrast"] in ("r-x","r-f","r-w","r-b"))
        self.take("recipient-examples","X","recipient-stats/examples",accept=lambda z:
                  z["model"]=="ad" and z["contrast"] in ("r-w","r-b","r-f") and float(z["E_rank"])!=0,
                  keep="pair_id product camera bin code model support contrast T_rank P_rank E_rank T_D P_D E_D E_yes_sep")

    def paths(self):
        for k in ("parsers","dose","clamp"):
            self.take("path-"+k,"X","decode-path/"+k)
        for k in ("decision","strength","model_diff"):
            self.take("path-"+k.replace("_","-"),"X","decode-path-stats/"+k)
        for k in ("answers","changes"):
            self.take("path-"+k,"X","decode-path-stats/"+k,accept=lambda z:z["stratum"]=="all")
        self.take("path-main","X","decode-path-stats/main",accept=lambda z:
            z["stratum"]=="all" or (z["term"]=="E" and z["metric"] in ("rank","D","yes_sep")
            and z["contrast"] in ("I","Q","B","I-number")))
        self.take("path-product","X","decode-path-stats/product",accept=lambda z:z["term"]=="E"
            and z["contrast"] in ("I","Q","B") and z["metric"] in ("rank","D"))
        self.take("path-examples","X","decode-path-stats/examples",accept=lambda z:
                  z["contrast"]=="I" and float(z["E_rank"])!=0,
                  keep="pair_id product camera bin code model anchor support contrast T_rank P_rank E_rank T_D P_D E_D E_yes_sep")

    def sender(self):
        self.take("sender-origin","X","sender-input/endpoints")
        for k in ("parsers","dose"):
            self.take("sender-"+k,"X","sender/"+k)
        for k in ("decision","strength","model_diff"):
            self.take("sender-"+k.replace("_","-"),"X","sender-stats/"+k)
        for k in ("answers","changes"):
            self.take("sender-"+k,"X","sender-stats/"+k,accept=lambda z:z["stratum"]=="all")
        self.take("sender-main","X","sender-stats/main",accept=lambda z:
            (z["stratum"]=="all" and (z["kind"] in ("a","k","v","kv") or z["contrast"]=="O.V-N"))
            or (z["contrast"]=="O.V-N" and z["term"]=="E" and z["metric"] in ("F","W","yes")))
        self.take("sender-product","X","sender-stats/product",accept=lambda z:z["term"]=="E"
            and z["contrast"]=="O.V-N" and z["kind"]=="kv" and z["metric"] in ("F","W","yes"))
        cols="pair_id product camera batch bin code model anchor support peer"
        fields=" ".join(f"kv_{g}_O{a}_{k}" for g in "tp" for a in "VN" for k in ("m","yes","invalid"))
        effects=" ".join(f"{a}_E_O.V-N_{k}" for a in ("k","v","kv") for k in ("W","F","yes"))
        self.take("sender-examples","X","sender-stats/examples",keep=cols+" "+fields+" "+effects)

    def response(self):
        for k in ("main","overlap","association","orientation","decision"):
            self.take("response-"+k,"X","response/"+k)
        self.take("response-product","X","response/product",
                  accept=lambda z:z["metric"] in ("delta","W","T","P","E_D","E_rank"))
        self.take("response-examples","X","response/cases",accept=lambda z:z["tap"]=="z",
                  keep="pair_id product camera bin code model support Zv Zn delta win E_D E_rank E_yes")

    def response_cross(self):
        for k in ("corr","stage","signs","decision"):
            self.take("response-cross-"+k,"X","response-cross/"+k)

    def magnitude(self):
        for k in ("parsers","geometry"):
            self.take("magnitude-"+k,"X","magnitude/"+k)
        for k in ("geometry","dose_gate","decision","residual","transfer","counter"):
            self.take("magnitude-stats-"+k.replace("_","-"),"X","magnitude-stats/"+k)
        for k in ("answers","changes"):
            self.take("magnitude-"+k,"X","magnitude-stats/"+k,accept=lambda z:z["stratum"]=="all")
        keys = ("J","J_net","J-half","flat-half","flat-x","double-x","center_qwen_net")
        self.take("magnitude-main","X","magnitude-stats/main",
                  accept=lambda z:z["stratum"]=="all" or z["term"]=="E" and z["contrast"] in keys
                  and z["metric"] in ("rank","D","yes_sep"))
        self.take("magnitude-product","X","magnitude-stats/product",accept=lambda z:z["term"]=="E"
                  and z["contrast"] in keys and z["metric"] in ("rank","D"))
        self.take("magnitude-examples","X","magnitude-stats/examples",accept=lambda z:z["model"]=="ad"
                  and z["contrast"] in ("J","J_net"),
                  keep="pair_id product camera bin code model support contrast ad_sign qwen_sign T_rank P_rank E_rank E_D E_yes_sep")

    def write_replay(self):
        self.take("write-parsers","X","write/parsers")
        for k in ("decision","dominance","increment"):
            self.take("write-"+k,"X","write-stats/"+k)
        for k in ("profile","zeros"):
            self.take("write-"+k,"X","write-profile/"+k)
        for k in ("answers","changes","patterns"):
            self.take("write-"+k,"X","write-stats/"+k,accept=lambda z:z["stratum"]=="all")
        keys = ("1111-0000","1100-0000","0011-0000","1100-0011","early","late","early-late",
                "phi8","phi16","phi24","phi32")
        self.take("write-main","X","write-stats/main",accept=lambda z:z["stratum"]=="all" or
                  z["contrast"] in keys and z["term"]=="E" and z["metric"] in ("rank","D","yes_sep"))
        self.take("write-product","X","write-stats/product",accept=lambda z:z["term"]=="E" and
                  z["contrast"] in keys and z["metric"] in ("rank","D"))
        self.take("write-examples","X","write-stats/examples",accept=lambda z:z["model"]=="ad" and
                  z["contrast"] in ("1100-0011","early-late"),
                  keep="pair_id product camera bin code model support contrast T_rank P_rank E_rank T_D P_D E_D E_yes_sep")

    def influence(self):
        for k in ("workers","physical"):
            self.take("influence-"+k,"X","influence/"+k)
        for k in ("main","corr","decision","cases"):
            self.take("influence-"+k,"X","influence-stats/"+k)
        self.take("influence-product","X","influence-stats/product",accept=lambda z:
                  z["metric"] in ("W","hit1","ad_delta","ad_E_D","qwen_E_D") and
                  z["arm"] in ("kv.match.all","joint.kv.match.all","g16.match.all","v_l2.match.all"))

    def axis(self):
        for k in ("parsers","geometry"):
            self.take("axis-"+k,"X","normal-axis/"+k)
        for k in ("decision","model_diff"):
            self.take("axis-"+k.replace("_","-"),"X","normal-axis-stats/"+k)
        for k in ("answers","changes"):
            self.take("axis-"+k,"X","normal-axis-stats/"+k,accept=lambda z:z["stratum"]=="all")
        self.take("axis-main","X","normal-axis-stats/main",accept=lambda z:
            z["stratum"]=="all" or (z["term"]=="E" and z["contrast"] in ("H_a","H_o","ap-r","a","o")
            and z["metric"] in ("N_m","D","rank","yes_sep","N_yes","cos_gap")))
        self.take("axis-product","X","normal-axis-stats/product",accept=lambda z:
            z["term"]=="E" and z["contrast"] in ("H_a","H_o","ap-r","a","o"))
        self.take("axis-examples","X","normal-axis-stats/examples",accept=lambda z:
            z["model"]=="ad" and z["contrast"] in ("H_a","ap-r") and
            (float(z["E_rank"]) or float(z["T_N_yes"])))
        self.take("axis-natural","X","normal-axis-stats/natural_examples",accept=lambda z:z["contrast"]=="a")

    def competition(self):
        for k in ("main","products","geometry","workers"):
            self.take("compete-"+k,"X","compete/"+k)
        for k in ("decision","arms","answers","contrasts","changes","thresholds"):
            self.take("compete-"+k,"X","compete-stats/"+k)
        for k in ("strata","flips"):
            self.take("compete-"+k,"X","compete-stats/"+k,accept=lambda z:z["arm"]=="y" and z["reference"]=="a")

    def periphery(self):
        for k in ("workers","parsers"):
            self.take("periphery-"+k,"X","periphery/"+k)
        for k in ("decision","permutation","changes"):
            self.take("periphery-"+k,"X","periphery-stats/"+k)
        self.take("periphery-main","X","periphery-stats/main",accept=lambda z:z["stratum"]=="all" or
                (z["term"] in ("T","E") and z["metric"] in ("W","F","V_m","V_correct","N_correct")))
        self.take("periphery-product","X","periphery-stats/product",accept=lambda z:
                z["term"]=="E" and z["metric"] in ("W","F","V_correct","N_correct"))
        self.take("periphery-pairs","X","periphery-stats/pairs",accept=lambda z:z["term"]=="E")

    def codrift(self):
        for k in ("main","corr","decision","cases","leaders"):
            self.take("codrift-"+k,"X","codrift/"+k)
        self.take("codrift-product","X","codrift/product",accept=lambda z:z["metric"] in
                  ("W","hit1","ad_E_D","ad_delta","qwen_E_D") and z["arm"]=="s.all")

    def calibration(self):
        self.take("calibration-main","X","recipient-calibration/main",
                  accept=lambda z:z["rule"] in ("score","raw","common10","common5","endpoint10","endpoint5",
                                                 "raw-common10","raw-endpoint10"))
        self.take("calibration-changes","X","recipient-calibration/changes")
        self.take("calibration-product","X","recipient-calibration/product",
                  accept=lambda z:z["contrast"]=="b-r" and z["term"]=="T" and z["model"]!="ad-qwen" and
                  ((z["rule"]=="endpoint10" and z["metric"] in ("sep","hit","fp")) or
                   (z["rule"]=="score" and z["metric"]=="camera_auc")))

    def cast(self):
        self.take("cast-geometry","X","cast/geometry")
        for k in ("decision","changes"):
            self.take("cast-"+k,"X","cast-stats/"+k)
        self.take("cast-main","X","cast-stats/main",accept=lambda z:
                  z["stratum"]=="all" or (z["contrast"]=="O" and z["metric"] in ("W","F","yes")))
        self.take("cast-product","X","cast-stats/product",accept=lambda z:
                  z["contrast"]=="O" and z["term"] in ("T","E") and z["metric"] in ("W","F"))
        self.take("cast-examples","X","cast-stats/examples",accept=lambda z:z["receiver"]=="O")

    def steer(self):
        self.take("steer-geometry","X","steer/geometry")
        for k in ("decision","arms","answers","changes","interaction","contrasts"):
            self.take("steer-"+k,"X","steer-stats/"+k)
        self.take("steer-strata","X","steer-stats/strata",accept=lambda z:z["axis"] in ("product","batch","bin") and
                  z["metric"] in ("hit10","fp10","V_binary","N_yes","V_type","V_location","V_joint","N_joint","rank"))
        self.take("steer-flips","X","steer-stats/flips",accept=lambda z:z["reference"]=="a" and
                  any(z[k] not in ("","0") for k in ("hit10","fp10","V_binary","N_yes")),
                  keep="pair_id product camera bin code support arm V_binary N_yes rank V_joint N_joint hit10 fp10")

    def axis_common(self):
        self.take("axis-joint","X","normal-axis/joint")

    def marginal(self):
        self.take("marginal-geometry","X","marginal/geometry")
        for k in ("decision","answers","changes"):
            self.take("marginal-"+k,"X","marginal-stats/"+k)
        self.take("marginal-main","X","marginal-stats/main",accept=lambda z:
            z["stratum"]=="all" or (z["term"]=="E" and z["contrast"] in ("a","i","s","a-i","a-s")
            and z["metric"] in ("rank","D","V_m","N_m","yes_sep")))
        self.take("marginal-product","X","marginal-stats/product",accept=lambda z:
            z["term"]=="E" and z["contrast"] in ("a-i","a-s") and z["metric"] in ("D","rank"))
        self.take("marginal-examples","X","marginal-stats/examples",accept=lambda z:
                  z["model"]=="ad" and (float(z["a_i_rank"])!=0 or float(z["a_s_rank"])!=0 or
                  float(z["a_i_yes_sep"])!=0 or float(z["a_s_yes_sep"])!=0))

    def hidden(self):
        for k in ("switch","repeat","decision","examples"):
            self.take("hidden-"+k,"X","hidden-window/"+k)
        self.take("hidden-main","X","hidden-window/main",accept=lambda z:
            z["stratum"]=="all" or (z["contrast"] in ("same","over_r","I","Q","B","I-number")
                and z["metric"] in ("H","V","N") and z["reader"] in ("x","g16","g24","L")))
        self.take("hidden-product","X","hidden-window/product",accept=lambda z:
            z["contrast"]=="same" and z["reader"] in ("x","g16","g24"))

    def two_gate(self):
        for k in ("decision","repeat","changes","main","product","examples"):
            self.take("two-gate-"+k,"X","two-gate/"+k)

    def distinct(self):
        for k in ("main","changes","decision","overlap","geometry","product"):
            self.take("distinct-"+k,"X","distinct-stats/"+k)
        self.take("distinct-examples","X","distinct-stats/examples",accept=lambda z:
            any(z["hit_unique"]!=z["hit_"+k] for k in ("h16","shuffle","g16","g24","M7")))

    def maps(self):
        ids = {}
        for z in self.read("X","hidden-window/examples.csv"):
            key = z["pair_id"]
            assert ids.setdefault(key,z["anchor"])==z["anchor"]
        assert len(ids)==351
        meta = json.loads(self.file("X","isolate-input/audit.json").read_bytes())
        lines = self.file("X","isolate-input/inputs.jsonl",meta["sha"]["inputs.jsonl"])
        windows = {}
        with lines.open("rb") as f:
            for z in map(json.loads,f):
                key = z["pair_id"]
                if ids.get(key)!=z["support"]:
                    continue
                t,p = z["truth"],z["placebo"]
                u = [j for j in range(576) if j//96*6+j%24//4 not in t+p]
                assert key not in windows and z["eligible"] and sorted(z["readable"])==u
                windows[key] = dict(pair_id=key,anchor=z["support"],truth=" ".join(map(str,t)),placebo=" ".join(map(str,p)))
        assert ids.keys()==windows.keys()
        self.write("x-hidden-windows",[windows[i] for i in sorted(ids)])
        self.take("hidden-cells","X","distinct/cases",accept=lambda z:
                    z["pair_id"] in ids and z["arm"] in ("g16","g24"),
                  keep="pair_id support role arm cells win hits area")
def table_runs(name,record):
    """Runs represented by a compact table. A direct source is more precise than its label."""
    if name in ("cost","waves","populations","products","products-audit"):
        return "RXYW"
    if record.get("source"):
        return record["source"].split("/")[0]
    if name[:2] in ("x-","y-","w-","r-"):
        return name[0].upper()
    if name=="paired" or name.startswith(("photometry-","outside-","straddle-","days-","candidate-folds")):
        return "XYW"
    if name.startswith(("corners","carrier-","surround-")):
        return "Y"
    if name.startswith(("latency-","candidate-examples")):
        return "W"
    if name.startswith(("ad","readers","kv","textkv","few","slot","label-","ordinal","field-",
                        "crop-","regrid-","bypass-")):
        return "X"
    raise ValueError(f"missing run association for {name}")



STUDIES = {
    "sender": "sender-stats",
    "pad": "pad-stats",
    "entry": "entry",
    "offer": "offer-stats",
    "visual_time": "visual-cost",
    "magnitude": "magnitude-stats",
    "write_replay": "write-profile",
    "axis": "normal-axis-stats",
    "competition": "compete-stats",
    "periphery": "periphery-stats",
    "cast": "cast-stats",
    "steer": "steer-stats",
    "marginal": "marginal-stats",
    "terminal": "terminal-stats",
    "account": "account"
}


def destination(key):
    return "W" if key in ("pad","entry","offer","visual_time") else "R" if key=="account" else "X"


def assemble(roots,dest,defer=()):
    assert set(defer)<=set(STUDIES) and len(defer)==len(set(defer))
    k=Bundle(roots,dest)
    cases=k.first()
    k.label_examples()
    k.type_evidence()
    k.interventions()
    k.y(cases)
    k.w(cases)
    k.intervals(cases)
    k.additions()
    for tag in ("Y","W"):
        k.exit_stats(tag)
        k.cascade(tag)
        k.guard(tag)
        k.one_call(tag)
    k.surround()
    k.carrier()
    k.text_reader()
    for tag in ("Y","W"):
        k.exit76(tag)
        k.switches(tag)
    k.hot("W")
    k.field()
    k.crop()
    k.wordswap()
    k.region()
    k.candidate()
    k.triage()
    k.populations()
    k.products()
    k.intercell()
    k.natural()
    k.gain()
    k.corner()
    if "entry" not in defer:
        k.entry()
    k.crop_counts()
    for tag in "XY":
        k.padded(tag)
    if "pad" not in defer:
        k.padded("W")
    if "visual_time" not in defer:
        k.visual_time()
    k.regrid()
    k.cycles()
    k.ownership()
    k.mlp()
    k.bypass()
    k.registration()
    k.subspace()
    k.charge()
    k.isolation()
    k.shared()
    k.gram()
    k.axes()
    k.compact("X")
    k.compact("X","pairgrid")
    if "terminal" not in defer:
        k.terminal()
    k.restore()
    k.recipient()
    k.paths()
    if "sender" not in defer:
        k.sender()
    if "offer" not in defer:
        k.offer()
    k.response()
    k.response_cross()
    if "magnitude" not in defer:
        k.magnitude()
    if "write_replay" not in defer:
        k.write_replay()
    k.influence()
    if "axis" not in defer:
        k.axis()
    if "competition" not in defer:
        k.competition()
    if "periphery" not in defer:
        k.periphery()
    k.codrift()
    k.calibration()
    if "cast" not in defer:
        k.cast()
    if "steer" not in defer:
        k.steer()
    if "axis" not in defer:
        k.axis_common()
    if "marginal" not in defer:
        k.marginal()
    k.hidden()
    k.two_gate()
    k.distinct()
    k.maps()
    if "account" not in defer:
        k.account()
    for key,record in k.written.items():
        record["runs"]=table_runs(key,record)
    from .inc_compare import build
    from .inc_hidden_page import build as windows
    (dest/"windows.html").write_bytes(windows(dest).encode("utf-8"))
    (dest/"compare.html").write_bytes(build(dest).encode("utf-8"))
    write_json(dest/"manifest.json",dict(windows=digest(dest/"windows.html"),compare=digest(dest/"compare.html"),schema="increment/v1",script=digest(__file__),
               roots={k:str(v) for k,v in roots.items()},outputs=k.written,inputs=k.sources,deferred=sorted(defer)))
    return len(k.written),len(k.sources)


def verify(path):
    from tempfile import TemporaryDirectory

    meta=json.loads((path/"manifest.json").read_bytes())
    assert digest(path/"windows.html")==meta["windows"]
    assert digest(path/"compare.html")==meta["compare"]
    assert meta["schema"]=="increment/v1"
    assert meta["script"]==digest(__file__)
    roots={tag:Path(meta["roots"][tag]) for tag in "RXYW"}
    assert {p.stem for p in path.glob("*.csv")}==set(meta["outputs"])
    for k,v in meta["outputs"].items():
        assert digest(path/(k+".csv"))==v["sha256"],k
    with TemporaryDirectory() as tmp:
        other=Path(tmp)/"checks"
        n,m=assemble(roots,other,meta['deferred'])
        assert (other/"manifest.json").read_bytes()==(path/"manifest.json").read_bytes()
    return n,m


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    g=p.add_mutually_exclusive_group(required=True)
    g.add_argument("--verify",type=Path)
    g.add_argument("--runs",nargs=4,metavar=("R","X","Y","W"),type=Path)
    p.add_argument("--out",type=Path)
    p.add_argument("--defer",nargs="+",choices=tuple(STUDIES),default=())
    args=p.parse_args()
    if args.verify:
        assert not args.out and not args.defer
        n,m=verify(args.verify)
    else:
        assert args.out
        n,m=assemble(dict(zip("RXYW",[p.resolve() for p in args.runs],strict=True)),args.out,args.defer)
    print(f"{n} compact tables, {m} source fingerprints")
