"""DINO33g. Small audit tables. Banks are a sensitivity axis, not independent units."""
import csv
from collections import defaultdict
import numpy as np
from common import parent_file,save
from scorecard import parents,table,read
from validationcost.project import BLOCKS

def get(r,name):
    with parent_file(r,name+".csv").open() as f:
        return list(csv.DictReader(f))

def trimmed(name,rows,fields):
    def keep(v):
        try: return round(float(v),6)
        except ValueError: return v
    table(name+".csv",[{k:keep(r[k]) for k in fields.split()} for r in rows])

def main():
    b,c,d,e,f=parents()
    assert read(f)["prior"]==e and read(e)["quota"]==c and read(c)["prior"]==b and read(d)["inputs"]==b
    keys="micro fp tp joint half half512 cover calls macro_half macro_recall macro_fpr"
    sums=get(b,"summary")
    rr=("T","R16","R30","R30c","full","fullc")
    trimmed("original",[r for r in sums if r["block"] in ("8x0","32x0","32x1") and
        r["rule"] in rr and r["arm"]!="s280"],
        "block rule arm n r "+keys+" fpr5 half_q05 half_q95 fp_q05 fp_q95")
    pair=get(b,"pairs")
    trimmed("delta",[r for r in pair if r["rule"] in rr and r["a"]=="d784.wide" and
        (r["b"].startswith("s") or r["b"]=="d784.need")],
        "block rule a b both geo one half_avg half_q05 half_q95 half_plus half_minus micro_avg fp_avg macro_delta loo_min loo_max")
    recap=[]
    for rule in ("same16","same30","same30c","full","fullc"):
        for arm in ("s588","s784","d784.need","d784.wide","d784.mix","d784.positive","d588.wide"):
            rows=[r for r in sums if r["rule"]==rule and r["arm"]==arm]
            assert len(rows)==10
            for use in (8,32):
                current=[r for r in rows if r["block"].startswith(str(use)+"x")]
                recap.append(dict(rule=rule,arm=arm,support=use,blocks=len(current),
                    **{k:np.mean([float(r[k]) for r in current]) for k in keys.split()}))
    trimmed("budgets",recap,"rule arm support blocks "+keys)
    qa=get(c,"quota")
    trimmed("matched",[r for r in qa if r["rule"] in ("R16","R30","R30c","T") and
        (r["high"]=="784" or r["rule"]=="R30")],
        "block rule high base quota needed early extra extra_fp extra_tiny rr_tiny base_half score random reverse benefit macro macro_min5 score_half512 random_half512 score_cover random_cover q05 q95 plus")
    sh=get(e,"summary")
    trimmed("shape",[r for r in sh if r["rule"] in rr and r["shape"]=="inverse" and
        (r["rule"]=="R30" or r["block"] in ("8x0","32x0"))],
        "block rule arm micro fp calls hit half macro_half macro_cover all_half two_hit ends_hit ends_half")
    ct=get(e,"contrast")
    trimmed("paired",[r for r in ct if r["rule"] in rr and r["shape"]=="inverse" and
        r["a"] in ("d784.farWide","d784.guardWide","d588.farWide") and r["b"] in ("s588","s784","d784.mix","d588.mix")],
        "block rule a b both geo one avg q05 q95 plus minus macro min5 max5 better")
    trimmed("guard",[r for r in get(f,"guard") if r["rule"]=="R30" or r["block"]=="8x0"],
        "block rule high mode pool k obs random gain macro min5 max5 better ends ends_rr q05 q95 plus minus")
    trimmed("by",[r for r in get(f,"by") if r["rule"]=="R30" and r["high"]=="784" and r["mode"]!="guardAll"],
        "block mode product pool k obs random gain macro ends ends_rr")
    # Conditional comparisons only. Averages over banks after taking the within-bank contrasts.
    out=[]
    for high in (588,784):
        a=f"d{high}."
        for rule in rr:
            for span in (BLOCKS[:8],BLOCKS[8:]):
                lookup={(r["block"],r["arm"]):r for r in sums if r["rule"]==rule}
                for left,right,key in (("wide","need","half"),("mix","need","half"),("wide","mix","half"),
                                        ("wide","positive","half"),("wide","s784","macro_half"),("wide","s588","macro_half")):
                    v=[float(lookup[j,a+left][key])-float(lookup[j,right if right.startswith("s") else a+right][key]) for j in span]
                    out.append(dict(high=high,rule=rule,libraries=len(v),a=left,b=right,key=key,avg=np.mean(v),
                        low=min(v),top=max(v),better=sum(x>1e-10 for x in v)))
    trimmed("ranges",out,"high rule libraries a b key avg low top better")
    save("summary.json",dict(parents=parents(),description="Summaries of D33. Budgets average over banks after integrating R draws. Same rules use complementary 32 only."))
if __name__=="__main__":
    main()
