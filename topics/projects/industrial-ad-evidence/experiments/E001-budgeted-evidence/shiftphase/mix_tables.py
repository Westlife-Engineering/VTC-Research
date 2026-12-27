"""Small exportable tables; the complete per-arm observations remain with the run."""
from scorecard import table

def brief(by,total,paired):
    slim=("mode","method","view","tiny","half","micro","fp","pure","m14","m14_half","gain","loss","shared_gain",
          "shared_loss","flip","pure_flip","alarm_flip","both_good","both_bad","both_clear","both_fp","both_miss",
          "rank_flip","score_net","cut_net","geometry_net","cut_sd")
    table("grouped.csv",[{k:v[k] for k in slim+("suppression_tiny","suppression_negative","overlap")} for v in total])
    table("products.csv",[{k:v[k] for k in ("product",)+slim} for v in by if v["view"] in ("zero","x7")])
    stats=[]
    for r in paired:
        if r["view"] not in ("zero","x7","x1") or r["method"].endswith("14"):
            continue
        fields=["mode","view","method","ref"]
        for name in ("half","micro","fp","pure","flip","both_good","both_bad","rank_half","rank_flip","region"):
            fields.extend((name,name+"_lo",name+"_hi"))
        stats.append({k:r[k] for k in fields})
    table("effects.csv",stats)
