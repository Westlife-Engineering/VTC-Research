"""D44. Keep high-side matched losses and unmatched calibration shifts visible."""
from reference_tables import Export
from tables import project


def main(tag="D44"):
    n={"D44":9,"D72a":8}[tag]
    ex=Export(tag)
    s=ex.source(tag,"summary.json")
    assert s["paired_intervals"]==s["diagonals"]==n*12 and s["threshold_intervals"]==n*54
    if tag=="D72a":
        for name in ("effects.csv","flows.csv","products.csv"):
            def prior(t):
                return [r for r in ex.source(t,name) if r["candidate"]=="r27_zero"]
            before=prior("D44")
            assert before and before==prior(tag), name
    assert s["split"]=="A" and s["mechanism_only"] and not s["unidentified"]
    raw=ex.source(tag,"effects.csv")
    assert len(raw)==s["rows"]["effects"]
    cols="dataset candidate branch endpoint policy n products parent_calls actual_calls rescued lost shift_calls shift_repeated_lost shift_repeated_rescued centered_calls centered_repeated_lost centered_repeated_rescued".split()
    for kind in ("actual","shift","centered"):
        cols.extend(kind+"_"+k for k in ("point","lo","hi","valid"))
    ex.add("effects",(project(r,cols) for r in raw if r["scope"]=="all"))
    prods=ex.source(tag,"products.csv")
    assert len(prods)==s["rows"]["products"] and all(r["identified"]=="True" for r in prods)
    keep="dataset candidate product cal cal_target groups_target A_target target_changed_score target_changed_set parent_q95 actual_q95 cut_parent cut_actual cut_shift cut_centered".split()
    for kind in ("mu","excess","cut_delta","actual_minus_shift"):
        keep.extend(kind+"_"+k for k in ("point","lo","hi","valid"))
    ex.add("products",(project(r,keep) for r in prods))
    ex.end()


if __name__=="__main__":
    import sys
    main(*sys.argv[1:])
