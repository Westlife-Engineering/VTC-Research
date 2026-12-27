"""Hardware projection only. Never stratify on product or label."""
import csv
import numpy as np
from common import parent_file,save
from scorecard import parents,read


def main():
    menu=parents()[0]
    src=read(menu)["job"]
    keys=read(menu)["fixed"]
    assert len(keys)==10
    values={k:[] for k in keys}
    with parent_file(src,"all.csv").open() as f:
        rows=csv.reader(f)
        header=next(rows)
        arm,a,b=[header.index(k) for k in ("arm","forward","reverse")]
        for row in rows:
            if row[arm] in values:
                values[row[arm]].extend((float(row[a]),float(row[b])))
    assert all(len(v)==1012 and min(v)>0 for v in values.values())
    save("prices.json",{k:[float(np.mean(v)),float((np.array(v)>15.8).mean())] for k,v in values.items()})
    save("summary.json",dict(menu=menu,source=src,n=1012,arms=keys,uuid=read(menu)["uuid"],
         notes="One pooled price per arm, and fraction strictly over 15.8 ms. No product grouping."))


if __name__=="__main__":
    main()
