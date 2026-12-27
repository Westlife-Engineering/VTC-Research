"""OM00a. Add two inner line positions after checking outer-line imbalance, before model access."""
from common import save
from gauge.panel import BAND,LINES,locate,explore
from scorecard import parents,table

ALL = (25,40,50,60,75)


def targets(v):
    lo,hi = v["lo"],v["hi"]
    a = [0 if hi<=t/100-BAND else 1 if lo>=t/100+BAND else -1 for t in ALL]
    assert a[::2]==v["sides"]
    return a


def main():
    ids = parents()
    data = locate(ids[0])
    for j,k in ((0,4),(1,3)):
        rows = [{**d,"sides":[targets(d)[t] for t in (j,2,k)]} for d in data]
        a,b = explore(rows)
        for r in a:
            r["line"] = [ALL[j],50,ALL[k]][LINES.index(r["line"])]
        for name,out in (("scope",a),("types",b)):
            table(name+str(ALL[j])+".csv",out)
    save("summary.json",dict(inputs=ids,n=len(data),lines=ALL,exclusion=BAND))


if __name__=="__main__":
    main()
