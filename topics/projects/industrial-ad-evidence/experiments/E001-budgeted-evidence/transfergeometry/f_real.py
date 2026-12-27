"""DINO38f Real-IAD only, fixed original bank and 784 endpoint."""
import csv
import numpy as np
from scorecard import read,parents
from common import save,parent_file
from contrast.score import P
from transfergeometry.policy import real,tables,summarize

def main():
    job=parents()[0]
    run=next(j for j in read(read(job)["source"])["source"] if read(j)["last"]==784 and "8x0" in read(j)["blocks"])
    ref={(v["product"],v["mode"],v["shape"]):v for v in csv.DictReader(parent_file(run,"by.csv").open())
         if v["block"]=="8x0" and v["budget"]=="2048"}
    rows=[]
    for p in P:
        data=real(job,p)
        for path,z in data.items():
            for d in summarize(z,2*np.sqrt(2048/(2*np.pi))):
                rows.append(dict(product=p,high=784,path=path,light="regular",**d))
                if path in ("first","mix") or d["rule"]!="far": continue
                mode={"high":"fixed","blend":"positive","rayTop":"mix"}.get(path,path)
                for shape,ix in (("circle","base"),("inverse","chosen")):
                    expect=ref[p,mode,shape]
                    measured=z[ix][z["alert"]].sum(0)
                    for j,k in ((0,"hit"),(1,"half"),(2,"cover"),(6,"ends_hit"),(7,"ends_half")):
                        assert abs(float(expect[k])-measured[j])<1e-10,(path,shape,p,k,expect[k],measured[j])
    count=tables(rows)
    save("summary.json",dict(source=job,prior=run,count=count,products=P,
        note="Only original eight, 784. First and mix pure geometry controls use dual alert. All routed and high controls regress to D29f5."))
if __name__=="__main__":
    main()
