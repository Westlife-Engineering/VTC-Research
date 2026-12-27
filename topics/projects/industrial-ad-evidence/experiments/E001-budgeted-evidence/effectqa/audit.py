"""PQ01. Separate stable failures from retained visual responses before interpreting the losses."""
from common import parent_file,read_jsonl,save
from effectqa.score import collect
from scorecard import parents,read,table


def main():
    ids = parents()
    assert read(ids[2])["inputs"]==ids[:2]
    jobs,h = collect(*ids[:2])
    cases = read_jsonl(parent_file(ids[1],"cases.jsonl"))
    rows = []
    for band in (0,.1):
        out = []
        for job,x in zip(jobs,cases,strict=True):
            for arm in ("full","mean"):
                for j,task in enumerate(("appearance","type","effect")):
                    z = [u["arms"][arm]["answers"][2*j:2*j+2] for u in x["cases"]]
                    gap = [[a["scores"][0]-a["scores"][1] for a in pair] for pair in z]
                    low = min(gap[0][0]-gap[1][0],gap[1][1]-gap[0][1])*.5
                    assert (low>0)==job[task,arm]["direction"]
                    job[task,arm]["above"] = low>band
            def retained(field):
                return all(job[field,k]["above"] for k in ("full","mean"))
            a,t = retained("appearance"),retained("type")
            full,mean = [job["effect",k]["above"] for k in ("full","mean")]
            out.append((a,t,full,mean,job["given_type","text"]["four"]))
        for scope in ("all","given_type_pass"):
            for a,t in ((1,1),(1,0),(0,1),(0,0)):
                g = [(f,m) for u,v,f,m,ok in out if (a,t)==(u,v) and (scope=="all" or ok)]
                rows.append(dict(scope=scope,min_gap=band,retain_appearance=a,retain_type=t,n=len(g),
                                 effect_full=sum(f for f,m in g),effect_mean=sum(m for f,m in g),
                                 loss=sum(f and not m for f,m in g),gain=sum(m and not f for f,m in g)))
    table("retained.csv",rows)
    save("summary.json",dict(inputs=ids,n=len(jobs)))


if __name__=="__main__":
    main()
