"""Structural first-check before running the remaining pairs. Uses no outcomes as gates."""
from common import parent_file,read_jsonl,save
from crossdensity.layout import ARMS,jobs
from scorecard import parents,read


def main():
    frozen,assets,mv,geo,layout,tests,run=parents()[:7]
    frozen_jobs=jobs(frozen)
    assert all(all(len(a["options"])==4 for a in d["views"]) for d,r in frozen_jobs)
    cfg=read(run)
    assert cfg["inputs"][:5]==parents()[:5] and cfg["part"]=="pilot" and cfg["n"]==16
    assert read(tests)["tests"] in (5,7) and cfg["tokens"]==read(mv)["tokens"]
    rows=read_jsonl(parent_file(run,"density.jsonl"))
    assert len(rows)==16 and all(q["uid"]==d["uid"] for q,d in zip(rows,
                           [d for d,r in frozen_jobs if d["pilot"]],strict=True))
    checks=[]
    for name in ARMS:
        cases=[y for x in rows for y in x["cases"]]
        a=[z for r in cases if r["audits"] for z in r["audits"][name]]
        assert len(a)==16
        checks.append(dict(arm=name,match=sum(z["top"] for z in a),max_pair=max(z["pair"] for z in a),
                           max_vocab=max(z["max"] for z in a),n=len(a),
                           valid=sum(i in cfg["tokens"][:4] for r in cases for i in r["arms"][name]["top"])))
    save("summary.json",dict(inputs=parents(),model="LLaVA7",checks=checks,n=len(rows),model_steps=64))


if __name__=="__main__":
    main()
