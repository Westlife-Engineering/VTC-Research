"""PV00. Verify ancestry, templates and the target-to-source mapping before dispatch."""
from common import save,parent_file,sha
from queryfields.score import join
from amend.panel import SETS
from composefields.design import plan,WIDTHS,ARMS
from scorecard import parents,read,table


def main():
    ids = parents()
    assert read(ids[5])["inputs"]==ids[:5]
    h,labels,_,_ = join(ids)
    assert all(x["match"] and x["first"] for x in h["checks"])
    jobs = plan(labels,SETS)
    assert len(jobs)==72
    table("design.csv",jobs)
    save("summary.json",dict(inputs=ids,n=len(jobs),jobs=jobs,arms=ARMS,widths=WIDTHS,
        source=sha(parent_file(ids[4],"read.jsonl").read_bytes())))


if __name__=="__main__":
    main()
