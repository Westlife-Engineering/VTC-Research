"""NQ03. Reuse the exact NQ02 action-word prompts, controls and pilot images."""
from common import parent_file,read_jsonl,save,sha
from locofields.data import queries,SAFE
from locofields.freeze import dump
from repairqa.control import SETTINGS,BRIDGE,questions
from repairqa.design import images
from repairqa.decide import STATES
from scorecard import read,parents

ROWS=tuple(i+len(BRIDGE) for i,(n,f,d,o) in enumerate(SETTINGS) if f=="word" and n!="absent")
CASES=tuple(SETTINGS[i-len(BRIDGE)] for i in ROWS)
PLAIN=("text","gap2","gap16","marks2","marks16")
VIS=("native","open","sealed","only_end","skip_end","sealed_all")
METHODS=("full","mean")


def prompts():
    return [questions()[i] for i in ROWS]


def select(panel):
    path=parent_file(panel,"review.jsonl")
    h=read(panel)
    assert sha(path.read_bytes())==h["review"]
    truth=read_jsonl(path)
    first={}
    for r,v in zip(truth,images(panel),strict=True):
        assert r["ticket"]==v["ticket"]
        first.setdefault((r["part"],r["delta"]),v)
    assert set(first)==set(STATES)
    return sorted(first.values(),key=lambda r:r["ticket"])


def readers(run):
    h=read(run)
    assert h["prompts"]==prompts() and len(h["prompts"])==8
    p=parent_file(run,"pilot.jsonl")
    assert sha(p.read_bytes())==h["digest"]
    rows=read_jsonl(p)
    assert len(rows)==9 and all(set(v)==set(SAFE) and v["category"]=="screw_bag" for v in rows)
    return rows[:8],rows[-1]


def main():
    ids=parents()
    panel,old=ids[:2]
    src=read(old)
    assert src["questions"]==questions() and src["inputs"][0]==panel
    assert len(set(prompts()))==len(ROWS)==len(CASES)==8
    rows=select(panel)
    frozen,audit=read(panel)["inputs"][:2]
    first=read(audit)["normal"][0]
    good,=[r for r in queries(frozen) if r["ticket"]==first]
    save("summary.json",dict(inputs=ids,rows=ROWS,prompts=prompts(),n=len(rows),good=first,
                             digest=dump("pilot",rows+[good])))


if __name__=="__main__":
    main()
