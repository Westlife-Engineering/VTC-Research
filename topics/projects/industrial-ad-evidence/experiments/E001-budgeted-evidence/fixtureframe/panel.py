"""RH00. Use the existing OF00 72 images and the same whole-box axis."""
from collections import Counter
from itertools import product

from amend.panel import queries, select
from common import save, read_jsonl, parent_file
from multitask.release import BOX, load
from scorecard import parents, read, table

SOURCE = "20261227T095124Z-gpu39-8c3266eb23d94541b8f2c829a9f62ace"
DIR = ("top","right","bottom","left")  # clockwise in the displayed image
HALF = {"x":(3,1),"y":(0,2)}
TASKS = ("implicit","mapped")


def options(axis,rotation,reverse):
    """The printed fixture alternatives stay fixed for opposite rotations."""
    axis2 = axis if rotation % 2 == 0 else ("y" if axis=="x" else "x")
    return HALF[axis2][::-1] if reverse else HALF[axis2]


def answer(d,axis,rotation,reverse):
    assert d in HALF[axis]
    return options(axis,rotation,reverse).index((d-rotation)%4)


def ask(axis,task,rotation,reverse,given=None):
    assert task in ("screen",*TASKS)
    choices = options(axis,rotation,reverse)
    pre = "An industrial inspection photo shows one defect. "
    if given is not None:
        assert given in HALF[axis] and task!="screen"
        pre += f"The defect is in the {DIR[given]} half of the image. "
    if task=="screen":
        assert rotation==0
        pre += "Which half of the image contains the defect?"
        items = [f"image {DIR[d]}" for d in choices]
    else:
        pre += (f"Use a fixture coordinate system centered at the image center. "
                f"Fixture top points to image {DIR[rotation]}. Fixture right is 90 degrees clockwise "
                "from fixture top. Which half of the fixture contains the defect?")
        items = [f"fixture {DIR[d]}" for d in choices]
        if task=="mapped":
            items = [t+f" (image {DIR[(d+rotation)%4]})" for d,t in zip(choices,items,strict=True)]
    return pre+f"\nA. {items[0]}\nB. {items[1]}\nReply with just the letter A or B."


def key(task,r,o):
    return f"{task}-{r}-{o}"


def prompts(axis,given=None):
    q = {key(task,r,o):ask(axis,task,r,o,given) for task,r,o in product(TASKS,range(4),range(2))}
    if given is None:
        q.update({key("screen",0,o):ask(axis,"screen",0,o) for o in range(2)})
    assert len(set(q.values()))==len(q)
    return q


def suite():
    return {f"{a}{d if d is not None else ''}":prompts(a,d) for a in HALF for d in (None,*HALF[a])}


def cohort():
    jobs = queries(SOURCE)
    data = select(read(SOURCE)["inputs"][0])
    assert data==read_jsonl(parent_file(SOURCE,"labels.jsonl"))
    boxes = load("mmad_bbox.json",BOX)
    labels = {}
    for row in data:
        b = boxes[row["uid"]]
        rect, = b["gt_boxes"]
        axis = row["axis"]
        j = "xy".index(axis)
        width = (b["width"],b["height"])[j]
        lo,hi = rect[j]/width,rect[j+2]/width
        assert 0<=lo<hi<=1 and (hi<=.48 if not row["where"] else lo>=.52)
        labels[row["ticket"]] = dict(axis=axis,d=HALF[axis][row["where"]],image=row["image"],
            category=row["category"],pair=f'{row["category"]}-{row["defect"]}-{row["order"]}')
    rows = [dict(ticket=r["ticket"],**labels[r["ticket"]]) for r in jobs]
    assert all(u["image"]==r["sha256"] and u["category"]==r["category"] for u,r in zip(rows,jobs,strict=True))
    assert len({u["image"] for u in rows})==len(rows)==72
    assert Counter(u["d"] for u in rows)=={d:18 for d in range(4)}
    for pair in {u["pair"] for u in rows}:
        a,b = [u for u in rows if u["pair"]==pair]
        assert (a["d"]-b["d"])%4==2 and a["axis"]==b["axis"]
    return rows


def main():
    assert parents()==[SOURCE]
    rows = cohort()
    save("panel.json",rows)
    save("prompts.json",suite())
    counts = []
    for category in sorted({u["category"] for u in rows}):
        g = [u for u in rows if u["category"]==category]
        for r in range(4):
            ds = Counter((u["d"]-r)%4 for u in g)
            assert len(g)==12 and sorted(ds.values())==[6,6]
            counts.append(dict(category=category,axis=g[0]["axis"],top_to=DIR[r],n=len(g),
                               **{name:ds[i] for i,name in enumerate(DIR)}))
    table("scope.csv",counts)
    save("summary.json",dict(inputs=parents(),n=len(rows),pairs=36,bbox=BOX,rotations=DIR,
        tasks=TASKS,orders=2,budgets=[196,49],strict="greedy exact A/B + EOS within 3 tokens",
        endpoint="same image, opposite rotations, both orders; same defect pair checkpoint"))


if __name__=="__main__":
    main()
