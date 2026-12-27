"""RF00. Freeze 3B notes before looking at the listener. Pair opposite defects within product."""
import json
from common import OUT,expired,parent_file,read_jsonl,save,sha
from handbook.panel import CHAPTERS,TITLES,retrieve
from multitask.release import load,BOX,geometry
from scorecard import parents,read,table

SIDE=672
TILE=SIDE//2
MODES=("own.F","own.M","peer.F","peer.M","name","side")


def questions(scene,reverse,locate=True):
    refs={}
    for i,item in enumerate(scene["items"]):
        for key in MODES:
            panel=("left","right")[i^reverse]
            clause=("Target the "+panel+" photograph." if key=="side"
                else 'The inspection note for the target defect reads "' + item["notes"][key]+'".')
            text=(f"Two photographs of the same kind of {scene['category']} are shown side by side. "
                "There is one defective product in each photograph. "+clause+
                f" Locate that defect on the combined {SIDE} by {SIDE} pixel image. "
                "Draw one tight box around the target defect only. "
                'Return a JSON array containing exactly one object with the following format: '
                '[{"bbox_2d": [x1, y1, x2, y2], "label": "defect"}]. '
                f"Use integer pixel boundaries from 0 to {SIDE}. The origin is at the top left, "
                "x increases to the right and y increases downwards. Give the top left corner first "
                "and the bottom right corner second, with x1 < x2 and y1 < y2. "
                "A single JSON code block is allowed. Do not add any other text.")
            if not locate:
                text=text.split(" Locate that defect on the combined ")[0]+(
                    " Which photograph shows the target defect? "
                    "Answer L for the left photograph or R for the right photograph. Return one letter only.")
            refs[key+str(i)]=text
    return refs


def which(scene,reverse):
    return questions(scene,reverse,locate=False)


def joint(scene,reverse):
    # The two phrases have no information about the left-right placement.
    # Their order is changed separately, including when the two phrases coincide.
    out={}
    for mode in MODES:
        if mode=="side":
            continue
        notes=[d["notes"][mode] for d in scene["items"]]
        for i in (0,1):
            out[mode+str(i)]=(
                f"Two photographs of the same kind of {scene['category']} are shown side by side. "
                "There is one defective product in each photograph. "
                "Two inspection notes describe the two defects, one note for each photograph. "
                f'First note: "{notes[i]}". Second note: "{notes[1-i]}". '
                "Match both notes to the photographs. Which photograph matches the first note? "
                "Answer L for the left photograph or R for the right photograph. Return one letter only.")
    return out


def freeze(ids):
    uid=ids[0]
    imgs,labels,_=retrieve(uid)
    truth=load("mmad_bbox.json",BOX)
    lookup,records={},{}
    for f in ids[1:3]:
        info=read(f)
        assert info["inputs"][0]==uid
        assert read(f,"config.json")["model"]=="Qwen/Qwen2.5-VL-3B-Instruct@66285546d2b821cf421d4f5eb2576359d3770cd3"
        for x in read_jsonl(parent_file(f,"notes.jsonl")):
            assert x["ticket"] not in records
            records[x["ticket"]]=(x,info["phase"])
    for q,t in zip(imgs,labels,strict=True):
        assert q["ticket"]==t["ticket"] and q["sha256"]==t["digest"]
        x,split=records[t["ticket"]]
        assert split==q["split"] and x["digest"]==t["digest"]
        box=truth[t["uid"]]
        assert geometry(box)[0]==t["boxes"]
        gt=[[a/box["width"],b/box["height"],c/box["width"],d/box["height"]] for a,b,c,d in box["gt_boxes"]]
        notes={}
        for letter,key in (("F","full"),("M","mean")):
            s=x["arms"][key]
            assert s["stop"]=="eos" and s["slots"]==(196 if key=="full" else 49)
            notes[letter]=s["raw"].strip()
            assert notes[letter] and "<|" not in notes[letter]
        lookup[q["category"],t["rep"],t["kind"]]=dict(ticket=q["ticket"],image=q["image"],sha256=q["sha256"],
              boxes=gt,title=TITLES[t["defect"]],phrases=notes)
    assert len(records)==len(lookup)==96
    jobs=[]
    for j in range(6):
        expired()
        peer=j^1
        for c in CHAPTERS:
            items=[]
            for k in range(2):
                row=lookup[c,j,k]
                other=lookup[c,peer,k]
                assert row["sha256"]!=other["sha256"] and row["title"]==other["title"]
                notes={"own."+z:row["phrases"][z] for z in ("F","M")}
                notes.update({"peer."+z:other["phrases"][z] for z in ("F","M")})
                notes["name"]=row["title"]
                items.append(dict(row,other=other["ticket"],notes=notes))
            d=dict(category=c,rep=j,part="pilot" if j<2 else "rest",items=items,
                   uid=sha(json.dumps([r["ticket"] for r in items]).encode()))
            a,b=questions(d,0),questions(d,1)
            assert set(a.values())==set(b.values())
            jobs.append(d)
    return jobs


def restore(uid,part):
    meta=read(uid)
    path=parent_file(uid,"referrals.jsonl")
    assert meta["side"]==SIDE and meta["modes"]==list(MODES) and sha(path.read_bytes())==meta["digest"]
    rows=read_jsonl(path)
    assert len(rows)==48 and len(set(x["uid"] for x in rows))==48
    return [x for x in rows if x["part"]==part]


def main():
    ids=parents()
    jobs=freeze(ids)
    path=OUT/"referrals.jsonl"
    with path.open("x") as f:
        for d in jobs:
            print(json.dumps(d,allow_nan=False,separators=(",",":")),file=f)
    counts=[]
    for split in ("pilot","rest"):
        sub=[d for d in jobs if d["part"]==split]
        for mode in MODES:
            qs=[questions(d,0) for d in sub]
            counts.append(dict(part=split,source=mode,scenes=len(sub),
              same=sum(r[mode+"0"]==r[mode+"1"] for r in qs),
              targets=len(sub)*2,single=sum(len(r["boxes"])==1 for d in sub for r in d["items"]),
              prompts=sum(len(set(q.values())) for q in qs)))
    table("scope.csv",counts)
    save("summary.json",dict(inputs=ids,n=len(jobs),side=SIDE,modes=MODES,digest=sha(path.read_bytes())))


if __name__=="__main__":
    main()
