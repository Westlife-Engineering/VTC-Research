"""OQ00. Two possible handbook entries per product. Neither the query prompt nor its length depends on truth."""
import json
from pathlib import Path
import re

from amend.inventory import SEED,population
from amend.panel import SETS
from common import OUT,expired,parent_file,read_jsonl,save,sha
from multitask.panel import rgb
from multitask.release import BOX,load,manifest
from scorecard import parents,read,table

MANUAL = "51c6ff22916af905b8183ba15ea11a1934a773f5dc7b0010c4fb3c2917da43d4"
CHAPTERS = {
    "cable":("cut_inner_insulation","missing_cable"),
    "grid":("broken","metal_contamination"),
    "hazelnut":("hole","print"),
    "pill":("color","faulty_imprint"),
    "screw":("scratch_head","thread_side"),
    "transistor":("bent_lead","damaged_case"),
    "wood":("liquid","scratch"),
    "zipper":("broken_teeth","fabric_border"),
}
TITLES = {
    "cut_inner_insulation":"cut in the inner insulation","missing_cable":"missing cable core",
    "broken":"broken grid","metal_contamination":"metal contamination",
    "hole":"hole","print":"print defect","color":"color defect","faulty_imprint":"faulty imprint",
    "scratch_head":"scratch on the head","thread_side":"damage to the side threads",
    "bent_lead":"bent lead","damaged_case":"damaged case",
    "liquid":"liquid stain","scratch":"scratch","broken_teeth":"broken teeth","fabric_border":"damaged fabric edge"
}
COUNT = 6
PHASE = 2
FORMS = ("label","entry","linked","crossed","notes")


def entries():
    book = load("domain_knowledge.json",MANUAL)["MVTec"]
    assert set(CHAPTERS).isdisjoint(SETS) and len(TITLES)==16
    out = {}
    for c,defects in CHAPTERS.items():
        for t in defects:
            text = " ".join(book[c][t].split())
            intro,desc = text.split("Description: ",1)
            first = re.split(r"(?<=[.!?]) ",desc)[0]
            assert first[-1] in ".?!" and len(first)>30 and "\n" not in first
            out[t] = dict(name=TITLES[t],title=intro.strip(),sentence=first)
    assert len(out)==len({v["sentence"] for v in out.values()})==16
    return out


def questions(c,book):
    codes = CHAPTERS[c]
    lead = f"This {c} has a defect. Which of these two kinds of defect is present in the image?\n"
    suffix = "Reply with the option letter only."
    entries_ = [book[x]["sentence"] for x in codes]
    names = [TITLES[x] for x in codes]
    game = {}
    for form in FORMS:
        for j in (0,1):
            prefix = ""
            if form=="notes":
                order = sorted(entries_,key=lambda x:sha(x.encode()))
                prefix = "Field notes:\n"+"\n".join(order)+"\n"
            raw = prefix+lead
            for a,i in zip("AB",(j,1-j),strict=True):
                body = names[i]+"."
                if form=="entry":
                    body = entries_[i]
                elif form in ("linked","crossed"):
                    body += " "+entries_[i^int(form=="crossed")]
                raw += a+". "+body+"\n"
            game[form+str(j)] = raw+suffix
    assert len(set(game.values()))==2*len(FORMS)
    return game


def panel(inv):
    h = read(inv)
    assert h["seed"]==SEED and h["n"]==1226
    known = dict(mf={r["sha"] for r in read_jsonl(parent_file(h["inputs"][0],"panel.jsonl"))},
                 mu={d for r in read_jsonl(parent_file(h["inputs"][1],"pairs.jsonl")) for d in r["digests"]})
    candidates = read_jsonl(parent_file(inv,"candidates.jsonl"))
    rows = manifest()
    assert population(rows,load("mmad_bbox.json",BOX),known)==candidates
    by_key = {r["id"]:r for r in rows}
    items,labels = [],[]
    for c,pair in CHAPTERS.items():
        expired()
        for kind,t in enumerate(pair):
            choices = [u for u in candidates if u["category"]==c and u["type"]==t and not u["mf"] and not u["mu"]]
            assert len(choices)>=COUNT
            for j,x in enumerate(sorted(choices,key=lambda u:u["ticket"])[:COUNT]):
                r = by_key[x["id"]]
                assert r["sha256"]==x["digest"] and Path(r["id"]).parent.name==t
                items.append(dict(category=c,ticket=x["ticket"],image=r["image"],sha256=r["sha256"],
                                  split="pilot" if j<PHASE else "rest"))
                labels.append(dict(category=c,ticket=x["ticket"],kind=kind,rep=j,defect=t,uid=x["id"],
                       original=x["word"],boxes=x["boxes"],area=x["largest"],digest=x["digest"]))
    assert len(items)==len({t["sha256"] for t in items})==len(CHAPTERS)*COUNT*2
    return sorted(items,key=lambda t:t["ticket"]),sorted(labels,key=lambda t:t["ticket"])


def retrieve(uid):
    r = read(uid)
    assert r["manual"]==MANUAL and r["phase"]==PHASE and r["count"]==COUNT and r["forms"]==list(FORMS)
    book = entries()
    assert r["prompts"]=={c:questions(c,book) for c in CHAPTERS}
    a,b = panel(r["inputs"][0])
    for x,z in (("queries",a),("labels",b)):
        p = parent_file(uid,x+".jsonl")
        assert sha(p.read_bytes())==r[x] and read_jsonl(p)==z
    return a,b,r["prompts"]


def main():
    ids = parents()
    a,b = panel(ids[0])
    book = entries()
    hashes = {}
    for name,data in (("queries",a),("labels",b)):
        p = OUT/(name+".jsonl")
        with p.open("x") as f:
            for r in data:
                print(json.dumps(r,ensure_ascii=False,separators=(",",":"),allow_nan=False),file=f)
        hashes[name] = sha(p.read_bytes())
    for row in a:
        expired()
        assert min(rgb(row).size)>0
    out = []
    for c in CHAPTERS:
        for kind,t in enumerate(CHAPTERS[c]):
            group = [v for v in b if v["category"]==c and v["kind"]==kind]
            assert len(group)==COUNT
            out.append(dict(category=c,defect=t,n=len(group),pilot=sum(v["rep"]<PHASE for v in group),
                   names=len(set(v["original"] for v in group)),multi=sum(v["boxes"]>1 for v in group),
                   mean_largest=sum(v["area"] for v in group)/len(group),chars=len(book[t]["sentence"])))
    table("scope.csv",out)
    save("summary.json",dict(inputs=ids,n=len(a),manual=MANUAL,forms=FORMS,count=COUNT,phase=PHASE,
                  prompts={c:questions(c,book) for c in CHAPTERS},book=book,**hashes))


if __name__=="__main__":
    main()
