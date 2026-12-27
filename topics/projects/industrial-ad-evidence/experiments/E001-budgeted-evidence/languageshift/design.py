"""RK00. OQ's exposed queries only. No new manifest traversal, re-pairing or sampling."""
from collections import Counter
from itertools import product
from pathlib import Path

from common import parent_file, read_jsonl, save
from handbook.panel import CHAPTERS, TITLES
from scorecard import parents, read, table

OQ = "20261227T105010Z-gpu39-a1ed4a399ee2481e9b794966592a3ec0"
PRODUCT = dict(cable="电缆", grid="网格", hazelnut="榛子", pill="药片", screw="螺钉",
               transistor="晶体管", wood="木材", zipper="拉链")
ZH = dict(cut_inner_insulation="内绝缘层切口", missing_cable="缆芯缺失",
          broken="网格断裂", metal_contamination="金属污染", hole="孔洞", print="印记缺陷",
          color="颜色异常", faulty_imprint="压印异常", scratch_head="头部划痕",
          thread_side="侧面螺纹损伤", bent_lead="引脚弯曲", damaged_case="外壳损坏",
          liquid="液体污渍", scratch="划痕", broken_teeth="链齿破损", fabric_border="布边破损")
# Direct and paraphrased stems. Coded as wording / stem language / title language.
FORMS = tuple("".join(z) for z in product("12", "EZ", "EZ"))
KEYS = tuple(s+str(j) for s in FORMS for j in (0,1))
LIMIT = 8


def prompts(c):
    z = PRODUCT[c]
    stems = {
        "1E": (f"This {c} has a defect. Which of these two kinds of defect is present in the image?",
               "Reply with the option letter only."),
        "1Z": (f"图中的{z}有缺陷。下列两种缺陷中，图中出现的是哪一种？", "请只回复选项字母。"),
        "2E": (f"Inspect the image of this defective {c}. Choose the defect you see from the two options below.",
               "Give just the letter of your choice."),
        "2Z": (f"请检查这张有缺陷的{z}的图片。从下面两个选项中选出你看到的缺陷。", "只需给出所选项的字母。"),
    }
    out = {}
    for key in KEYS:
        lead, end = stems[key[:2]]
        names = TITLES if key[2]=="E" else ZH
        a, b = (names[k] for k in CHAPTERS[c])
        if key[-1]=="1":
            a,b = b,a
        out[key] = f"{lead}\nA. {a}.\nB. {b}.\n{end}"
    assert len(set(out.values()))==16
    return out


def panel():
    h = read(OQ)
    q = read_jsonl(parent_file(OQ,"queries.jsonl"))
    y = read_jsonl(parent_file(OQ,"labels.jsonl"))
    assert len(q)==len({x["ticket"] for x in q})==len({x["sha256"] for x in q})==96
    assert set(PRODUCT)==set(CHAPTERS) and set(TITLES)==set(ZH)
    assert len(set(ZH.values()))==16
    assert Counter((r["category"],r["kind"],r["rep"]) for r in y)==Counter(product(CHAPTERS,range(2),range(6)))
    for row,t in zip(q,y,strict=True):
        c = row["category"]
        assert row["ticket"]==t["ticket"] and row["sha256"]==t["digest"] and c==t["category"]
        assert CHAPTERS[c][t["kind"]]==t["defect"]==Path(row["image"]).parent.name
        assert row["split"]==("pilot" if t["rep"]<2 else "rest")
    words = {c:prompts(c) for c in CHAPTERS}
    for c in CHAPTERS:
        for j in "01":
            assert h["prompts"][c]["label"+j]==words[c]["1EE"+j]
    return q,y,words


def retrieve(uid):
    q,y,words = panel()
    h = read(uid)
    assert h["inputs"]==[OQ] and h["words"]==words and h["keys"]==list(KEYS) and h["cap"]==LIMIT
    return q,y,words


def main():
    assert parents()==[OQ]
    q,y,words = panel()
    table("terms.csv",[dict(product=c,zh=PRODUCT[c],defect=d,english=TITLES[d],chinese=ZH[d],
        source_phrasings=len({r["original"] for r in y if r["defect"]==d}))
        for c,pair in CHAPTERS.items() for d in pair])
    save("summary.json",dict(inputs=parents(),n=len(q),words=words,keys=KEYS,cap=LIMIT,
         primary="1EE to 1ZZ, product centered pair loss Pearson, labels shuffled within product x defect",
         control="stem-only, name-only, same-language paraphrase, omit hazelnut, aligned rep pairs",
         transfer="if pilot centered r > 0.3 and survives omission of hazelnut, check rest and consider 7B"))


if __name__=="__main__":
    main()
