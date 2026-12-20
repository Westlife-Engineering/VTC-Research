"""Render the MMAD appendix from versioned aggregate CSVs. Uses only Python's standard library."""
from __future__ import annotations

import argparse
from collections import Counter
import csv
from decimal import Decimal
from math import isclose
from pathlib import Path
from statistics import mean

METHODS = {"uniform":"Uniform", "balanced":"Balanced", "norm":"Norm", "div":"DIV", "vs":"VisionSelector"}
EXTRA = {"vs_fast":"VS 去二分", "vs_mean":"VS 均值键"}
ARM = {"full":"Full"}
for method, title in {**METHODS, **EXTRA}.items():
    for k in (3, 8):
        ARM[f"{method}-{k}"] = title
for scale in ("0.5", "0.67", "0.8", "0.9", "1"):
    ARM["resize-"+scale] = "缩图 ×"+scale
MAIN = tuple(ARM)[1:11]
COLS = (("last","末位投影"), ("all","全投影"))
CODES = ("ad","dc","dl","dd","da","oc","oa")
ALL_CORRECT = "All Questions Correct"


def rows(root, file, **filters):
    with (root/file).open(encoding="utf-8", newline="") as f:
        return [r for r in csv.DictReader(f) if all(r[k] == v for k,v in filters.items())]


def index(items, *keys):
    by = {tuple(r[k] for k in keys): r for r in items}
    assert len(by) == len(items) and by
    return by


def close(lhs, rhs):
    assert isclose(float(lhs), float(rhs), rel_tol=2e-7, abs_tol=2e-6), (lhs,rhs)


def check_p95_change(candidate, full, difference):
    # estimates.csv_write rounds all three fields independently to nine significant digits.
    values = [Decimal(str(x)) for x in (candidate, full, difference)]
    assert all(x.is_finite() for x in values) and min(values[:2]) > 0
    rounding = sum(Decimal(5).scaleb(x.adjusted() - 9) for x in values if x)
    assert abs(values[0] - values[1] - values[2]) <= rounding, values


def table(header, body):
    def line(values):
        assert len(values) == len(header)
        return "| " + " | ".join(map(str,values)) + " |"
    return "\n".join([line(header), line(["---"]+["---:"]*(len(header)-1)), *map(line, body)])


def budget(arm):
    if arm == "full":
        return 576
    return 576//int(arm.rsplit("-",1)[1])


def interval(value, lo, hi):
    return f"{float(value):+.2f} [{float(lo):+.2f}, {float(hi):+.2f}]"


def change(row):
    return interval(row["delta_pp"], row["lo_pp"], row["hi_pp"])


def saving(row):
    # Reverse endpoints of the candidate / Full ratio when reporting percent saved.
    return interval(*(100*(1-float(row[k])) for k in ("ratio", "ratio_hi", "ratio_lo")))


def transition(row):
    back, lost, net = [int(row[k]) for k in ("wrong_to_right", "right_to_wrong", "net")]
    assert back-lost == net == int(row["cand_correct"])-int(row["ref_correct"])
    close(row["retained"], 1-lost/int(row["ref_correct"]))
    return f"{back} / {lost} / {net:+d}"


def quality(root):
    q = index(rows(root,"qa/quality.csv"),"projection","arm")
    joint = index(rows(root,"qa/joint.csv"),"projection","arm","endpoint")
    src = rows(root,"qa/sources.csv")
    diff = index(rows(root,"qa/contrasts.csv",ref="full",ref_projection="last",
                      projection="last"), "arm", "endpoint")
    assert set(q) == {(p,a) for p,_ in COLS for a in ("full", *MAIN)}
    yield "## 1　全量七任务与同图全对率"
    yield ("共 8,366 张待检图、39,670 题。异常判别在每源内平衡正常和异常两组，各任务四源等权。"
           "七项等权平均与按题直接计数的分母不同。同图全对要求该图原有问题全部答对，按图合并。"
           "定位与物体分析的共同图为零，两者联合正确率缺测。各分数以 % 计。")
    for p,title in COLS:
        block = []
        for a in ("full", *MAIN):
            r = q[p,a]
            answers = sum(int(r[k]) for k in ("correct","wrong","invalid","missing"))
            assert answers == int(r["questions"]) == 39670 and int(r["missing"]) == 0
            close(100*int(r["correct"])/answers,r["q_acc"])
            close(mean(float(r[k]) for k in CODES),r["mean"])
            own = [s for s in src if s["projection"]==p and s["arm"]==a]
            assert len({s["source"] for s in own}) == len(own) == 4
            for k in CODES:
                close(mean(float(s[k]) for s in own),r[k])
            allok = joint[p,a,ALL_CORRECT]
            assert int(allok["n"]) == 8366
            close(100*int(allok["both"])/8366, allok["pct"])
            empty = joint[p,a,"Defect Localization + Object Analysis"]
            assert int(empty["n"]) == 0 and not empty["pct"]
            block.append([ARM[a],budget(a),*(f"{float(r[k]):.2f}" for k in (*CODES,"mean")),
                          r["correct"],f"{float(allok['pct']):.2f}"])
        yield f"### {title}"
        yield table(["方法","K","异常判别","缺陷分类","定位","描述","分析","物体分类","物体分析",
                     "七项均分","答对题数","同图全对"],block)
    yield ("[质量](qa/quality.csv) · [分源](qa/sources.csv) · [品类](qa/categories.csv) · "
           "[同图交集](qa/joint.csv) · [投影差异](qa/readout.csv)")
    yield "## 2　末位投影相对 Full 的双向变化"
    yield ("三联数依次为错转对、对转错和净增。保留率以 Full 答对的题为分母。"
           "均分差和同图全对率差均以百分点计。按参考重抽这一列将复用同一正常参考的待检图一起重抽，"
           "给出七项均分差的敏感性区间。")
    block = []
    for a in MAIN:
        r, j = (diff[a,k] for k in ("Average",ALL_CORRECT))
        assert int(r["n"]) == 39670 and int(j["n"]) == 8366
        assert int(r["cand_correct"]) == int(q["last",a]["correct"])
        assert int(r["ref_correct"]) == int(q["last","full"]["correct"])
        close(float(q["last",a]["mean"])-float(q["last","full"]["mean"]), r["delta_pp"])
        block.append([ARM[a],budget(a),transition(r), f"{100*float(r['retained']):.2f}%",
                      change(r),f"[{float(r['by_ref_lo_pp']):+.2f}, {float(r['by_ref_hi_pp']):+.2f}]",
                      transition(j),change(j)])
    yield table(["方法","K","逐题变化","原对保留","七项均分差","按参考重抽","同图变化","同图全对率差"],block)
    yield ("[配对及多种参照](qa/contrasts.csv) · [选项间隔](qa/margins.csv) · "
           "[正常与异常回答 Yes 的变化](qa/alarm-shifts.csv)")


def public(root):
    walls = index(rows(root,"timing/timing.csv",dataset="public",fixed="0"), "projection","arm")
    paired = index(rows(root,"subset/paired-quality.csv"), "projection","arm")
    expect = {(p,a) for p,_ in COLS for a in tuple(ARM)[1:]}
    assert set(walls) == set(paired) == expect
    yield "## 3　相同问题上的耗时与答题"
    yield ("每行都取自己的同卡相邻 Full。152 图 736 题。答题差取正向轮的七项均分差，单位为百分点。"
           "计时用正反两轮，每侧 1,472 次。P50 两项为毫秒。节时为 100 ×（1 − 候选 P50 / Full P50），"
           "正值表示更快。P95 差为候选减 Full，负值表示尾延迟缩短。尾比上限为 P95 比值的 95% 区间上界。"
           "各档缩图保形对齐，K 为查询网格范围。缩图同时改变采样和视觉塔输入。")
    for p,title in COLS:
        block = []
        for a in tuple(ARM)[1:]:
            r, s = walls[p,a],paired[p,a]
            assert int(r["images"]) == 152 and int(r["requests_per_arm"]) == 1472
            assert int(s["n"]) == 736 and int(r["c_ref_n"]) == int(r["f_ref_n"]) == 576
            assert int(r["f_k_min"]) == int(r["f_k_max"]) == 576
            close(float(r["cand_p50"])/float(r["full_p50"]),r["ratio"])
            check_p95_change(r["cand_p95"], r["full_p95"], r["tail_ms"])
            close(float(s["c_mean"])-float(s["f_mean"]),s["delta_pp"])
            k0,k1 = int(r["c_k_min"]),int(r["c_k_max"])
            if not a.startswith("resize-"):
                assert k0 == k1 == budget(a)
            block.append([ARM[a],k0 if k0==k1 else f"{k0}–{k1}",change(s),f"{float(r['full_p50']):.1f}",
                          f"{float(r['cand_p50']):.1f}",saving(r), f"{float(r['tail_ms']):+.1f}",
                          f"{float(r['tail_hi']):.3f}"])
        yield f"### {title}"
        yield table(["方法","K","均分差","Full P50","候选 P50","节时 %","P95 差 ms","尾比上限"],block)
    yield ("[原始配置配对](subset/paired-quality.csv) · [正反轮与全量核对](subset/agreement.csv) · "
           "[耗时和长度](timing/timing.csv) · [分题型](timing/timing-by-task.csv) · [方向](timing/directions.csv)")
    yield "## 4　隐式因果预填充对照"
    yield ("仅末位投影。两套实现各用自己的 Full。首两列统计同一候选从显式到隐式时，"
           "首位置选项分数向量和完整生成 ID 串发生变化的题数。隐式均分差以隐式 Full 为基准。"
           "隐式路径额外校验掩码，包含一次标量同步。")
    alt = index(rows(root,"attention/timing.csv"),"arm")
    mask = index(rows(root,"attention/switches.csv"),"pair","comparison")
    check = index(rows(root,"attention/differences.csv",reference="explicit"),"pair","side")
    block = []
    for a in MAIN:
        r = check[a,a]
        assert int(r["n"]) == 736
        for k in ("delta_pp","lo_pp","hi_pp","joint_delta","joint_lo","joint_hi"):
            close(paired["last",a][k],mask[a,"explicit"][k])
        block.append([ARM[a],budget(a),r["option_logits"],r["generated_ids"],
                      change(mask[a,"implicit"]),saving(walls["last",a]),saving(alt[a,])])
    yield table(["方法","K","选项分数变化","生成变化","隐式均分差","显式节时 %","隐式节时 %"],block)
    yield ("[实现间差异](attention/differences.csv) · [答案转移](attention/switches.csv) · "
           "[隐式耗时](attention/timing.csv) · [内核检查](../CHECKS.md)")


def render(root):
    shards = rows(root,"qa/shards.csv")
    assert Counter(int(r["shard"]) for r in shards) == Counter(range(96))
    assert sum(int(r["generations"]) for r in shards)==872740
    intro = ("[E001 报告](../REPORT.md) · [评分约定](../SCORING.md) · [生成脚本](../ivt/report_tables.py)\n\n"
             "以下均为 gpu41 本地测量（`local-measurement`）。K 只数待检图在语言模型入口的视觉行。"
             "每张正常参考另有 576 行。除缩图外，待检图均为 672²、完整过塔，按原坐标保留视觉行。"
             "方括号是按图或指定簇配对分层重抽 2,000 次的逐项 95% 区间，未经多重比较校正。"
             "每道题独立生成。公开问答和计时不能替代实物精标验收。")
    return "\n\n".join(("# E001 · MMAD 结果明细", intro, *quality(root), *public(root)))+"\n"


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    text = render(args.root)
    with args.out.open("x",encoding="utf-8") as f:
        f.write(text)
