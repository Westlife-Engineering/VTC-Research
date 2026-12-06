"""Markdown table rows of the diagnostics report, generated from records/report-facts.json (CPU only).

Usage: diag_report_tables.py            -> prints every table (the report carries these lines verbatim)
       diag_report_tables.py --fill REPORT   -> rewrites the data rows of every marked table block
       diag_report_tables.py --resolve REPORT -> writes the final numbers into the report's 〔…〕 placeholders
       diag_report_tables.py --check REPORT  -> compares the report with the tables and the key sentences

Run diag_facts.py first (and the analyses it reads: diag_analysis.py, diag_decompose.py, diag_matrix.py).
"""

import decimal
import hashlib
import json
import re
import sys
from pathlib import Path

import diag_common as common

FACTS = common.RECORDS / "report-facts.json"
ARM = {"cdpruner": "CDPruner", "visionzip": "VisionZip"}
STRATUM = {"landscape": "横", "portrait": "竖", "square": "方"}
SCHEME = {"contiguous": "连续编号（原方法）", "gap": "间隔", "tail": "尾部", "spread": "散布", "uniform": "等距", "shuffle": "打乱", "true": "原位置",
          "rpme": "RPME（本机按论文公式重建）"}
# what changed from one entry version to the next (the first two versions left no file behind)
VERSION_NOTES = {
    "7fc2a38b": "第一轮最早的一次短跑所用版本；15:11 之前的短跑版本都在正式运行前被替换（§5.3 第 3、7 条）",
    "6e2213ed": "同上",
    "d3de0ac0": "同上（14:46–14:56 的 10 次短跑）",
    "728fe7c2": "15:32 的两次预短跑：CDPruner 四卡正式之后、VisionZip 与 ScienceQA 正式之前的修正，没有产出数据",
    "be55093f": "第一轮内部的多次修正（§5.3 第 3、7 条）",
    "5bbeb638": "第一轮最终版",
    "5f0739a7": "新增 `control` 模式、CDPruner 的 `rpme`、`clip` 模式、eager 切换与探针、记录里的注意力字段（没有保留前一版，无法逐行比对）",
    "b48f20b2": "只改一行：`clip` 的文本起点由 611 改为 612",
    "226ae9ed": "新增 `gap`、`tail` 两个模式；已有模式的语句没有变化（`visual` 的分支改写为等价形式）",
    "d6b7cead": "新增 `shuffle`、`spread` 两个模式与两个函数；文本起点的判断由 `name == \"clip\"` 改写为等价的 `after_image()`",
    "c43d3b2d": "新增 `uniform` 模式与一个函数；已有模式的语句没有变化",
    "c34c28c6": "新增 `anchors` 模式（一个函数、一个方法与若干分支）并改写模块说明；已有模式的语句没有变化"
                "（重放与干预的比较由 `== \"crop\"` 改写为等价的 `in (\"crop\", \"anchors\")`）",
}
SHAPE = {"landscape": "横图", "portrait": "竖图", "square": "方图"}
MODE_LABEL = {"sparse": "原位置（`sparse`）", "clip": "原位置（`clip`）", "control": "连续编号（原方法，重跑）",
              "rpme": "RPME", "gap": "间隔", "tail": "尾部", "shuffle": "打乱（`shuffle`）", "spread": "散布（`spread`）", "uniform": "等距（`uniform`）",
              "anchors": "锚点原特征（`anchors`，位置同原位置）"}
ANCHORS = "diag-refcoco-visionzip-anchors"
CODE_FILES = ("diag_entry.py", "diag_run.py", "diag_resume.py", "diag_accept_refcoco.py", "diag_accept_scienceqa.py")
UNIT = {
    "diag-refcoco-cdpruner": "CDPruner 原位置（第一轮）", "diag-refcoco-visionzip": "VisionZip RPME（第一轮，五次尝试合并）",
    "diag-refcoco-cdpruner-control": "R1 CDPruner 原方法重跑", "diag-refcoco-visionzip-control": "R2 VisionZip 原方法重跑",
    "diag-refcoco-cdpruner-rpme": "R3 CDPruner RPME", "diag-refcoco-visionzip-clip": "R4 VisionZip 原位置",
    "diag-refcoco-cdpruner-sparse-recheck": "C1 CDPruner 原位置复跑", "diag-refcoco-visionzip-rpme-recheck": "C2 VisionZip RPME 复跑",
    "diag-refcoco-cdpruner-gap": "T1 CDPruner 间隔", "diag-refcoco-cdpruner-tail": "T2 CDPruner 尾部",
    "diag-refcoco-visionzip-gap": "T1′ VisionZip 间隔", "diag-refcoco-visionzip-tail": "T2′ VisionZip 尾部",
    "diag-refcoco-cdpruner-shuffle": "D1 CDPruner 打乱", "diag-refcoco-visionzip-shuffle": "D1′ VisionZip 打乱",
    "diag-refcoco-cdpruner-spread": "D2 CDPruner 散布", "diag-refcoco-visionzip-spread": "D2′ VisionZip 散布",
    "diag-refcoco-cdpruner-uniform": "E1 CDPruner 等距", "diag-refcoco-visionzip-uniform": "E1′ VisionZip 等距",
    "diag-refcoco-visionzip-anchors": "A1 VisionZip 锚点原特征",
    "diag-refcoco-cdpruner-clip": "C4 CDPruner `clip`（已撤销，未进入正式运行）",
    "diag-refcoco-visionzip-sparse": "C5 VisionZip `sparse`（已撤销，正式运行约 2 分钟后终止）",
    "diag-scienceqa-vanilla-crop": "ScienceQA 裁剪（第一轮）", "diag-scienceqa-vanilla-pad": "S1 补边重跑",
    "diag-scienceqa-vanilla-pad-eager": "S3 补边 eager", "diag-scienceqa-vanilla-crop-eager": "S4 裁剪 eager",
    "diag-scienceqa-vanilla-crop-recheck": "C3 裁剪复跑", "diag-scienceqa-official": "S2 官方题面",
    "diag-scienceqa-official-eager": "S2′ 官方题面 eager", "diag-scienceqa-square-eager": "SQ 方图 eager",
}
INTERVENTION = {"cdpruner_sparse": "CDPruner 原位置", "visionzip_rpme": "VisionZip RPME"}
SIX = ("vanilla", "f144", "tokenpacker", "mqt", "visionzip", "cdpruner", "cdpruner_sparse", "visionzip_rpme")
SIX_NAME = ("Vanilla（576 token）", "Fourier F144", "TokenPacker", "MQT", "VisionZip（原方法）", "CDPruner（原方法）",
            "CDPruner 原位置", "VisionZip RPME")
LENGTH_NAME = {"vanilla": "Vanilla", "f144": "F144", "cdpruner": "CDPruner（原方法）", "cdpruner_sparse": "CDPruner 原位置",
               "visionzip": "VisionZip（原方法）", "visionzip_rpme": "VisionZip RPME"}
# the main table: the original methods as the earlier campaign ran them
MAIN_ARMS = ("vanilla", "f144", "mqt", "tokenpacker", "visionzip", "cdpruner")
MAIN_NAME = dict(vanilla="Vanilla", f144="Fourier F144", mqt="MQT-LLaVA", tokenpacker="TokenPacker",
                 visionzip="VisionZip（原版）", cdpruner="CDPruner（原版）")
MAIN_TOKENS = dict(vanilla="576", f144="144", mqt="144", tokenpacker="144", cdpruner="144（投影后的 576 个里按提示文本选 144）",
                   visionzip="144（120 个主导 token，含 CLS；加 24 个上下文 token）")
# (acceptance record, what a score of 1 is worth, decimals): OCRBench is a count of points out of 1,000
MAIN_BENCHMARKS = (("gqa", 100, 2), ("scienceqa", 100, 2), ("ocrbench", 1000, 0), ("docvqa", 100, 2))
# the head lines of the two tables written at the close of the round: the checker compares them too, because
# their wording is what tells a reader which split and which scoring each column uses


def head(cells):
    return [f"| {' | '.join(cells)} |", "|" + " --- |" * len(cells)]


TABLE_HEADS = {
    "main_table": head(("臂", "进入 LLM 的视觉 token", "GQA test-dev（12,578）", "ScienceQA-IMG test（2,017）", "OCRBench（1,000）",
                        "DocVQA val（5,349）", "RefCOCO 标准 UNC val（10,834 条）ACC@0.5", "平均 IoU", "冻结子集（955 条）ACC@0.5",
                        "平均 IoU")),
    "variants": head(("诊断", "臂", "相对参照只改什么", "参照 → 变体", "差值（pp，95% 区间）", "错转对 / 对转错")),
}
# the variants of this round, in the order the report lists them; what each one changed is written from the
# numbers the acceptance recorded for that unit
VARIANT_ORDER = ("true", "rpme", "gap", "tail", "shuffle", "spread", "uniform")


def load():
    return json.loads(FACTS.read_text())


def refcoco_paired(facts, unit):
    info = facts["refcoco"][unit]
    rows = [("全部", dict(info["overall"], images=info["overall"]["images"]))]
    rows += [(STRATUM[s], dict(v, images=info["strata"][s]["images"])) for s, v in info["strata"].items()]
    return [f"| {label} | {v['images']} | {v['expressions']} | {v['control_acc']:.2f}%（{v['control_correct']}） | "
            f"{v['intervention_acc']:.2f}%（{v['intervention_correct']}） | {v['acc_delta']:+.2f} | "
            f"{v['control_iou']:.2f} | {v['intervention_iou']:.2f} | {v['wrong_to_right']} | {v['right_to_wrong']} |"
            for label, v in rows]


def matrix(facts):
    """Token set x position scheme on the 955 expressions; Vanilla on the same expressions for reference."""
    m, out = facts["refcoco-position-matrix"], []
    vanilla = facts["diagnostics-analysis"]["refcoco"]["arms"]["vanilla"]["restored"]
    out.append(f"| Vanilla（未压缩，576 token，参照） | — | {vanilla['acc']:.2f}%（{vanilla['correct']}） | {vanilla['iou']:.2f} | — | — | — |")
    for arm in ("cdpruner", "visionzip"):
        for scheme in SCHEME:
            key = f"{arm} · {scheme}"
            c, s = m["cells"].get(key), m["strata"].get(key)
            if c is None:
                out.append(f"| {ARM[arm]} | {SCHEME[scheme]} | 未跑 | 未跑 | 未跑 | 未跑 | 未跑 |")
                continue
            strata = " / ".join(f"{STRATUM[k]} {s[k]['correct']}/{s[k]['expressions']}" for k in ("landscape", "portrait", "square"))
            v = next(x for x in m["contrasts"] if x["kind"] == f"{arm}: {scheme} vs vanilla")
            out.append(f"| {ARM[arm]} | {SCHEME[scheme]} | {c['acc']:.2f}%（{c['correct']}） | {c['iou']:.2f} | "
                       f"+{c['wrong_to_right']} / -{c['right_to_wrong']} | {v['delta_pp']:+.2f}（{v['delta_95'][0]:+.2f} 到 {v['delta_95'][1]:+.2f}） | {strata} |")
    return out


def contrasts(facts):
    out = []
    for c in facts["refcoco-position-matrix"]["contrasts"]:
        kind = c["kind"]
        if " anchors " in kind:  # the anchor-only control has its own table
            continue
        if kind.endswith("cdpruner vs visionzip"):
            label = f"CDPruner − VisionZip（同为 {SCHEME[kind.split(':')[0]]}）"
        elif kind.endswith(" vs vanilla"):
            arm, scheme = kind.split(": ")[1].split(" vs ")[0], kind.split(": ")[1].split(" vs ")[0]
            label = f"{ARM[kind.split(': ')[0]]} {SCHEME[kind.split(': ')[1].split(' vs ')[0]]} − Vanilla"
        else:
            arm, pair = kind.split(": ")
            first, second = pair.split(" vs ")
            label = f"{ARM[arm]}：{SCHEME[first]} − {SCHEME[second]}"
        out.append(f"| {label} | {c['delta_pp']:+.2f} | {c['delta_95'][0]:+.2f} 到 {c['delta_95'][1]:+.2f} | "
                   f"{c['b_minus_a_wrong_to_right']} / {c['b_minus_a_right_to_wrong']} |")
    return out


def identity(facts):
    m, out = facts["refcoco-position-matrix"], []
    for unit, label in (("diag-refcoco-cdpruner-control", "R1"), ("diag-refcoco-visionzip-control", "R2")):
        c = facts["refcoco"][unit]["same_session_control"]
        out.append(f"| {label} 原方法重跑对存档 | {c['identical']} / 955 | {len(c['changed'])} | {len(c['flips'])} |")
    for arm, scheme, label in (("cdpruner", "true", "C1"), ("visionzip", "rpme", "C2")):
        i = m["identity"].get(f"{arm} · {scheme}")
        if i is not None:
            out.append(f"| {label} {ARM[arm]} {SCHEME[scheme]}复跑对第一轮 | {i['same_answer']} / 955 | {len(i['changed'])} | "
                       f"{sum(c['first_hit'] != c['rerun_hit'] for c in i['changed'])} |")
    return out


def identity_scienceqa(facts):
    v = facts["scienceqa-protocol-variants"]
    s1 = facts["scienceqa"]["diag-scienceqa-vanilla-pad"]["identity"]
    s3 = facts["scienceqa"]["diag-scienceqa-vanilla-pad-eager"]["identity"]
    sq = facts["scienceqa"]["diag-scienceqa-square-eager"]
    pad_eager, crop_eager = v["vs_padding_sdpa"]["padding · eager"], v["vs_padding_sdpa"]["crop · eager"]
    crop_effect = v["attention_effect"]["crop"]
    s4_changed = (len(facts["scienceqa"]["diag-scienceqa-vanilla-crop-eager"]["identity"]["changed"])
                  - len(facts["scienceqa"]["diag-scienceqa-vanilla-crop"]["identity"]["changed"]))
    out = [f"| S1 补边重跑（SDPA）对存档 | {s1['same_answer_as_archive']:,} / {s1['rerun_documents']:,} | 1,401 | {len(s1['changed'])} |"]
    if v["identity"].get("crop_sdpa_recheck"):
        r = v["identity"]["crop_sdpa_recheck"]
        out.append(f"| C3 裁剪复跑（SDPA）对第一轮裁剪 | {r['same_answer']:,} / {r['documents']:,} | 1,370 | {len(r['changed'])} |")
    out.append(f"| S3 补边 eager 对存档 | {s3['same_answer_as_archive']:,} / {s3['rerun_documents']:,} | 1,401 {pad_eager['wrong_to_right']:+d} {pad_eager['right_to_wrong']:+d} | {len(s3['changed'])} |")
    out.append(f"| S4 裁剪 eager 对第一轮裁剪 | {v['identity']['crop_eager_vs_crop_sdpa']['same_answer']:,} / "
               f"{v['identity']['crop_eager_vs_crop_sdpa']['documents']:,} | 1,370 {crop_effect['wrong_to_right']:+d} {crop_effect['right_to_wrong']:+d} | {s4_changed} |")
    out.append(f"| SQ 方图 eager 对存档 | {sq['same_answer_as_archive']:,} / {sq['questions']:,} | 228 | {sq['changed']} |")
    return out


def six_arms(facts):
    arms = facts["diagnostics-analysis"]["refcoco"]["arms"]
    return [f"| {name} | {arms[key]['restored']['correct']} | {arms[key]['restored']['acc']:.2f}% | {arms[key]['restored']['iou']:.2f} | "
            f"{arms[key]['vs_vanilla_pp']:+.2f} | {arms[key]['vs_vanilla_95'][0]:+.2f} 到 {arms[key]['vs_vanilla_95'][1]:+.2f} |"
            for key, name in zip(SIX, SIX_NAME)]


def prompt_length(facts):
    halves = facts["diagnostics-analysis"]["refcoco"]["order_and_positions"]["by_prompt_length_half"]
    return [f"| {LENGTH_NAME[key]} | " + " | ".join(
        f"{halves[h]['arms'][key]['acc']:.2f}%（{halves[h]['arms'][key]['correct']}）" for h in halves) + " |"
        for key in halves["longer half"]["arms"]]


def length_bins(facts):
    bins = facts["diagnostics-analysis"]["refcoco"]["order_and_positions"]["by_prompt_length_bin"]
    keys = [k for k in LENGTH_NAME if all(k in b for b in bins)]
    return [f"| {LENGTH_NAME[key]} | " + " | ".join(f"{b[key]:.2f}%（{b['expressions']} 条）" for b in bins) + " |" for key in keys]


def scienceqa_paired(facts):
    crop = facts["scienceqa"]["diag-scienceqa-vanilla-crop"]
    rows = [("全部", crop["overall"])] + [(SHAPE[s], v) for s, v in crop["by_shape"].items()]
    return [f"| {label} | {v['documents']:,} | {v['pad_correct']:,} | {v['crop_correct']:,} | {v['pad_acc']:.4f}% | "
            f"{v['crop_acc']:.4f}% | {v['crop_minus_pad']:.4f} | {v['wrong_to_right']} | {v['right_to_wrong']} | {v['answers_changed']} |"
            for label, v in rows]


def scienceqa_variants(facts):
    out = []
    for name, s in facts["scienceqa-protocol-variants"]["vs_padding_sdpa"].items():
        if "recheck" in name:
            continue
        shapes = " / ".join(f"{SHAPE[k]} {b['correct']:,}/{b['questions']:,}" for k, b in s["by_shape"].items())
        out.append(f"| {name} | {s['correct']:,} | {s['accuracy']:.4f}% | {s['minus_historical_pp']:+.2f} | "
                   f"{s['wrong_to_right']} / {s['right_to_wrong']} | {shapes} |")
    return out


def scienceqa_effects(facts):
    v, out = facts["scienceqa-protocol-variants"], []
    for group, label in (("crop_effect", "裁剪 − 补边"), ("attention_effect", "eager − SDPA"),
                         ("official_text_effect", "官方题面 − 本机题面")):
        for key, s in v[group].items():
            if s is not None:
                net = s["wrong_to_right"] - s["right_to_wrong"]
                out.append(f"| {label} | {key} | {s['correct']:,} | {s['accuracy']:.4f}% | {s['wrong_to_right']} / {s['right_to_wrong']} | {net:+d} |")
    return out


def execution(facts):
    """The attempts an acceptance used, in launch order, with the launch-time code hashes."""
    rows = []
    for group in ("refcoco", "scienceqa"):
        for unit, info in facts[group].items():
            for a in info["attempts"]:
                if a["path"] not in info.get("used_attempts", []):
                    continue
                code = a["code"]
                hashes = " | ".join(code[f][:8] if f in code else "—" for f in CODE_FILES)
                status = set(a["snapshot"].values())
                snapshot = ("无" if not (Path(a["path"]) / "code").exists() else "一致" if status == {"equal"}
                            else "与启动时不同" if "differs" in status else "已存文件一致，部分文件缺")
                rows.append((a["started"] or "", a, [
                    f"| {UNIT[unit]} | {a['split']} | {','.join(map(str, a['cards']))} | {a['started']}–{a['ended']} | "
                    f"{a['wall_minutes']:.1f} 分 | {a['gpu_hours']:.3f} h | {a['cotenancy_with_foreign']} / {a['cotenancy_samples']} |",
                    f"| {a['started']} | {a['name']} | {UNIT[unit]} | {hashes} | {snapshot} |"]))
    ordered = sorted(rows, key=lambda x: x[0])
    return [r[0] for _, _, r in ordered], [r[1] for _, _, r in ordered]


def file_hashes(facts):
    return [f"| `{name}` | `{sha}` |" for name, sha in sorted(facts["files"].items())] + \
           [f"| `records/{name}` | `{sha}` |" for name, sha in sorted(facts["records"].items())]


def refcoco_checks(facts):
    """What every accepted RefCOCO unit fed to RoPE, and its acceptance result."""
    rule = {"611 + text tokens + step (Vanilla numbering kept)": "611 + 文本长度 + 步数",
            "612 + text tokens + step (577-token CLIP sequence)": "612 + 文本长度 + 步数", "prefill length + step": "prefill 长度 + 步数"}
    out = []
    for unit in ("diag-refcoco-cdpruner", "diag-refcoco-cdpruner-control", "diag-refcoco-cdpruner-sparse-recheck", "diag-refcoco-cdpruner-rpme",
                 "diag-refcoco-cdpruner-gap", "diag-refcoco-cdpruner-tail", "diag-refcoco-cdpruner-shuffle",
                 "diag-refcoco-cdpruner-spread", "diag-refcoco-cdpruner-uniform", "diag-refcoco-visionzip", "diag-refcoco-visionzip-control",
                 "diag-refcoco-visionzip-rpme-recheck", "diag-refcoco-visionzip-clip", "diag-refcoco-visionzip-gap",
                 "diag-refcoco-visionzip-tail", "diag-refcoco-visionzip-shuffle", "diag-refcoco-visionzip-spread",
                 "diag-refcoco-visionzip-uniform", ANCHORS):
        info = facts["refcoco"].get(unit)
        if not info or not info.get("accepted"):
            continue
        mode = info["mode"].split("+")[0]
        pos = info["positions"]
        out.append(f"| {UNIT[unit]} | {MODE_LABEL[mode]} | {pos['rows']} / 955 | {info['replay']['expressions']} | "
                   f"{pos['visual_min']}–{pos['visual_max']} | {pos['text_after_image_starts_at'][0]} | {rule[pos['decode_position_rule']]} | {info['problems']} |")
    return out


def design(facts):
    """What each position scheme keeps of the original numbering, read from the recorded traces of each cell:
    whether the positions ascend along the sequence, how many tokens stayed at their own position, and how far
    the tokens are numbered from their own positions (per expression the mean offset in positions; here its
    first quartile, median and third quartile over the 955 expressions)."""
    m, out = facts["refcoco-position-matrix"], []
    for arm in ("cdpruner", "visionzip"):
        for scheme in SCHEME:
            c, d = m["cells"].get(f"{arm} · {scheme}"), m["design"][scheme]
            if c is None:
                continue
            o, off = c.get("order"), c.get("offset_positions_tenths")
            ascending = stay = "—"
            if o:
                ascending = ("是" if o["ascending_in_every_row"] else
                             "否（每条都在主导段与上下文段的交界处回落一次）"
                             if o["rows_descending_only_between_dominant_and_contextual"] == o["rows"] else "否")
                stay = f"{o['tokens_at_own_position']:,} / {o['tokens']:,}"
            middle = "—"
            if off:
                off = sorted(off)
                middle = " / ".join(f"{off[i * (len(off) - 1) // 4] / 10:.1f}" for i in (1, 2, 3))
            out.append(f"| {ARM[arm]} | {SCHEME[scheme]} | {ascending} | {'是' if d['from_own_index'] else '否'} | "
                       f"{'是' if d['own_set'] else '否'} | {stay} | {middle} | {c['acc']:.2f}%（{c['correct']}） |")
    return out


def offset_matched(facts):
    """Every scheme on one set of expressions: those whose RPME positions are 20-50 positions from the tokens' own."""
    out = []
    order = ("true", "rpme", "spread", "uniform", "shuffle", "tail", "contiguous")
    for arm in ("cdpruner", "visionzip"):
        mm = facts["refcoco-position-matrix"].get("offset_matched", {}).get(arm)
        if mm is None:
            continue
        d = mm["rpme_minus_spread"]
        out.append(f"| {ARM[arm]} | {mm['expressions']}（{mm['images']} 张图） | {mm['median_largest_index']}（{mm['median_largest_index_all']}） | "
                   + " | ".join(f"{mm['accuracy'][x]:.2f}%" for x in order)
                   + f" | {d['delta_pp']:+.2f}（{d['delta_95'][0]:+.2f} 到 {d['delta_95'][1]:+.2f}） |")
    return out


def versions(facts):
    """The entry versions that were launched, in order of first launch, each with the units that ran on it.
    Read from the launch-time hashes of every attempt; the note on what changed is keyed by the version."""
    out, seen = [], {}
    for group in ("refcoco", "scienceqa"):
        for unit, info in facts[group].items():
            for a in info["attempts"]:
                version = (a["code"] or {}).get("diag_entry.py")
                if not version:
                    continue
                row = seen.setdefault(version[:8], dict(first=a["started"] or "", units=[], smokes=[], kept=False))
                if a["tag"] == "formal" and UNIT[unit] not in row["units"]:
                    row["units"].append(UNIT[unit])
                elif a["tag"] != "formal" and UNIT[unit] not in row["smokes"]:
                    row["smokes"].append(UNIT[unit])
                row["kept"] |= a["snapshot"].get("diag_entry.py") == "equal"
    for prefix, row in sorted(seen.items(), key=lambda x: x[1]["first"]):
        if prefix not in VERSION_NOTES:
            raise SystemExit(f"no note for entry version {prefix}")
        used = "、".join(row["units"]) or "只有短跑：" + "、".join(row["smokes"])
        out.append(f"| `{prefix}` | {used} | {VERSION_NOTES[prefix]} | "
                   f"{'保留' if row['kept'] else '没有保留，只有启动时哈希'} |")
    return out


def anchors_checks(facts):
    """The anchor-only control against the accepted true-position unit (R4) on its 955 rows: what the acceptance
    counted, and the same claims counted once more by diag_selftest_anchors.py."""
    info = facts["refcoco"][ANCHORS]
    f, pos = info["anchors"]["features"], info["positions"]
    n = f["rows"]
    test = facts["anchors-selftest"]["units"][ANCHORS]
    c, m = test["claims"], test["mutations"]
    caught = f"{sum(m.values()):,} 次全部被报出" if all(v == test["rows"] for v in m.values()) else "有没被报出的"
    removed = f["removed_term"]
    return [
        f"| 像素、提示、mask、生成设置等于 R4 同一条表达式的记录行 | {c['inputs']} / {n} |",
        f"| 选点结果与特征顺序（`selected`、`sequence_indices`、`contextual_targets`）等于 R4 | {c['selection_and_order']} / {n} |",
        f"| 进入 RoPE 的 prefill 位置等于 R4（视觉 {pos['visual_min']}–{pos['visual_max']}，文本从 {pos['text_after_image_starts_at'][0]} 起）；"
        f"解码位置为 612 + 文本长度 + 步数，与 R4 相同 | {c['positions']} / {n} |",
        f"| 本次运行投影后的原始 144 个 token 与 R4 记录行的特征摘要逐位相同 | {f['original_equals_reference']} / {n} |",
        f"| 120 个主导 token 在塔输出上逐位不变（括号内：投影后的摘要与原始的相同） | {f['dominant_tokens_unchanged']}（{f['dominant_equals_original']}）/ {n} |",
        f"| LLM 实际收到的视觉嵌入等于投影后的锚点特征 | {f['fed_equals_projected_anchor_only']} / {n} |",
        f"| 24 个上下文 token 里与原特征不同的个数 | 共 {f['contextual_tokens']:,} 个，其中 {f['contextual_changed']:,} 个不同；"
        f"最少的一条有 {f['fewest_changed_in_a_row']} 个不同，{f['rows_with_every_contextual_token_changed']} 条 24 个全不同 |",
        f"| 干预确实发生：每条至少一个上下文 token 与原特征不同（每条 {f['fewest_changed_in_a_row']}–{f['most_changed_in_a_row']} 个），"
        f"送入 LLM 的视觉特征与 R4 不同 | {f['rows_where_the_intervention_reached_the_features']} 与 "
        f"{f['rows_whose_visual_features_differ_from_the_reference']} / {n} |",
        f"| 去掉的那一项有多大（投影之前的隐状态上，每条的全部 24 个上下文 token，含没有变化的） | 模是原上下文 token 的 "
        f"{100 * removed['norm_ratio_to_original']:.0f}%；原上下文 token 与锚点原特征的余弦平均 {removed['cosine_mean']:.3f}，"
        f"最低 {removed['cosine_min']:.3f} |",
        f"| 同两项只看发生变化的 {removed['changed_tokens_only']['tokens']:,} 个 token（由逐条均值扣除未变的 token，`estimate`） | 余弦平均 "
        f"{removed['changed_tokens_only']['cosine_mean']:.3f}；去掉的均值项的模约为原 token 的 "
        f"{100 * removed['changed_tokens_only']['norm_ratio_to_original']:.0f}% |",
        f"| 重放：原方法回答等于存档，重放的原始特征摘要等于 R4 | {f['replay_expressions']} 条，重放问题 {info['replay']['problems']} 个；"
        f"特征相同 {f['replay_original_equals_reference']} / {f['replay_expressions']} |",
        f"| 重放与干预的选点、120 个主导 token 的嵌入相同 | {f['replay_dominant_equals_intervention']} / {f['replay_expressions']} |",
        f"| 第三份实现重述以上各条（`diag_selftest_anchors.py`） | 各 {min(c.values())}–{max(c.values())} / {n}；"
        f"{len(m)} 种故意写错逐行交给验收，{caught} |",
    ]


def anchors_paired(facts):
    """The anchor-only control against the true positions with the original contextual tokens (R4)."""
    paired = facts["refcoco"][ANCHORS]["anchors"]["paired"]
    rows = [("全部", paired["all"])] + [(STRATUM[s], paired[s]) for s in ("landscape", "portrait", "square") if s in paired]
    return [f"| {label} | {v['images']} | {v['expressions']} | {v['reference_acc']:.2f}%（{v['reference_correct']}） | "
            f"{v['anchors_acc']:.2f}%（{v['anchors_correct']}） | {v['acc_delta']:+.2f} | {v['reference_iou']:.2f} | "
            f"{v['anchors_iou']:.2f} | {v['wrong_to_right']} | {v['right_to_wrong']} | {v['answers_changed']} |" for label, v in rows]


def anchors_size(facts):
    """The same two cells in three groups of expressions by the referent's share of the image area (terciles)."""
    size = facts["refcoco-position-matrix"]["anchors"]["size"]
    names = ("小目标", "中目标", "大目标")
    cells = lambda key: " | ".join(str(size[name][key]) for name in names)
    return [
        size_head(),
        "| 原位置（R4，原上下文 token）正确数 | " + cells("reference_correct") + " |",
        "| 锚点原特征（A1）正确数 | " + cells("anchors_correct") + " |",
        "| R4 对、A1 错 / A1 对、R4 错 | " + " | ".join(f"{size[n]['reference_only']} / {size[n]['anchors_only']}" for n in names) + " |",
    ]


def anchors_contrasts(facts):
    out = []
    for c in facts["refcoco-position-matrix"]["contrasts"]:
        kind = c["kind"]
        if " anchors " not in kind:
            continue
        label = ("VisionZip：锚点原特征 − 原位置" if kind.endswith("anchors vs true")
                 else "VisionZip：锚点原特征 − 连续编号（原方法）" if kind.endswith("anchors vs contiguous")
                 else "VisionZip 锚点原特征 − Vanilla")
        out.append(f"| {label} | {c['delta_pp']:+.2f} | {c['delta_95'][0]:+.2f} 到 {c['delta_95'][1]:+.2f} | "
                   f"{c['b_minus_a_wrong_to_right']} / {c['b_minus_a_right_to_wrong']} |")
    return out


size_groups = common.size_groups


def size_head(five_cells=False):
    """The head row of the referent-size tables: three groups cut by rank of the referent's share of the image.
    With ``five_cells`` the row starts with two label cells, as the matrix table's head does."""
    b = common.size_borders()
    ties = "；".join(f"分界处有 {t['count']} 条占比相同（{t['share']:.2f}%）的表达式，按排序分在相邻两组" for t in b["split_ties"])
    lead = "| 分组（目标框占原图的面积，按占比排序后三等分） | 各组的占比范围 | " if five_cells else "| 分组（目标框占原图的面积，按占比排序后三等分） | "
    return (lead + f"最小的 {b['sizes'][0]} 条，不足 {b['low']:.1f}% | "
            f"其后的 {b['sizes'][1]} 条，{b['low']:.1f}%–{b['high']:.1f}% | 其余 {b['sizes'][2]} 条，{b['high']:.1f}% 以上"
            + (f"；{ties}" if ties else "") + " |")


def size_strata(facts):
    """Accuracy of every cell in three groups of expressions: the referent's share of the image area
    (terciles of the 955 expressions)."""
    m, out = facts["refcoco-position-matrix"], [size_head(five_cells=True)]
    groups, _ = size_groups()
    for arm in ("cdpruner", "visionzip"):
        for scheme in SCHEME:
            c = m["cells"].get(f"{arm} · {scheme}")
            if c is None:
                continue
            hits = set(c["hit_ids"])
            out.append(f"| {ARM[arm]} | {SCHEME[scheme]} | " + " | ".join(
                f"{sum(i in hits for i in sel)}（{100 * sum(i in hits for i in sel) / len(sel):.1f}%）" for _, sel in groups) + " |")
    return out


def offset_response(facts):
    """Accuracy against the offset of a cell's positions from the tokens' own positions (per expression the mean
    offset, in positions), with the accuracy of the true positions on the same expressions in brackets; a bin
    with fewer than 10 expressions is left out."""
    m, out = facts["refcoco-position-matrix"], []
    bins = ((0, 20, "0–2"), (20, 100, "2–10"), (100, 200, "10–20"), (200, 500, "20–50"), (500, 1500, "50–150"),
            (1500, 10 ** 9, "超过 150"))
    for arm in ("cdpruner", "visionzip"):
        true = set(m["cells"][f"{arm} · true"]["hit_ids"])
        for scheme in ("rpme", "spread", "uniform", "shuffle"):
            c = m["cells"].get(f"{arm} · {scheme}")
            if c is None:
                continue
            hits, offset = set(c["hit_ids"]), c["offset_positions_tenths"]
            cells = []
            for lo, hi, _ in bins:
                sel = [i for i, x in enumerate(offset) if lo < x <= hi or (lo == 0 and x == 0)]
                cells.append("—" if len(sel) < 10 else f"{100 * sum(i in hits for i in sel) / len(sel):.1f}%（{len(sel)}；原位置 "
                             f"{100 * sum(i in true for i in sel) / len(sel):.1f}%）")
            out.append(f"| {ARM[arm]} | {SCHEME[scheme]} | " + " | ".join(cells) + " |")
    return out


def scienceqa_checks(facts):
    attention = {"sdpa": "SDPA", "eager": "eager"}
    out = []
    for unit in ("diag-scienceqa-vanilla-crop", "diag-scienceqa-vanilla-crop-recheck", "diag-scienceqa-vanilla-pad",
                 "diag-scienceqa-vanilla-pad-eager", "diag-scienceqa-vanilla-crop-eager", "diag-scienceqa-official",
                 "diag-scienceqa-official-eager", "diag-scienceqa-square-eager"):
        info = facts["scienceqa"].get(unit)
        if not info or not info.get("accepted"):
            continue
        if "kind" in info:
            what = {"crop": "中心裁剪", "control": "补边路径"}[info["kind"]]
            hits = info["limit_hits"]
            detail = f"2,017 题的配对记录；本次生成 {info['identity']['rerun_documents']:,} 题"
            limit = f"{hits['pad']} / {hits['crop']}"
        elif unit.endswith("square-eager"):
            what, detail, limit = "267 道方图题，补边路径", f"{info['questions']} 题", "—"
        else:
            what, detail, limit = "32 道空格差异题，官方题面，补边与裁剪各一次", f"{info['questions']} 题", "—"
        out.append(f"| {UNIT[unit]} | {what} | {attention[info['attention']]} | {detail} | {limit} | {info['problems']} |")
    return out


def official32(facts):
    out = []
    for unit, label in (("diag-scienceqa-official", "S2 官方题面"), ("diag-scienceqa-official-eager", "S2′ 官方题面 eager")):
        info = facts["scienceqa"].get(unit)
        if not info or not info.get("accepted"):
            continue
        o, same = info["overall"], info["changed"]
        out.append(f"| {label} | {info['attention']} | {o['archive_pad_native']}/{o['questions']} | {o['pad_official_task']}/{o['questions']} | "
                   f"{o['accepted_crop_native']}/{o['questions']} | {o['crop_official_task']}/{o['questions']} | "
                   f"{o['pad_official_parser']}/{o['questions']}、{o['crop_official_parser']}/{o['questions']} | {same} | {info['parser_disagreements']} |")
    return out


def eager_probes(facts):
    """The text-only probe recorded at every eager load: SDPA logits against eager logits of the same model."""
    seen = [a for group in ("refcoco", "scienceqa") for info in facts[group].values() for a in info["attempts"] if a.get("probe")]
    if not seen:
        return ["| 0 | — | — | — | — | — | — |"]
    first, formal = seen[0]["probe"], [a for a in seen if a["tag"] == "formal"]
    return [f"| {len(seen)}（正式 {len(formal)}，短跑 {len(seen) - len(formal)}） | {'各次完全相同' if all(a['probe'] == first for a in seen) else '各次不同'} | "
            f"{first['max_abs_diff_all_positions']} | {first['max_abs_diff_last_token']} | {first['mean_abs_diff_all_positions']} | "
            f"{first['last_token_before']} → {first['last_token_after']} | {first['top2_gap_before']} |"]


def ledger(facts):
    """GPU time of every ledger entry by diagnostic, and the part spent on the attempts an acceptance used."""
    l, groups = {}, {}
    for unit, g in facts["ledger"]["units"].items():
        key = "ScienceQA-IMG" if unit.startswith("scienceqa") else "RefCOCO · CDPruner" if "cdpruner" in unit else "RefCOCO · VisionZip"
        row = groups.setdefault(key, dict(entries=0, gpu_hours=0.0))
        row["entries"] += g["entries"]
        row["gpu_hours"] += g["gpu_hours"]
    for key, row in groups.items():
        row["accepted"] = facts["ledger"]["accepted"]["scienceqa" if key == "ScienceQA-IMG" else key.split("· ")[1].lower()]
    rows = [f"| {key} | {g['entries']} | {g['accepted']['attempts']} | {g['accepted']['gpu_hours']:.3f} h | {g['gpu_hours']:.3f} h |"
            for key, g in groups.items()]
    return rows + [f"| 合计 | {facts['ledger']['entries']} | {sum(g['accepted']['attempts'] for g in groups.values())} | "
                   f"{sum(g['accepted']['gpu_hours'] for g in groups.values()):.3f} h | {facts['ledger']['gpu_hours']:.3f} h |"]


def main_table(facts):
    """The original methods under the local protocol: four benchmarks from their acceptance records, RefCOCO on the
    standard UNC val with each predicted box mapped back from the padded square to the original image, and the frozen
    subset scored the same way."""
    original, six, m, out = facts["original-methods"], facts["diagnostics-analysis"]["refcoco"]["arms"], facts["refcoco-position-matrix"], []
    for arm in MAIN_ARMS:
        r, subset = original["refcoco"]["arms"][arm], six[arm]["restored"]
        if arm in ARM:  # on the subset the original method is the control of the position diagnostics
            assert abs(subset["acc"] - m["cells"][f"{arm} · contiguous"]["acc"]) < 1e-9, arm
        assert MAIN_TOKENS[arm].split("（")[0] == str(original["tokens"][arm]), arm  # the hand-written label against the record
        scores = [f"{unit * original['benchmarks'][stem]['arms'][arm]['score']:.{decimals}f}" for stem, unit, decimals in MAIN_BENCHMARKS]
        restored, hits = r["scores"]["unc_unpadded"], round(r["correct"]["unc_unpadded"]["ACC@0.5"])
        out.append(f"| {MAIN_NAME[arm]} | {MAIN_TOKENS[arm]} | " + " | ".join(scores)
                   + f" | {restored['ACC@0.5']:.2f}%（{hits:,}） | {restored['IoU']:.2f} | {subset['acc']:.2f}%（{subset['correct']}） | {subset['iou']:.2f} |")
    return out


def variants(facts):
    """Every variant of this round on a line of its own, against the row it was paired with: the position schemes
    against the original method of the same arm, A1 against the true positions, the ScienceQA-IMG variants against
    the local padding protocol."""
    m, v, out = facts["refcoco-position-matrix"], facts["scienceqa-protocol-variants"], []
    con = lambda kind: next(x for x in m["contrasts"] if x["kind"] == kind)
    rng = lambda c: f"{c['delta_95'][0]:+.2f} 到 {c['delta_95'][1]:+.2f}"
    for arm in ("cdpruner", "visionzip"):
        base = m["cells"][f"{arm} · contiguous"]
        numbered = lambda scheme: facts["refcoco"][m["cells"][f"{arm} · {scheme}"]["unit"]]["positions"]

        def change(scheme):
            """What the scheme changed, with the numbers the acceptance recorded for this arm."""
            p, own = numbered(scheme), numbered("true")["text_after_image_starts_at"][0]
            after = p["text_after_image_starts_at"][0]
            text = ("图像后文本与解码步同原位置方案" if after == own else
                    f"图像后文本从 {after} 起、解码步随之移动（原位置方案从 {own} 起）")
            if scheme == "true":
                return f"视觉 token 的 RoPE 位置编号换成各自的原位置（{p['visual_min']}–{p['visual_max']}），图像后文本从 {after} 起，解码步随之移动"
            if scheme == "rpme":
                return f"位置按 Nüwa 的 RPME 公式重新编号（本机按论文公式重建），图像后文本从 {after} 起，解码步随之移动"
            lead = {"gap": f"视觉 token 仍连续编号（{p['visual_min']}–{p['visual_max']}），",
                    "tail": f"视觉 token 连续平移到 {p['visual_min']}–{p['visual_max']}（紧接文本），",
                    "shuffle": "该文档原位置的同一集合随机分配给各 token，",
                    "spread": "从原范围随机无放回抽 144 个位置、升序，",
                    "uniform": "等距铺满原范围，"}[scheme]
            return lead + text

        for scheme in VARIANT_ORDER:
            c, x = m["cells"][f"{arm} · {scheme}"], con(f"{arm}: {scheme} vs contiguous")
            out.append(f"| 位置编号 | {ARM[arm]} | {change(scheme)} | ACC@0.5 {base['acc']:.2f}%（{base['correct']}）→ "
                       f"{c['acc']:.2f}%（{c['correct']}） | {x['delta_pp']:+.2f}（{rng(x)}） | "
                       f"{x['b_minus_a_wrong_to_right']} / {x['b_minus_a_right_to_wrong']} |")
    c, x, base = m["cells"]["visionzip · anchors"], con("visionzip: anchors vs true"), m["cells"]["visionzip · true"]
    out.append(f"| 上下文 token 的特征（A1） | VisionZip | 位置取原位置；24 个上下文 token 只保留各自锚点的原特征，去掉分给它的其它 patch 的均值 | "
               f"ACC@0.5 {base['acc']:.2f}%（{base['correct']}）→ {c['acc']:.2f}%（{c['correct']}） | {x['delta_pp']:+.2f}（{rng(x)}） | "
               f"{x['b_minus_a_wrong_to_right']} / {x['b_minus_a_right_to_wrong']} |")
    pad, crop, eager = v["vs_padding_sdpa"]["padding · SDPA"], v["vs_padding_sdpa"]["crop · SDPA"], v["attention_effect"]
    pct = lambda s: f"{s['accuracy']:.2f}%（{s['correct']:,}）"
    none = "（未做区间估计）"

    def scienceqa(kind, change, a, b, flips):
        return (f"| {kind} | Vanilla | {change} | 准确率 {pct(a)} → {pct(b)} | {b['accuracy'] - a['accuracy']:+.2f}{none} | "
                f"{flips['wrong_to_right']} / {flips['right_to_wrong']} |")

    units = ("diag-scienceqa-official", "diag-scienceqa-official-eager")
    generated = 2 * sum(facts["scienceqa"][u]["questions"] for u in units)
    changed = sum(facts["scienceqa"][u]["changed"] for u in units)
    official = [v["vs_padding_sdpa"][name] for name in ("crop · SDPA · official text", "crop · eager · official text")]
    text_change = sum(o["accuracy"] - c["accuracy"] for o, c in zip(official, (crop, eager["crop"])))
    wh = v["whitespace_questions"]
    text_flips = [sum(o[k] for o in v["official_text_effect"].values()) for k in ("wrong_to_right", "right_to_wrong")]
    out += [
        scienceqa("图像预处理", "补边换成 2023 年发布路径的短边缩放 + 中心裁剪", pad, crop, v["crop_effect"]["sdpa"]),
        scienceqa("注意力实现", "LLM 注意力由 SDPA 换成 eager（补边路径）", pad, eager["padding"], eager["padding"]),
        scienceqa("注意力实现", "LLM 注意力由 SDPA 换成 eager（裁剪路径）", crop, eager["crop"], eager["crop"]),
        f"| 题面 | Vanilla | {wh['count']} 道只有空格差异的题换用官方题面（补边与裁剪各生成一次，SDPA 与 eager 各一遍） | "
        f"这 {wh['count']} 道题上补边 {wh['padding_sdpa']}/{wh['count']}、裁剪 {wh['crop_sdpa']}/{wh['count']}；"
        f"{generated} 次生成中回答改变 {changed} 次 | {text_change:+.2f}{none} | {text_flips[0]} / {text_flips[1]} |",
    ]
    return out


def all_tables(facts):
    execution_rows, code_rows = execution(facts)
    return {
        "main_table": main_table(facts), "variants": variants(facts),
        "execution": execution_rows, "code_hashes": code_rows,
        "refcoco_paired_cdpruner": refcoco_paired(facts, "diag-refcoco-cdpruner"),
        "refcoco_paired_visionzip": refcoco_paired(facts, "diag-refcoco-visionzip"),
        "refcoco_checks": refcoco_checks(facts),
        "matrix": matrix(facts), "design": design(facts), "size_strata": size_strata(facts),
        "offset_response": offset_response(facts), "offset_matched": offset_matched(facts),
        "contrasts": contrasts(facts), "versions": versions(facts),
        "anchors_checks": anchors_checks(facts), "anchors_paired": anchors_paired(facts),
        "anchors_size": anchors_size(facts), "anchors_contrasts": anchors_contrasts(facts),
        "identity": identity(facts), "identity_scienceqa": identity_scienceqa(facts),
        "six_arms": six_arms(facts), "prompt_length": prompt_length(facts), "length_bins": length_bins(facts),
        "scienceqa_paired": scienceqa_paired(facts), "scienceqa_variants": scienceqa_variants(facts),
        "scienceqa_effects": scienceqa_effects(facts), "scienceqa_checks": scienceqa_checks(facts),
        "official32": official32(facts), "eager_probes": eager_probes(facts), "ledger": ledger(facts),
        "file_hashes": file_hashes(facts),
    }


def prose(facts):
    """Sentences of the report that carry a number, rebuilt from the record (ASCII minus becomes the report's
    U+2212); each must appear verbatim."""
    l, m, v = facts["ledger"], facts["refcoco-position-matrix"], facts["scienceqa-protocol-variants"]
    r, s = facts["refcoco"], facts["scienceqa"]
    six = facts["diagnostics-analysis"]["refcoco"]["arms"]
    order = facts["diagnostics-analysis"]["refcoco"]["order_and_positions"]
    minus = lambda text: text.replace("-", "\u2212")
    cell = lambda key: m["cells"][key]
    con = lambda kind: next(x for x in m["contrasts"] if x["kind"] == kind)
    rng = lambda c: f"{c['delta_95'][0]:+.2f} 到 {c['delta_95'][1]:+.2f}"
    ab = lambda c: f"{-c['delta_95'][1]:.2f} 到 {-c['delta_95'][0]:.2f}"  # an interval below zero, written as a distance
    above = lambda c: f"{c['delta_95'][0]:.2f} 到 {c['delta_95'][1]:.2f}"  # an interval above zero, written as a distance
    cdp, vz = r["diag-refcoco-cdpruner"], r["diag-refcoco-visionzip"]
    oc, ov, bc, bv = cdp["overall"], vz["overall"], cdp["bootstrap"], vz["bootstrap"]
    crop = s["diag-scienceqa-vanilla-crop"]["overall"]
    first, second = order["by_prompt_length_half"]["longer half"], order["by_prompt_length_half"]["shorter half"]
    offset = order["visionzip_rpme_minus_own_index_largest_offset_per_expression"]
    wh = v["whitespace_questions"]
    official = [s[u] for u in ("diag-scienceqa-official", "diag-scienceqa-official-eager")]
    ident = m["identity"]
    sci = v["identity"]
    floor = facts["floor_aborts"]
    largest, most = max(int(k) for k in offset), max(offset, key=lambda k: offset[k])
    out = [
        f"{facts['accepted_count']} 个验收记录，每个都是 0 个问题",
        minus(f"ACC@0.5：{oc['control_acc']:.2f}% → {oc['intervention_acc']:.2f}%（955 条，{oc['acc_delta']:+.2f} pp；错转对 {oc['wrong_to_right']}，对转错 {oc['right_to_wrong']}）"),
        minus(f"ACC@0.5：{ov['control_acc']:.2f}% → {ov['intervention_acc']:.2f}%（+{ov['acc_delta']:.2f} pp；错转对 {ov['wrong_to_right']}，对转错 {ov['right_to_wrong']}）"),
        minus(f"准确率：{crop['pad_acc']:.2f}% → {crop['crop_acc']:.2f}%（2,017 题，{crop['crop_minus_pad']:.2f} pp；错转对 {crop['wrong_to_right']}，对转错 {crop['right_to_wrong']}）"),
        minus(f"{cell('cdpruner · true')['correct']} 对 {cell('cdpruner · rpme')['correct']}（{con('cdpruner: true vs rpme')['delta_pp']:+.2f} pp，区间 {rng(con('cdpruner: true vs rpme'))}）"),
        minus(f"{cell('visionzip · true')['correct']} 对 {cell('visionzip · rpme')['correct']}（{con('visionzip: true vs rpme')['delta_pp']:+.2f} pp，区间 {rng(con('visionzip: true vs rpme'))}）"),
        minus(f"高 {con('true: cdpruner vs visionzip')['delta_pp']:.2f} pp（原位置，区间 {rng(con('true: cdpruner vs visionzip'))}）或 "
              f"{con('rpme: cdpruner vs visionzip')['delta_pp']:.2f} pp（RPME，区间 {rng(con('rpme: cdpruner vs visionzip'))}）"),
        f"Vanilla {six['vanilla']['restored']['acc']:.2f}%（{six['vanilla']['restored']['correct']}），"
        f"比 CDPruner 原位置高 {-con('cdpruner: true vs vanilla')['delta_pp']:.2f} pp（区间 {ab(con('cdpruner: true vs vanilla'))}），"
        f"比 VisionZip RPME 高 {-con('visionzip: rpme vs vanilla')['delta_pp']:.2f} pp（区间 {ab(con('visionzip: rpme vs vanilla'))}）",
        f"Fourier F144 是 {six['f144']['restored']['acc']:.2f}%（{six['f144']['restored']['correct']}），"
        f"TokenPacker {six['tokenpacker']['restored']['acc']:.2f}%，MQT {six['mqt']['restored']['acc']:.2f}%",
        f"补边与裁剪两条路径各只有 {s['diag-scienceqa-vanilla-pad-eager']['identity']['rerun_documents'] - s['diag-scienceqa-vanilla-pad-eager']['identity']['same_answer_as_archive']}/1,750 道回答改变，各净多对 {v['attention_effect']['padding']['wrong_to_right'] - v['attention_effect']['padding']['right_to_wrong']} 题；"
        f"裁剪效应仍是净少 {v['crop_effect']['eager']['right_to_wrong'] - v['crop_effect']['eager']['wrong_to_right']} 题",
        f"（SDPA 与 eager 各跑一次），{sum(o['questions'] * 2 for o in official)} 次生成没有一个回答改变",
        f"补边 +{v['vs_padding_sdpa']['padding · SDPA']['minus_historical_pp']:.2f} pp，裁剪 +{v['vs_padding_sdpa']['crop · SDPA · official text']['minus_historical_pp']:.2f} pp",
        f"CDPruner {r['diag-refcoco-cdpruner-control']['same_session_control']['identical']}/955、VisionZip {r['diag-refcoco-visionzip-control']['same_session_control']['identical']}/955，ScienceQA 补边 {s['diag-scienceqa-vanilla-pad']['identity']['same_answer_as_archive']:,}/1,750",
        f"IoU 平均提高 {oc['iou_delta']:.2f}。回答改变 {oc['answers_changed']}/955 条",
        f"IoU 平均提高 {ov['iou_delta']:.2f}。回答改变 {ov['answers_changed']}/955 条",
        minus(f"CDPruner ACC@0.5 {bc['acc_delta_95'][0]:+.2f} 到 {bc['acc_delta_95'][1]:+.2f}，IoU {bc['iou_delta_95'][0]:+.2f} 到 {bc['iou_delta_95'][1]:+.2f}；"
              f"VisionZip ACC@0.5 {bv['acc_delta_95'][0]:+.2f} 到 {bv['acc_delta_95'][1]:+.2f}，IoU {bv['iou_delta_95'][0]:+.2f} 到 {bv['iou_delta_95'][1]:+.2f}"),
        f"CDPruner 原位置 {cell('cdpruner · true')['acc_as_scored_in_the_campaign']:.2f}%、VisionZip RPME {cell('visionzip · rpme')['acc_as_scored_in_the_campaign']:.2f}%"
        f"（对原方法的 {cell('cdpruner · contiguous')['acc_as_scored_in_the_campaign']:.2f}%、{cell('visionzip · contiguous')['acc_as_scored_in_the_campaign']:.2f}%）",
        f"提示较长的一半（{first['expressions']} 条，{first['prompt_length_min']}–{first['prompt_length_max']} token，{first['images']} 张图）",
        f"提示较短的一半（{second['expressions']} 条，{second['prompt_length_min']}–{second['prompt_length_max']} token，{second['images']} 张图）",
        f"长的一半横/竖/方为 {first['strata']['landscape']}/{first['strata']['portrait']}/{first['strata']['square']} 条，短的一半为 {second['strata']['landscape']}/{second['strata']['portrait']}/{second['strata']['square']} 条",
        f"最大偏移不超过 {largest} 个位置；955 条的分布是 " + "、".join(f"{k}：{v}" for k, v in offset.items()),
        f"官方解析器（补边、裁剪）",
        f"两个阶段一共 {len(floor)} 次尝试在加载时被拦下，其中第一轮 {sum(1 for n in floor if n.startswith('smoke'))} 次短跑，"
        f"补充阶段 {sum(1 for n in floor if n.startswith('formal'))} 次（重放短跑 {sum(1 for n in floor if n.startswith('formal-pre'))} 次、"
        f"正式加载 {sum(1 for n in floor if n.startswith('formal-1'))} 次）",
        f"台账共 {l['entries']} 行，其中 {l['zero_gpu_rows']} 行是 0 GPU 时的复核记录，其余 {l['entries'] - l['zero_gpu_rows']} 行是尝试；"
        f"合计 {l['gpu_hours']:.3f} GPU·小时",
        f"{l['first']} 到 {l['last']}",
    ]
    if "cdpruner · tail" in m["cells"]:
        gap_c, gap_v, tail_c = cell("cdpruner · gap"), cell("visionzip · gap"), cell("cdpruner · tail")
        cont_c, cont_v = cell("cdpruner · contiguous"), cell("visionzip · contiguous")
        out += [
            minus(f"CDPruner 是 {gap_c['correct']} 条（{gap_c['acc']:.2f}%）、VisionZip 是 {gap_v['correct']} 条（{gap_v['acc']:.2f}%），比原方法还低"),
            minus(f"CDPruner 是 {tail_c['correct']} 条（{tail_c['acc']:.2f}%）"),
            f"原位置方案是 {cell('cdpruner · true')['correct']} 条与 {cell('visionzip · true')['correct']} 条",
            minus(f"CDPruner {gap_c['correct']} 条，{con('cdpruner: gap vs contiguous')['delta_pp']:+.2f} pp，区间 {rng(con('cdpruner: gap vs contiguous'))}；"
                  f"VisionZip {gap_v['correct']} 条，{con('visionzip: gap vs contiguous')['delta_pp']:+.2f} pp，区间 {rng(con('visionzip: gap vs contiguous'))}"),
            f"原方法答对的 {cont_c['correct']} 条与 {cont_v['correct']} 条里各有 {gap_c['right_to_wrong']} 条变错",
            f"CDPruner 升到 {tail_c['correct']} 条（比原方法高 {con('cdpruner: tail vs contiguous')['delta_pp']:.2f} pp，"
            f"区间 {above(con('cdpruner: tail vs contiguous'))}），仍比原位置低 {con('cdpruner: true vs tail')['delta_pp']:.2f} pp"
            f"（区间 {above(con('cdpruner: true vs tail'))}）",
        ]
    if "visionzip · tail" in m["cells"]:
        tail_v = cell("visionzip · tail")
        same = lambda scheme: con(f"{scheme}: cdpruner vs visionzip")["delta_pp"]
        assert all(con(f"{scheme}: cdpruner vs visionzip")["delta_95"][0] < 0 < con(f"{scheme}: cdpruner vs visionzip")["delta_95"][1]
                   for scheme in ("contiguous", "gap", "tail")), "an interval without true positions excludes zero"
        out += [
            minus(f"（原方法 {same('contiguous'):+.2f} pp，间隔 {same('gap'):+.2f} pp，尾部 {same('tail'):+.2f} pp，区间都含 0）"),
            minus(f"VisionZip 是 {tail_v['correct']} 条（{tail_v['acc']:.2f}%）"),
            f"VisionZip 是 {tail_v['correct']} 条（比原方法高 {con('visionzip: tail vs contiguous')['delta_pp']:.2f} pp，"
            f"区间 {above(con('visionzip: tail vs contiguous'))}），比原位置低 {con('visionzip: true vs tail')['delta_pp']:.2f} pp"
            f"（区间 {above(con('visionzip: true vs tail'))}）",
        ]
    if "cdpruner · true" in ident and "visionzip · rpme" in ident and sci.get("crop_sdpa_recheck"):
        out.append(f"CDPruner 原位置 {ident['cdpruner · true']['same_answer']}/955，VisionZip RPME {ident['visionzip · rpme']['same_answer']}/955，"
                   f"ScienceQA 裁剪 {sci['crop_sdpa_recheck']['same_answer']:,}/1,750")
    # layouts that give no token a position of its own: the share of the true-position gain they get back,
    # where that share comes from, and how accuracy falls with the offset from the tokens' own positions
    broken = ("tail", "shuffle", "spread", "uniform")
    if all(f"{arm} · {scheme}" in m["cells"] for arm in ("cdpruner", "visionzip") for scheme in broken):
        gained = lambda arm, scheme: con(f"{arm}: {scheme} vs contiguous")["delta_pp"]
        part = lambda arm, scheme: round(100 * gained(arm, scheme) / gained(arm, "true"))
        true_minus = lambda arm, scheme: con(f"{arm}: true vs {scheme}")["delta_pp"]
        far = lambda arm, scheme: con(f"{arm}: true vs {scheme}")["delta_95"]
        assert all(far(arm, scheme)[0] > 0 for arm in ("cdpruner", "visionzip") for scheme in broken)
        rate = lambda arm, scheme, sel: 100 * sum(i in set(cell(f"{arm} · {scheme}")["hit_ids"]) for i in sel) / len(sel)
        groups, _ = size_groups()
        small, large = groups[0][1], groups[2][1]
        order = ("true", "shuffle", "spread", "uniform", "tail")
        names = ("原位置", "打乱", "散布", "等距", "尾部")
        each = lambda arm, sel: "、".join(f"{name} {rate(arm, scheme, sel):.1f}%" for name, scheme in zip(names, order))
        sp_quartile = lambda arm: [rate(arm, "spread", sel) for sel in quartiles(cell(f"{arm} · spread")["offset_positions_tenths"])]
        at = lambda arm, scheme, lo, hi: bin_of(m, arm, scheme, lo, hi)
        rp, sp = at("cdpruner", "rpme", 200, 500), at("cdpruner", "spread", 200, 500)
        higher = [scheme for scheme in ("spread", "shuffle", "uniform") if con(f"{scheme}: cdpruner vs visionzip")["delta_95"][0] > 0]
        arms, gaps = ("cdpruner", "visionzip"), [con(f"{scheme}: cdpruner vs visionzip")["delta_pp"] for scheme in broken]
        out += [
            f"只拿回原位置增益的 {min(part('cdpruner', s) for s in broken)}%–{max(part('cdpruner', s) for s in broken)}%（CDPruner）和 "
            f"{min(part('visionzip', s) for s in broken)}%–{max(part('visionzip', s) for s in broken)}%（VisionZip）",
            minus(f"CDPruner 是 {cell('cdpruner · shuffle')['correct']} 条（{cell('cdpruner · shuffle')['acc']:.2f}%），"
                  f"比原方法高 {gained('cdpruner', 'shuffle'):.2f} pp，区间 {rng(con('cdpruner: shuffle vs contiguous'))}"),
            minus(f"VisionZip 是 {cell('visionzip · shuffle')['correct']} 条（{cell('visionzip · shuffle')['acc']:.2f}%），"
                  f"高 {gained('visionzip', 'shuffle'):.2f} pp，区间 {rng(con('visionzip: shuffle vs contiguous'))}"),
            minus(f"CDPruner {cell('cdpruner · spread')['correct']} 条（{cell('cdpruner · spread')['acc']:.2f}%），"
                  f"高 {gained('cdpruner', 'spread'):.2f} pp，区间 {rng(con('cdpruner: spread vs contiguous'))}；"
                  f"VisionZip {cell('visionzip · spread')['correct']} 条（{cell('visionzip · spread')['acc']:.2f}%），"
                  f"高 {gained('visionzip', 'spread'):.2f} pp，区间 {rng(con('visionzip: spread vs contiguous'))}"),
            minus(f"CDPruner {cell('cdpruner · uniform')['correct']} 条（{cell('cdpruner · uniform')['acc']:.2f}%），"
                  f"高 {gained('cdpruner', 'uniform'):.2f} pp，区间 {rng(con('cdpruner: uniform vs contiguous'))}；"
                  f"VisionZip {cell('visionzip · uniform')['correct']} 条（{cell('visionzip · uniform')['acc']:.2f}%），"
                  f"高 {gained('visionzip', 'uniform'):.2f} pp，区间 {rng(con('visionzip: uniform vs contiguous'))}"),
            minus(f"CDPruner 比打乱高 {true_minus('cdpruner', 'shuffle'):.2f} pp、比散布高 {true_minus('cdpruner', 'spread'):.2f} pp、"
                  f"比等距高 {true_minus('cdpruner', 'uniform'):.2f} pp；VisionZip 高 {true_minus('visionzip', 'shuffle'):.2f}、"
                  f"{true_minus('visionzip', 'spread'):.2f}、{true_minus('visionzip', 'uniform'):.2f} pp（区间都远离 0，见上表）"),
            minus(f"CDPruner 是 {part('cdpruner', 'tail')}%（尾部）、{part('cdpruner', 'shuffle')}%（打乱）、"
                  f"{part('cdpruner', 'spread')}%（散布）、{part('cdpruner', 'uniform')}%（等距），"
                  f"VisionZip 是 {part('visionzip', 'tail')}%、{part('visionzip', 'shuffle')}%、{part('visionzip', 'spread')}%、{part('visionzip', 'uniform')}%"),
            f"CDPruner 的小目标上是{each('cdpruner', small)}，大目标上是" + "、".join(
                f"{name} {rate('cdpruner', scheme, large):.1f}%" for name, scheme in zip(names, order)),
            f"VisionZip 的小目标上是" + "、".join(f"{name} {rate('visionzip', scheme, small):.1f}%" for name, scheme in zip(names, order))
            + "，大目标上是" + "、".join(f"{name} {rate('visionzip', scheme, large):.1f}%" for name, scheme in zip(names, order)),
            f"CDPruner 是 {sp_quartile('cdpruner')[0]:.1f}%、{sp_quartile('cdpruner')[1]:.1f}%、{sp_quartile('cdpruner')[2]:.1f}%、{sp_quartile('cdpruner')[3]:.1f}%，"
            f"VisionZip 是 {sp_quartile('visionzip')[0]:.1f}%、{sp_quartile('visionzip')[1]:.1f}%、{sp_quartile('visionzip')[2]:.1f}%、{sp_quartile('visionzip')[3]:.1f}%",
            minus("、".join(f"{label}（{con(f'{scheme}: cdpruner vs visionzip')['delta_pp']:+.2f} pp，区间 {rng(con(f'{scheme}: cdpruner vs visionzip'))}）"
                           for scheme, label in (("spread", "散布"), ("shuffle", "打乱"), ("uniform", "等距")) if scheme in higher)
                  + "下 CDPruner 较高"),
            # what the recorded traces say the layouts did, the same expressions for every scheme, and the rest
            # of the numbers the report quotes in prose
            f"{con('cdpruner: tail vs contiguous')['delta_pp']:.2f} / {con('visionzip: tail vs contiguous')['delta_pp']:.2f} pp",
            f"正确率最高的四格是 {sorted(c['acc'] for arm in arms for c in (cell(f'{arm} · true'), cell(f'{arm} · rpme')))[0]:.2f}%–"
            f"{sorted(c['acc'] for arm in arms for c in (cell(f'{arm} · true'), cell(f'{arm} · rpme')))[-1]:.2f}%，恰好是“位置由各 token 的原索引算出”为“是”的四格；"
            f"其余十二格都不超过 {max(cell(f'{arm} · {scheme}')['acc'] for arm in arms for scheme in broken + ('gap', 'contiguous')):.2f}%",
        ]
        stayed = lambda arm, scheme: cell(f"{arm} · {scheme}")["order"]
        out.append(f"CDPruner 的打乱有 {stayed('cdpruner', 'shuffle')['rows_with_a_token_at_its_own_position']}/955 条、"
                   f"VisionZip 的打乱有 {stayed('visionzip', 'shuffle')['rows_with_a_token_at_its_own_position']} 条至少留着一个 token 在原位；"
                   f"两臂各有 {stayed('cdpruner', 'shuffle')['tokens_at_own_position']} 个 token 留在原位（每臂 137,520 个）；"
                   f"散布是 {stayed('cdpruner', 'spread')['tokens_at_own_position']:,} 与 {stayed('visionzip', 'spread')['tokens_at_own_position']:,} 个，"
                   f"等距是 {stayed('cdpruner', 'uniform')['tokens_at_own_position']:,} 与 {stayed('visionzip', 'uniform')['tokens_at_own_position']:,} 个")
        for arm, name in (("cdpruner", "CDPruner"), ("visionzip", "VisionZip")):
            share = lambda scheme, sel: 100 * (rate(arm, scheme, sel) - rate(arm, "contiguous", sel)) / (rate(arm, "true", sel) - rate(arm, "contiguous", sel))
            gain = lambda scheme, sel: rate(arm, scheme, sel) - rate(arm, "contiguous", sel)
            out.append(minus(f"{name} 小目标上这四种布局比原方法高 "
                             f"{min(gain(x, small) for x in broken):.1f}–{max(gain(x, small) for x in broken):.1f} pp，"
                             f"相当于该组原位置增益的 {min(share(x, small) for x in broken):.0f}%–{max(share(x, small) for x in broken):.0f}%；"
                             f"大目标上高 {min(gain(x, large) for x in broken):.1f}–{max(gain(x, large) for x in broken):.1f} pp，"
                             f"相当于 {min(share(x, large) for x in broken):.0f}%–{max(share(x, large) for x in broken):.0f}%"))
            if arm in m["offset_matched"]:
                mm = m["offset_matched"][arm]
                a = mm["accuracy"]
                out.append(minus(f"{name} 在这 {mm['expressions']} 条上：原位置 {a['true']:.2f}%，RPME {a['rpme']:.2f}%，散布 {a['spread']:.2f}%，"
                                 f"等距 {a['uniform']:.2f}%，打乱 {a['shuffle']:.2f}%，尾部 {a['tail']:.2f}%，连续编号 {a['contiguous']:.2f}%；"
                                 f"RPME 比散布高 {mm['rpme_minus_spread']['delta_pp']:.2f} pp"
                                 f"（区间 {mm['rpme_minus_spread']['delta_95'][0]:.2f} 到 {mm['rpme_minus_spread']['delta_95'][1]:.2f}）"))
        widest = lambda sel: max(rate(arm, scheme, sel) - rate(arm, "contiguous", sel) for arm in arms for scheme in broken)
        out.append(minus(f"这四种布局的增益在小目标上最大是 {widest(small):.1f} pp，在大目标上最大是 {widest(large):.1f} pp"))
        paired_gap = [con(f"{scheme}: cdpruner vs visionzip")["delta_pp"] for scheme in ("true", "rpme")]
        out.append(minus(f"在位置对应时最大（{min(paired_gap):.0f}–{max(paired_gap):.0f} pp），位置不对应时是 {min(gaps):.0f}–{max(gaps):.0f} pp"))
        out.append(f"在位置对应时最大（{min(paired_gap):.0f}–{max(paired_gap):.0f} pp）")
        six = facts["diagnostics-analysis"]["refcoco"]["arms"]
        behind = [six[k]["restored"]["acc"] - cell("cdpruner · true")["acc"] for k in ("f144", "tokenpacker", "mqt")]
        out.append(f"低 {min(behind):.0f}–{max(behind):.0f} pp")
    six_units = ("diag-refcoco-cdpruner-shuffle", "diag-refcoco-visionzip-shuffle", "diag-refcoco-cdpruner-spread",
                 "diag-refcoco-visionzip-spread", "diag-refcoco-cdpruner-uniform", "diag-refcoco-visionzip-uniform")
    if all(u in r for u in six_units):
        six_hours = sum(a["gpu_hours"] for u in six_units for a in r[u]["attempts"])
        assert abs(l["gpu_hours_appended_units"] - six_hours) < 0.0006, (l["gpu_hours_appended_units"], six_hours)
        out += [f"合计 {l['gpu_hours_appended_units']:.3f} GPU·小时", f"到 18:33 为 {l['gpu_hours_before_appended_units']:.3f} GPU·小时",
                f"追加的六个对照单元（{l['gpu_hours_appended_units']:.3f} GPU·小时）"]
    first = [a for a in r["diag-refcoco-cdpruner"]["attempts"] if a["path"] in r["diag-refcoco-cdpruner"]["used_attempts"]]
    if first:
        out.append(f"它的 {first[0]['gpu_hours']:.3f} GPU·小时计入“进入验收”一列")
    # the anchor-only control (A1) against the true positions with the original contextual tokens, and the
    # totals that moved with it
    if ANCHORS in r and r[ANCHORS].get("anchors"):
        unit = r[ANCHORS]
        f, p = unit["anchors"]["features"], unit["anchors"]["paired"]
        c, ref, at = cell("visionzip · anchors"), cell("visionzip · true"), con("visionzip: anchors vs true")
        groups, _ = size_groups()
        correct = lambda scheme, sel: sum(i in set(cell(f"visionzip · {scheme}")["hit_ids"]) for i in sel)
        size = m["anchors"]["size"]
        delta = lambda name: 100 * (size[name]["anchors_correct"] - size[name]["reference_correct"]) / size[name]["expressions"]
        iou = unit["anchors"]["bootstrap"]["anchors_minus_reference"]["iou_delta_95"]
        lost = [con("visionzip: anchors vs contiguous"), con("visionzip: anchors vs vanilla")]
        formal = [a for a in unit["attempts"] if a["tag"] == "formal"]
        released = versions(facts)
        out += [
            f"锚点原特征是 {c['correct']} 条（{c['acc']:.2f}%），原位置是 {ref['correct']} 条（{ref['acc']:.2f}%）",
            minus(f"差 {at['delta_pp']:+.2f} pp，区间 {rng(at)}；错转对 {at['b_minus_a_wrong_to_right']}，对转错 "
                  f"{at['b_minus_a_right_to_wrong']}；回答改变 {p['all']['answers_changed']}/955 条"),
            minus(f"平均 IoU 由 {ref['iou']:.2f} 变为 {c['iou']:.2f}（{p['all']['iou_delta']:+.2f}，区间 {iou[0]:.2f} 到 {iou[1]:.2f}）"),
            f"两边都对的 {sum(v['both_right'] for v in m['anchors']['strata'].values())} 条",
            "、".join(f"{name} {correct('anchors', sel)} 条对 {correct('true', sel)} 条" for name, sel in groups)
            + "（差 " + "、".join(f"{delta(name):+.2f} pp".replace("-", "\u2212") for name, _ in groups) + "）",
            "、".join(f"{STRATUM[k]} {p[k]['anchors_correct']} 对 {p[k]['reference_correct']}"
                      for k in ("landscape", "portrait", "square") if k in p),
            minus(f"比原方法高 {lost[0]['delta_pp']:.2f} pp（区间 {above(lost[0])}），比 Vanilla 低 "
                  f"{-lost[1]['delta_pp']:.2f} pp（区间 {ab(lost[1])}）"),
            f"{f['contextual_changed']:,} 个上下文 token（共 {f['contextual_tokens']:,} 个）的特征发生了变化，"
            f"没有一条表达式的 24 个全部变化，最少的一条有 {f['fewest_changed_in_a_row']} 个变化",
            f"每条表达式有 {f['fewest_changed_in_a_row']}–{f['most_changed_in_a_row']} 个上下文 token 发生变化",
            f"只看发生变化的 {f['removed_term']['changed_tokens_only']['tokens']:,} 个 token，余弦平均 "
            f"{f['removed_term']['changed_tokens_only']['cosine_mean']:.3f}，去掉的均值项的模约为原 token 的 "
            f"{100 * f['removed_term']['changed_tokens_only']['norm_ratio_to_original']:.0f}%",
            f"被去掉的均值项的模是原上下文 token 的 {100 * f['removed_term']['norm_ratio_to_original']:.0f}%，"
            f"原上下文 token 与锚点原特征的余弦平均 {f['removed_term']['cosine_mean']:.3f}，最低 {f['removed_term']['cosine_min']:.3f}",
            f"锚点对照单元（{l['gpu_hours_anchor_unit']:.3f} GPU·小时）",
            f"约为原上限（12 GPU·小时）的 {l['gpu_hours'] / 12 * 100:.0f}%",
            f"13:51 到 {l['last']}", f"最后一次 GPU 尝试到 {l['last']} 结束",
            f"入口有 {len(released)} 个版本，其中 {sum('只有短跑' not in row for row in released)} 个进入过正式运行",
        ]
        test, regression = facts["anchors-selftest"]["units"][ANCHORS], facts.get("acceptance-regression") or {}
        out += [
            f"重述 {len(test['claims'])} 条断言（全部成立），并把 {len(test['mutations'])} 种故意写错逐行交给验收"
            f"（{sum(test['mutations'].values()):,} 次全部被报出）",
        ]
        if regression:
            added_only = sum(v["added_fields_only"] for kinds in regression["units"].values() for v in kinds.values())
            out.append(f"两版验收对 {regression['records']} 份记录的判定相同：{regression['identical']} 份逐字相同，"
                       f"{added_only} 份只多出后来加的字段，不同的 {len(regression['differing'])} 份")
        if formal:
            cards = "、".join(str(x) for x in formal[0]["cards"])
            out.append(f"{formal[0]['wall_minutes']:.1f} 分钟、{formal[0]['gpu_hours']:.3f} GPU·小时（{cards} 号卡）")
    if "cdpruner · uniform" in m["cells"]:
        out.append(f"只拿回 {round(100 * con('cdpruner: uniform vs contiguous')['delta_pp'] / con('cdpruner: true vs contiguous')['delta_pp'])}%")
    # the main table: the original methods as packed and on the standard UNC val, and the one cell of the run
    # report's summary table that rounds a four-decimal value a second time
    if "original-methods" in facts and "population" in facts:
        o, population = facts["original-methods"], facts["population"]
        packed = lambda arm: o["refcoco"]["arms"][arm]["scores"]["all_native"]["ACC@0.5"]
        restored = lambda arm: o["refcoco"]["arms"][arm]["scores"]["unc_unpadded"]
        hits = lambda arm: round(o["refcoco"]["arms"][arm]["correct"]["unc_unpadded"]["ACC@0.5"])
        docvqa = 100 * o["benchmarks"]["docvqa"]["arms"]["f144"]["score"]
        twice = decimal.Decimal(f"{docvqa:.4f}").quantize(decimal.Decimal("0.01"), rounding=decimal.ROUND_HALF_UP)
        out += [
            f"按原打包方式直接评分（Vanilla {packed('vanilla'):.2f}%、VisionZip {packed('visionzip'):.2f}%、CDPruner {packed('cdpruner'):.2f}%）",
            f"标准 UNC val 的 {population['expressions']:,} 条表达式（{population['images']:,} 张图）",
            f"原版 VisionZip 是 {restored('visionzip')['ACC@0.5']:.2f}%（{hits('visionzip'):,} 条），原版 CDPruner 是 "
            f"{restored('cdpruner')['ACC@0.5']:.2f}%（{hits('cdpruner'):,} 条），Vanilla 是 "
            f"{restored('vanilla')['ACC@0.5']:.2f}%（{hits('vanilla'):,} 条）",
            f"F144 是 {docvqa:.2f}%，运行报告总表里的 {twice} 是对四位小数值 {docvqa:.4f} 的再次舍入",
        ]
    return out


def quartiles(values):
    ordered = sorted(values)
    low = 0
    out = []
    for q in range(4):
        high = ordered[(q + 1) * (len(ordered) - 1) // 4] if q < 3 else max(ordered)
        out.append([i for i, x in enumerate(values) if low <= x <= high])
        low = high + 1
    return out


def bin_of(m, arm, scheme, lo, hi):
    """(the expressions whose mean offset in the cell lies in (lo, hi], that cell's accuracy on them, the
    accuracy of the true positions on the same expressions)."""
    cell = m["cells"][f"{arm} · {scheme}"]
    offset = cell["offset_positions_tenths"]
    sel = [i for i, x in enumerate(offset) if lo < x <= hi or (lo == 0 and x == 0)]
    true = set(m["cells"][f"{arm} · true"]["hit_ids"])
    return (sel, len(sel), 100 * sum(i in set(cell["hit_ids"]) for i in sel) / len(sel),
            100 * sum(i in true for i in sel) / len(sel))


def final_values(facts):
    """The strings that replace the report's 〔…〕 placeholders once every unit is accepted."""
    l, m, v = facts["ledger"], facts["refcoco-position-matrix"], facts["scienceqa-protocol-variants"]
    r, s = facts["refcoco"], facts["scienceqa"]
    floor = facts["floor_aborts"]
    con = lambda kind: next(x for x in m["contrasts"] if x["kind"] == kind)
    rng = lambda c: f"{c['delta_95'][0]:+.2f} 到 {c['delta_95'][1]:+.2f}".replace("-", "−")
    ab = lambda c: f"{-c['delta_95'][1]:.2f} 到 {-c['delta_95'][0]:.2f}"
    above = lambda c: f"{c['delta_95'][0]:.2f} 到 {c['delta_95'][1]:.2f}"
    out = {
        "〔N〕": str(facts["accepted_count"]),
        "RefCOCO 的 CDPruner 〔R1〕、VisionZip 〔R2〕，ScienceQA 补边 〔S1〕。":
            f"RefCOCO 的 CDPruner {r['diag-refcoco-cdpruner-control']['same_session_control']['identical']}/955、"
            f"VisionZip {r['diag-refcoco-visionzip-control']['same_session_control']['identical']}/955，"
            f"ScienceQA 补边 {s['diag-scienceqa-vanilla-pad']['identity']['same_answer_as_archive']:,}/1,750。",
        "CDPruner 原位置 〔C1〕，VisionZip RPME 〔C2〕，ScienceQA 裁剪 〔C3〕。":
            f"CDPruner 原位置 {m['identity']['cdpruner · true']['same_answer']}/955，"
            f"VisionZip RPME {m['identity']['visionzip · rpme']['same_answer']}/955，"
            f"ScienceQA 裁剪 {v['identity']['crop_sdpa_recheck']['same_answer']:,}/1,750。",
        "〔结束时间〕": l["last"],
        "〔台账时间〕": f"{l['first']} 到 {l['last']}",
        "〔合计〕": f"{l['gpu_hours']:.3f} GPU·小时，约为原上限（12 GPU·小时）的 {l['gpu_hours'] / 12 * 100:.0f}%",
        "〔结束〕": l["last"],
        "〔中止次数〕": str(len(floor)),
        "〔补中止〕": str(sum(1 for n in floor if n.startswith("formal"))),
        "〔补短跑中止〕": str(sum(1 for n in floor if n.startswith("formal-pre"))),
        "〔补正式中止〕": str(sum(1 for n in floor if n.startswith("formal-1"))),
        "其中第一轮 18 次短跑": f"其中第一轮 {sum(1 for n in floor if n.startswith('smoke'))} 次短跑",
    }
    tail_v = m["cells"].get("visionzip · tail")
    if tail_v is not None:
        c = con("visionzip: tail vs contiguous")
        out["VisionZip 是〔VZ 尾部〕"] = f"VisionZip 是 {tail_v['correct']} 条（{tail_v['acc']:.2f}%）"
        out["〔VZ 尾部读数〕"] = (f"VisionZip 是 {tail_v['correct']} 条（比原方法高 {c['delta_pp']:.2f} pp，区间 {above(c)}），"
                                 f"比原位置低 {con('visionzip: true vs tail')['delta_pp']:.2f} pp（区间 {above(con('visionzip: true vs tail'))}）。")
    if "cdpruner · tail" in m["cells"]:
        out["仍比原位置低 42.83 pp；"] = (f"仍比原位置低 {con('cdpruner: true vs tail')['delta_pp']:.2f} pp"
                                       f"（区间 {above(con('cdpruner: true vs tail'))}）；")
    return out


def resolve(path):
    """Write the final values into the report's placeholders; refuses while a unit is still missing."""
    text = path.read_text()
    facts = load()
    if facts["refcoco-position-matrix"]["cells_not_run_yet"]:
        raise SystemExit(f"cells not run yet: {facts['refcoco-position-matrix']['cells_not_run_yet']}")
    for old, new in final_values(facts).items():
        if text.count(old) != 1:
            raise SystemExit(f"placeholder {old!r} found {text.count(old)} times")
        text = text.replace(old, new)
    path.write_text(text)
    print("placeholders left:", re.findall(r"〔[^〕]*〕", text))


MARK, CLOSE = "<!-- table:{} -->", "<!-- /table:{} -->"


def blocks(text):
    """(name, first data line, end line) of every marked block. A block is the opening mark, two table-head
    lines that stay as written, the generated data rows, the closing mark."""
    lines = text.split("\n")
    for i, line in enumerate(lines):
        found = re.fullmatch(r"<!-- table:(\w+) -->", line.strip())
        if found:
            end = next(j for j in range(i, len(lines)) if lines[j].strip() == CLOSE.format(found.group(1)))
            yield found.group(1), i + 3, end


def fill(path):
    """Replace the data rows of every marked block with the generated ones."""
    text = path.read_text()
    lines = text.split("\n")
    tables = all_tables(load())
    for name, start, end in reversed(list(blocks(text))):
        if name not in tables:
            raise SystemExit(f"unknown table {name}")
        if not (lines[start - 2].startswith("|") and lines[start - 1].startswith("|")):
            raise SystemExit(f"table {name}: the two lines after its mark must be the table head")
        lines[start:end] = tables[name]
    path.write_text("\n".join(lines))


def check(path):
    text = path.read_text()
    lines, facts, problems = text.split("\n"), load(), []
    tables = all_tables(facts)
    names = []
    for name, start, end in blocks(text):
        names.append(name)
        if lines[start:end] != tables[name]:
            problems.append(f"table {name}: report rows differ from the record "
                            f"(report {len(lines[start:end])} rows, record {len(tables[name])} rows)")
        if name in TABLE_HEADS and lines[start - 2:start] != TABLE_HEADS[name]:
            problems.append(f"table {name}: its head lines differ from the ones held in TABLE_HEADS "
                            f"(the head says which split and scoring each column uses)")
    missing = [name for name in tables if name not in names]
    problems += [f"table {name} is not in the report" for name in missing]
    for sentence in prose(facts):
        if sentence not in text:
            problems.append(f"sentence not found: {sentence}")
    body = text.split("## 8. 审查记录")[0]  # section 8 quotes the withdrawn statements on purpose
    for stale in ("默认 `--temperature 0.2`（采样）", "约 58%", "量级一致", "`primary-code`", "靠近约",
                  "增益来自每个视觉 token 各自对应原 patch 的位置", "只在位置正确时才显现", "用最终版代码重跑", "后三张卡只要求",
                  "合并的上下文 token 起多大作用、上下文 token 的索引约定有没有影响，本诊断没有分离", "下一步（研究者 2026-12-06 晚授权）",
                  "15:11 之前的四个版本只在短跑里启动过", "入口有 11 个版本", "入口的 11 个版本",
                  "不是定位更难的原因", "基本不来自", "A1 排除了", "最多占 2.8 pp", "原上下文 token 的 65%", "原特征本来就是锚点自身。",
                  "对定位的净贡献都很小", "该文件不在入口的执行路径上", "逐份相同（32 份，在临时目录里做", "10,505", "11 种故意写错",
                  "差距不来自上下文 token 的聚合项",
                  "没有证据表明把别处的图像信息混进这 24 个位置让模型更难定位",
                  "3. 主结果不变：", "，均为未提交文件", "未 commit、未 push"):
        if stale in body:
            problems.append(f"withdrawn statement still present before section 8: {stale}")
    # every table row has as many cells as its head
    for name, start, end in blocks(text):
        cells = lines[start - 2].count("|")
        odd = [lines[i][:60] for i in range(start, end) if lines[i].count("|") != cells]
        problems += [f"table {name}: a row does not have the {cells - 1} cells of its head: {row!r}" for row in odd]
    # full hashes and 8-digit prefixes quoted in the report must be pinned somewhere in the workspace: a
    # diagnostics file or record, the accepted sources, the run and audit reports, or a formal plan file
    known = set(facts["files"].values()) | set(facts["records"].values())
    here = Path(__file__).resolve().parent
    pinned = (list(common.RECORDS.glob("*.json")) + list(here.glob("*.py"))
              + [common.RECORDS.parent.parent / name for name in ("assets.py", "RUN-REPORT-GPU39.md", "BENCHMARK-AUDIT-GPU39.md")]
              + [common.INPUTS / "refcoco" / f"plan-{arm}.json" for arm in ("cdpruner", "visionzip")]
              + [common.INPUTS / "scienceqa" / "plan.json"])
    hex_string = re.compile("(?<![0-9a-f])[0-9a-f]{16,64}(?![0-9a-f])")
    for path in pinned:
        if path.exists():
            known |= set(hex_string.findall(path.read_text(errors="replace")))
            known.add(hashlib.sha256(path.read_bytes()).hexdigest())
    for name in ("baseline_entry.py", "operators.py", "assets.py"):
        known.add(hashlib.sha256((common.RECORDS.parent.parent / name).read_bytes()).hexdigest())
    for info in list(facts["refcoco"].values()) + list(facts["scienceqa"].values()):
        known |= {h for a in info["attempts"] for h in a["code"].values()}
    for prefix in set(re.findall("(?<![0-9a-zA-Z])([0-9a-f]{8})(?:…|`)", text)):
        if len(prefix) == 8 and not prefix.isdigit() and not any(h.startswith(prefix) for h in known):
            problems.append(f"hash prefix not found in any record: {prefix}")
    problems += [f"abbreviated hash of unexpected length: {short}…" for short in set(re.findall("(?<![0-9a-zA-Z])([0-9a-f]{7})…", text))]
    for commit in set(re.findall("(?<![0-9a-f])([0-9a-f]{40})(?![0-9a-f])", text)):
        if commit not in known:
            problems.append(f"commit or revision quoted in the report is pinned nowhere else: {commit}")
    for name, quoted in list(facts["files"].items()) + list(facts["records"].items()):
        path = (common.RECORDS.parent if name in facts["files"] else common.RECORDS) / name
        if not path.exists() or hashlib.sha256(path.read_bytes()).hexdigest() != quoted:
            problems.append(f"record is stale: {name} changed after report-facts.json was written (run diag_facts.py, then --fill)")
    for unit, info in list(facts["refcoco"].items()) + list(facts["scienceqa"].items()):
        if info.get("accepted") and not (Path(info["accepted"])).exists():
            problems.append(f"accepted attempt path missing: {info['accepted']}")
    return problems


def main(argv):
    if len(argv) == 2 and argv[0] == "--fill":
        return fill(Path(argv[1])) or 0
    if len(argv) == 2 and argv[0] == "--resolve":
        return resolve(Path(argv[1])) or 0
    if len(argv) == 2 and argv[0] == "--check":
        problems = check(Path(argv[1]))
        print("\n".join(problems) or f"{Path(argv[1]).name}: tables and sentences agree with records/report-facts.json")
        return 1 if problems else 0
    if argv:
        raise SystemExit(__doc__)
    facts = load()
    for name, rows in all_tables(facts).items():
        print(f"## {name}")
        print("\n".join(rows))
    order = facts["diagnostics-analysis"]["refcoco"]["order_and_positions"]
    print("## bins", json.dumps(order["by_prompt_length_bin"], ensure_ascii=False))
    print("## halves", json.dumps({h: {k: v for k, v in order["by_prompt_length_half"][h].items() if k != "arms"}
                                   for h in order["by_prompt_length_half"]}, ensure_ascii=False))
    print("## ledger_units", json.dumps(facts["ledger"]["units"], ensure_ascii=False))
    print("## prose", json.dumps(prose(facts), ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
