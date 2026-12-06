"""Rebuild the venue audit using only the published evidence tables (Python 3.10+)."""
import argparse
import hashlib
import json
import sys
from collections import Counter
from datetime import date
from itertools import combinations
from statistics import mean, median
import os
from pathlib import Path
from urllib.parse import urlparse

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
LOCAL = Path(os.environ.get("MLLM_ROOT", ROOT.parents[3] / "MLLM")) / "maintenance/research/visual-token-compression-research/data/papers.jsonl"
UNKNOWN = {"unknown", "not-inspected", "unverified", "", "unclear"}
BUCKETS = ["01-pruning-selection", "02-merging-clustering", "03-pooling-aggregation",
           "04-resampling-latent", "05-transform-coding", "06-hybrid", "07-input-acquisition", "08-analysis-benchmark"]
FRONT = {"vision_encoder", "pre_projector", "projector"}
VENUES = ["ICCV", "CVPR", "ECCV", "ICLR", "ICML", "NEURIPS"]
DEEP = ["theory_level", "vision_structure_explicit", "vision_structure_detail",
        "has_counterintuitive_diagnosis", "module_count_bucket", "teaser_fig1_type",
        "has_visual_qualitative_evidence", "hardware_accounting_level", "flash_attn_compatible_reported",
        "backbone_generation"]
VOCAB = {
    "modality_scope": {"image_only","both_image_and_video","video_only","3d_or_other"},
    "compression_location": FRONT | {"post_projector","llm_layers","kv_cache","multi_stage","input_preprocessing","na_non_compressor"},
    "training_requirement": {"training_free","calibration_only","projector_only_tuning","compressor_training","end_to_end_finetuning","rl_or_post_training","mixed_modes"},
    "contribution_role": {"method","mixed","analysis_diagnosis","benchmark_evaluation"},
}


def read(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8-sig").splitlines() if line.strip()]


def unique(rows, key):
    counts = Counter(r[key] for r in rows)
    if any(n != 1 for n in counts.values()):
        raise ValueError(f"Repeated {key}: {[v for v, n in counts.items() if n > 1]}")


def validate(rows, venue):
    unique(rows, "paper_id")
    unique(rows, "official_url")
    for r in rows:
        for field, allowed in VOCAB.items():
            if r[field] not in allowed | {"not-inspected"}:
                raise ValueError(f"Invalid {field} in {r['paper_id']}")
        if r["venue"] != venue or r["primary_operator_bucket"] not in BUCKETS + ["not-inspected"]:
            raise ValueError(f"Invalid venue or bucket: {r['paper_id']}")
        if r["tier"] not in {"Oral", "Highlight", "Poster", "unverified"}:
            raise ValueError(f"Unknown tier: {r['paper_id']}")
        if r["tier"] in {"Oral", "Highlight"}:
            host = urlparse(r["tier_source_url"]).hostname
            if host not in {"iccv.thecvf.com", "eccv.ecva.net", "www.ecva.net"}:
                raise ValueError(f"Unverified official tier: {r['paper_id']}")
        if r["reading_status"] == "screened":
            if r["evidence_grade"] != "abstract-only" or any(r[k] != "not-inspected" for k in DEEP):
                raise ValueError(f"Deep code without body evidence: {r['paper_id']}")
        elif r["reading_status"] not in {"partial", "read"} or r["evidence_grade"]!="primary-paper" or not r["evidence_locators"]:
            raise ValueError(f"Missing body locator: {r['paper_id']}")
        if bool(r["arxiv_v1_date"]) != bool(r["arxiv_id"]):
            raise ValueError(f"Unpaired arXiv evidence: {r['paper_id']}")
        if r["arxiv_v1_date"]:
            date.fromisoformat(r["arxiv_v1_date"])


def normalize_local(r):
    r = dict(r)
    # Pool tiers encode image evidence or transferability. Negative image evidence
    # cannot be inferred from 'idea-only' or 'transferable'.
    t = r["pool_tier"]
    r["modality_scope"] = {"both": "both_image_and_video", "image-only": "image_only"}.get(t, "not-inspected")
    if r["contribution_role"] == "diagnostic":
        r["contribution_role"] = "analysis_diagnosis"
    return r


def narrow(rows):
    return [r for r in rows if r["primary_operator_bucket"] in BUCKETS[:6]]


def pct(n, d):
    return f"{n}/{d} ({100*n/d:.1f}%)" if d else "— (0 可判)"


def effect(a, b, key):
    x, y = (Counter(r[key] for r in rows if r[key] not in UNKNOWN) for rows in [a, b])
    if not x or not y:
        return "—"
    return f"{sum(abs(x[k]/x.total()-y[k]/y.total()) for k in x.keys()|y.keys())/2:.3f}"


def md_table(header, rows):
    return ["| " + " | ".join(map(str, r)) + " |" for r in [header, ["---"]*len(header), *rows]]


def arxiv_bucket(r):
    month = (r["arxiv_v1_date"] or "")[:7]
    if not month:
        return "未知"
    if month <= "2024-09":
        return "≤2024-09"
    if month <= "2025-01":
        return "2024-10 至 2025-01"
    if month <= "2025-04":
        return "2025-02 至 2025-04"
    return "≥2025-05"


def build():
    rows = read(DATA/"iccv2025-vtc.jsonl") + read(DATA/"eccv2026-vtc.jsonl")
    local = read(LOCAL)
    unique(local, "research_id")
    rows.extend(normalize_local(r) for r in local)
    by = {v: [r for r in rows if r["venue"]==v] for v in VENUES}
    for v in ["ICCV", "ECCV"]:
        validate(by[v], v)
    funnel = json.loads((DATA/"funnel.json").read_text(encoding="utf-8-sig"))
    lines = ["# 六会 VTC 文献统计", "", "Tier 1 · 冻结采集批次 2026-11-29。以下计数为 local-measurement，来源为各表注明的公开目录或既有参考库。", "",
             "## 采集分母", ""]
    fr = []
    for f in funnel:
        if f["venue"] in {"ICCV", "ECCV"} and len(by[f["venue"]]) != f["kept"]:
            raise ValueError("Corpus and funnel disagree: " + f["venue"])
        fr.append([f["venue"], f["total"], f["hits"], f["kept"], pct(f["kept"],f["total"]) if isinstance(f["total"],int) else "—", f["source"]])
    lines += md_table(["目录／轨道", "公开整表", "粗筛", "纳入", "占目录", "口径与来源"],fr)
    negative = read(DATA/"negatives-pool.jsonl")
    unique(negative, "id")
    for r in negative:
        if not r["sampled"] or r["status"] == "findings":
            continue
        if r["reply_coverage"]=="pending":
            raise ValueError(f"Pending sampled forum: {r['id']}")
        notes = [note for kind in ("reviews","meta_reviews","decisions","withdrawals") for note in r.get(kind,[])]
        unique(notes, "id")
        if any(n["forum"]!=r["id"] or not n["content"] for n in notes):
            raise ValueError(f"Review identity mismatch: {r['id']}")
    decisions = read(DATA/"negative-decisions.jsonl")
    unique(decisions, "id")
    coverage = json.loads((DATA/"negative-coverage.json").read_text(encoding="utf-8-sig"))
    if any(d["relevance"]=="not_screened" for d in decisions):
        raise ValueError("Unscreened negative candidates")
    ntable = []
    for cohort in coverage:
        key = cohort["cohort"],cohort["status"]
        raw = [r for r in decisions if (r["cohort"],r["status"])==key]
        if len(raw)!=cohort["matches"]:
            raise ValueError(f"Shortlist and ledger differ: {key}")
        ntable.append([" / ".join(key),cohort["rows"],cohort["handoff_regex_matches"],len(raw),
                       sum(r["relevance"]=="strict_vtc" for r in raw),sum(r["sampled"] for r in raw)])
    lines += ["","### Findings 与公开评审目录",""] + md_table(["来源／状态","可见目录","原式","扩展粗筛","狭义纳入","抽样"],ntable)
    lines += ["","[Findings 2025 征稿](https://iccv25-findings.github.io/)允许 ICCV 撤稿、拒稿和 ICML 拒稿。NeurIPS 拒稿能见度受公开选择影响，表中的零只说明公开索引结果。逐项决定及未决原因见 [语义台账](data/negative-decisions.jsonl)。"]
    lines += ["", "粗筛规则和逐条语义决定见 data/ 下各来源的筛选台账。占目录仅描述这套检索规则的产出。评审公开性、字段覆盖和纳入范围随来源改变。", "",
              "## C2 六会并列", "", "位置、训练和模态采用狭义 01–06；贡献角色和主桶采用全池。分母包含该口径的未知项。相邻的 07 输入获取与 08 分析会影响全池组成。四会库冻结为 "
              + f"{len(local)} 篇，SHA-256 \x60{hashlib.sha256(LOCAL.read_bytes()).hexdigest()}\x60。", ""]
    feature_rows = [["全池 / 狭义", *[f"{len(by[v])} / {len(narrow(by[v]))}" for v in VENUES]]]
    groups = [("位置", "compression_location", [("前端合计", FRONT), *[(k,{k}) for k in ["vision_encoder","pre_projector","projector","llm_layers","kv_cache","multi_stage","post_projector","input_preprocessing"]],("未知",UNKNOWN)],True),
              ("模态", "modality_scope", [(k,{k}) for k in ["image_only","both_image_and_video","video_only","3d_or_other"]]+[("未知",UNKNOWN)],True),
              ("贡献","contribution_role",[(k,{k}) for k in ["method","mixed","analysis_diagnosis","benchmark_evaluation"]]+[("未知",UNKNOWN)],False),
              ("训练","training_requirement",[(k,{k}) for k in ["training_free","calibration_only","projector_only_tuning","compressor_training","end_to_end_finetuning","rl_or_post_training","mixed_modes"]]+[("未知",UNKNOWN)],True),
              ("主桶","primary_operator_bucket",[(k,{k}) for k in BUCKETS]+[("未知",UNKNOWN)],False)]
    for label, key, values, limited in groups:
        for name, accepted in values:
            line = [f"{label} · {name}"]
            for v in VENUES:
                cohort = narrow(by[v]) if limited else by[v]
                line.append(pct(sum(r[key] in accepted for r in cohort),len(cohort)))
            feature_rows.append(line)
    lines += md_table(["指标",*VENUES],feature_rows)
    lines += ["", "四会旧库 M1.4 仅直接转换 image-only 和 both。already-image、transferable、idea-only 记录的是图像证据来源或可迁移性，暂不强行赋模态。图像任务没有 Video 标签也不足以排除单独的 3D 输入。", "",
              "### H1 分布距离", "", "总变差距离 TV ∈ [0,1]，0 表示可判类别在该切片的占比相同。逐轴排除未知，合并组按论文数加权。只描述选定池，会议、年份、检索与编码人员均可能混杂。", ""]
    tv = []
    for name, key, use_narrow in [("狭义位置","compression_location",True),("全池主桶","primary_operator_bucket",False),("全池贡献","contribution_role",False),("狭义贡献（敏感性）","contribution_role",True),("狭义主桶（敏感性）","primary_operator_bucket",True)]:
        samples = [narrow(by[v]) if use_narrow else by[v] for v in VENUES]
        ic,cv,ec,i,m,n = samples
        tv.append([name,effect(ic,cv,key),effect(ic+cv,i+m+n,key),effect(ic,ec,key)])
    lines += md_table(["轴", "ICCV↔CVPR", "ICCV+CVPR↔ML 三会", "ICCV↔ECCV"],tv)
    old_analysis = sum(r["primary_operator_bucket"]==BUCKETS[-1] for r in local)
    lines += ["", f"全池贡献轴存在有方向的纳入差异。08 分析与评测桶在 ICCV、ECCV 分别为 0/{len(by['ICCV'])}、0/{len(by['ECCV'])}，旧四会为 {old_analysis}/{len(local)}。"
              "例如 ICCV 的 HRScene 研究高分辨率区域利用，因未直接比较压缩器而列为邻近；旧 CVPR 切片将多图拼图诊断纳入 08。"
              "这会改变全池贡献角色和主桶分布；共同的 01–06 口径下，三个轴均未呈现 H1 所预期的距离排序。"
              "[ICCV 筛选理由](data/iccv2025-screen-decisions.jsonl) · [CVPR 拼图诊断正文](https://openaccess.thecvf.com/content/CVPR2026/papers/Zhu_Will_Multimodal_Models_Be_Dazzled_by_Multi-Image_Visual_Puzzles_CVPR_2026_paper.pdf)"]
    lines += ["", "### H3 狭义压缩的展示层级与位置", "",
              "H3 给前端的定义仅含视觉编码器与投影前，M1.1 的前端合计还包括 projector。层内或 KV 操作也可能利用二维空间；这里只核可识别的位置。", ""]
    pos = []
    partitions = [("视觉编码器／投影前", {"vision_encoder","pre_projector"}),
                  ("层内／KV", {"llm_layers","kv_cache"}),
                  ("其余已知", {"projector","post_projector","multi_stage","input_preprocessing"}),
                  ("未知", UNKNOWN)]
    for label, locations in partitions:
        selected = [r for r in narrow(by["ICCV"]) if r["compression_location"] in locations]
        pos.append([label,len(selected),sum(r["tier"]=="Poster" for r in selected),
                    pct(sum(r["tier"] in {"Highlight","Oral"} for r in selected),len(selected))])
    lines += md_table(["ICCV 2025 位置", "录用池样本","Poster","高层展示占比"],pos)
    lines += ["", "## C4 跨届漂移", "", "M4.1 的旧底座限定为本方法只在固定 576-token LLaVA-1.5 测试。M4.3 的 0 级仅有 token 或 FLOPs；单报总体时间、峰值总显存或流式 FPS 的证据另列。M1.3 任一密集任务命中计 1。每列使用逐项可判分母。", ""]
    checks = read(DATA/"c4-spotchecks.jsonl")
    unique(checks, "id")
    drift = []
    for v in ["ICCV","CVPR","ECCV"]:
        group = [r for r in checks if r["venue"]==v]
        field = "research_id" if v == "CVPR" else "paper_id"
        ordered = sorted(narrow(by[v]), key=lambda r: hashlib.sha256(("C4v1|" + r[field]).encode()).hexdigest())
        if {r["id"] for r in group} != {r[field] for r in ordered[:6]}:
            raise ValueError(f"C4 sample drift for {v}")
        hw = [r["hardware"] for r in group if r["hardware"] not in {"not-applicable","not-inspected"}]
        legacy = [r["legacy_only"] for r in group if isinstance(r["legacy_only"],bool)]
        tasks = [r["dense"] for r in group if isinstance(r["dense"],bool)]
        drift.append([v,len(group),pct(sum(legacy),len(legacy)),pct(hw.count("0"),len(hw)),
                      pct(sum(t in {"2","3"} for t in hw),len(hw)),pct(sum(tasks),len(tasks))])
    lines += md_table(["截稿序列","正文子样本","仅旧底座","仅 token/FLOPs","M4.3≥2","密集任务"],drift)
    lines += ["", "各届从狭义 01–06 取 SHA-256('C4v1|' + 稳定论文 ID) 升序前六篇。ICCV、ECCV 来自完整目录漏斗，CVPR 来自既有四会切片。M4.3≥2 仅计正文已核的完整指标组合，例如总体显存不能代替 KV 字节。其他墙钟边界保留原指标；适用性不足、另见补充材料而本轮未核都排除。样本内比例无法确定 ICCV 2027 的拒稿阈值。", ""]
    index = {r.get("research_id", r.get("paper_id")):r for r in rows}
    proof = []
    for r in checks:
        src = index[r["id"]]
        link = src.get("official_pdf_url") or src.get("pdf_url") or src["official_url"]
        proof.append([f"[{r['id']}]({link})",r["locator"], r["note"]])
    lines += md_table(["C4 正文样本","核查位置（PDF 页）","可核证据与边界"],proof)
    lines += ["",
              "## WP4 预印本公开时间", "", "主表四个互斥月份桶。Highlight 和 Oral 分开计；层级不可判的条目排除出层级分母。已核完整底座清单的条目才进入底座数均值。", ""]
    inspected = read(DATA/"wp2-coding.jsonl")
    unique(inspected, "paper_id")
    selection = read(DATA/"wp2-selection.jsonl")
    if {r["paper_id"] for r in selection} != {r["paper_id"] for r in inspected}:
        raise ValueError("WP2 selected and inspected sets differ")
    for row in inspected:
        if (row["reading_status"] not in {"partial","read"} or row["evidence_grade"]!="primary-paper"
                or not row["fig1_render_inspected"] or not row["evidence_locators"]):
            raise ValueError(f"Missing primary inspection: {row['paper_id']}")
    deep = {r["paper_id"]:r for r in inspected if r["evidence_grade"]=="primary-paper"
            and r["reading_status"] in {"partial","read"} and r["backbones_complete"] and r["backbones_applicable"]}
    timeline = []
    random_groups = {}
    for name in ["≤2024-09","2024-10 至 2025-01","2025-02 至 2025-04","≥2025-05","未知"]:
        g = [r for r in by["ICCV"] if arxiv_bucket(r)==name]
        tiers = [r["tier"] for r in g if r["tier"]!="unverified"]
        hosts = [len(deep[r["paper_id"]]["backbones"]) for r in g if r["paper_id"] in deep]
        random_hosts = [len(deep[r["paper_id"]]["backbones"]) for r in g if r["paper_id"] in deep
                        and deep[r["paper_id"]]["panel"]=="iccv-poster-random"]
        random_groups[name] = random_hosts
        def summary(values):
            return f"{mean(values):.2f} / {median(values):g} (n={len(values)})" if values else "— (n=0)"
        timeline.append([name,len(g),pct(tiers.count("Highlight"),len(tiers)),pct(tiers.count("Oral"),len(tiers)),summary(hosts),summary(random_hosts)])
    lines += md_table(["v1 月份","篇数","Highlight","Oral","宿主配置均值 / 中位数","仅随机 Poster"],timeline)
    lines += ["", "按稳定 ID 连接 [WP2 正文编码](data/wp2-coding.jsonl)。尺寸、词表和自建宿主变体按主文配置各计一次；同家族可占多项。仅随机海报列排除了定点海报和所有高展示项。未逐一核全实验矩阵的任务数、预算数与交叉覆盖，两组有选择性缺测，均值比较只描述已核子样本。"]
    a, b = (random_groups[k] for k in ("2024-10 至 2025-01","2025-02 至 2025-04"))
    values = a+b
    gaps = [abs(sum(first)/len(a)-(sum(values)-sum(first))/len(b))
            for first in combinations(values,len(a))]
    observed = abs(mean(a)-mean(b))
    p = sum(gap>=observed-1e-12 for gap in gaps)/len(gaps)
    lines += ["",f"两整月组在有完整宿主清单的随机海报中的均数差为 {mean(a)-mean(b):.2f} 个配置，"
              f"固定组大小穷举 {len(gaps)} 种日期标签分派的双侧描述性置换 p={p:.3f}。该计算假设标签可交换，未控制算子、模态或日期缺测。"]
    dated = [r["arxiv_v1_date"] for r in by["ICCV"] if r["arxiv_v1_date"]]
    early = sum("2024-09-07" <= d <= "2025-01-07" for d in dated)
    missing = len(by["ICCV"]) - len(dated)
    lines += ["",f"H6 的精确日历窗（2025-03-07 提前 2–6 个自然月，含端点）覆盖 {pct(early,len(dated))}。另有 {missing} 篇日期未知；对全部录用样本赋予两种极端情形，区间为 {pct(early,len(by['ICCV']))} 至 {pct(early+missing,len(by['ICCV']))}。此窗区别于上表的整月桶。预印本公开时间无法识别先前投稿、被拒或首次投稿。", "",
              "[ICCV 2025 官方截稿日](https://iccv.thecvf.com/Conferences/2025/Dates) · [ICCV 2027 官方日期页](https://iccv.thecvf.com/Conferences/2027/Dates)", "",
              "## 复算", "", "在本目录运行 \x60python scripts/analyze_taste.py --check\x60 逐字校验。省略参数输出 Markdown，传入 \x60--write\x60 更新本报告。"]
    codings = read(DATA/"wp3-coding.jsonl")
    unique(codings, "id")
    sampled = {r["id"]:r for r in negative if r["sampled"]}
    if set(sampled)!={r["id"] for r in codings}:
        raise ValueError("WP3 selection differs from coded sample")
    for r in codings:
        raw = sampled[r["id"]]
        if r["status"] != raw["status"]:
            raise ValueError(f"WP3 status mismatch: {r['id']}")
        if r["status"]=="findings":
            if r["literature_status"] not in {"partial","read"} or not r["locator"]:
                raise ValueError(f"Findings paper with no body locator: {r['id']}")
            continue
        for key, refs in [("reviews",r["reviews_read"]),("meta_reviews",r["meta_read"]),("decisions",r["decisions_read"])]:
            if {n["id"] for n in raw[key]}!={n["id"] for n in refs}:
                raise ValueError(f"WP3 {key} coverage mismatch: {r['id']}")
        for key, refs in [("reviews",r["coded_review_objections"]),("meta_reviews",r["coded_ac_decision_reasons"])]:
            if not {n["id"] for n in refs.values()} <= {n["id"] for n in raw[key]}:
                raise ValueError(f"WP3 attribution mismatch: {r['id']}")
    rejects = [r for r in codings if r["status"]=="reject"]
    lines += ["", "### WP3 拒稿内按投稿去重的计数", "",
              "每份投稿每种理由至多计一次，同一投稿可有多种理由。AC 列须能回到对应的元评审。", ""]
    counts = []
    for k in range(1,11):
        code = f"K{k:02}"
        counts.append([code,*[pct(sum(code in r[key] for r in rejects),len(rejects))
                              for key in ["coded_review_objections","coded_ac_decision_reasons"]]])
    lines += md_table(["理由","审稿人提及","AC 负因"], counts)
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--write", action="store_true")
    mode.add_argument("--check", action="store_true")
    args = parser.parse_args()
    report = build()
    output = ROOT / "archive" / "STATS-REPORT.md"
    if args.check:
        if output.read_text(encoding="utf-8") != report:
            sys.exit("Report differs from current inputs")
        print("PASS: venue statistics match the published report")
    elif args.write:
        output.write_bytes(report.encode("utf-8"))
    else:
        sys.stdout.buffer.write(report.encode("utf-8"))
