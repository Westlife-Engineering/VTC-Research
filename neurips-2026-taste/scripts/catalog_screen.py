"""Apply the NeurIPS 2026 manual scope decisions and audit the screening funnel."""

import argparse
from collections import Counter
import csv
import json
from pathlib import Path
import re

from catalog_build import ABSTRACT_URL, SCHEDULE_URL, STUDY, read_jsonl


SCOPES = {"core", "adjacent", "exclude"}
SCREENED_TOPIC = "Computer Vision->Vision Models & Multimodal"
FULLTEXT_CHECKS = {
    155661: ("https://arxiv.org/pdf/2607.28627v2", "PDF pp.5–6 Figures 3–4"),
    155277: ("https://arxiv.org/html/2611.05742v1", "Section 4.2 Table 5 and Appendix B Visual QA"),
    153622: ("https://arxiv.org/html/2605.11723v1", "Section 3.4, Two-turn Inference Strategy"),
    149669: ("https://arxiv.org/pdf/2512.02458v2", "PDF pp.6–7 Figure 4 and Equation 1"),
    149786: ("https://arxiv.org/pdf/2610.29174v1", "PDF pp.3, 9, Local Evidence Verifier and cropped comparisons"),
    149868: ("https://arxiv.org/pdf/2609.38177v1", "PDF p.1, summary tokens appended after image tokens"),
    150587: ("https://arxiv.org/pdf/2601.15356v6", "PDF pp.4, 18–19, context-aware probing and crop tool"),
    151385: ("https://arxiv.org/pdf/2605.20342v3", "PDF pp.2, 9, parallel temporal crops"),
    152176: ("https://arxiv.org/pdf/2611.04554v1", "PDF pp.4–5, interval selection and fixed within-window frame sampling"),
    152183: ("https://arxiv.org/pdf/2609.04802v3", "PDF p.5 Section 3.4, visual anchors and adaptive keyframes"),
    152333: ("https://arxiv.org/pdf/2607.08024v1", "PDF pp.2–3, visual thoughts in the reasoning trace"),
    154683: ("https://arxiv.org/pdf/2606.12830v2", "PDF pp.5, 9, 20, image_crop and related tools"),
    154838: ("https://arxiv.org/pdf/2605.09693v1", "PDF pp.1, 3, visual thoughts per action"),
    155833: ("https://arxiv.org/pdf/2610.10390v1", "PDF pp.4–5, region-based geometric feature sampling"),
    150712: ("https://arxiv.org/pdf/2510.12793v2", "PDF p.6 Table 2 and p.11 Table 6"),
    151196: ("https://arxiv.org/pdf/2605.18109v1", "PDF p.20 Appendix C.4 and Table 5"),
    151159: ("https://arxiv.org/pdf/2605.22372v2", "PDF p.8 Section 4.3 and Tables 6–7"),
    151663: ("https://arxiv.org/pdf/2609.35232v2", "PDF p.7 Table 1 and pp.21–23"),
    152195: ("https://arxiv.org/pdf/2610.33215v1", "PDF p.8 Table 3"),
}
AUTHOR_RESPONSE_CHECKS = {
    148801: (
        "https://openreview.net/forum?id=v1agOOP2QN&noteId=vbptZdoTeo",
        "https://acceptodds.com/papers/neurips2026-148801",
        "Authors response of 2026-07-27, W1/Q2, trainable 2N-to-N token concatenation control and hard Router comparison",
    ),
    151650: (
        "https://openreview.net/forum?id=Z3QSYA86Ix&noteId=kDqGCykY1X",
        "https://acceptodds.com/papers/neurips2026-151650",
        "Authors response of 2026-07-28, Significance, LLaVA VQAv2 vision-token pruning",
    ),
}
SUPPLEMENT = {
    148680: ("https://drae-hsq.github.io/", "Project page, main quantitative result and representation comparison"),
    150339: ("https://github.com/KHU-VLL/EVIDENT", "README Methods, EB Adapter row"),
}
EXCLUSION_REASONS = {
    "visual-generation": "主要输出是图像或视频生成、编辑或编解码。",
    "specialized-vision": "主要任务是专用视觉感知、几何重建或空间表征。",
    "other-language-or-general-model": "主要研究语言、通用模型或与视觉预算不同的推理与量化单位。",
    "application-with-different-compression-unit": "应用论文的主要贡献在建模、训练或执行路径，所索引方法的单位不是视觉输入 token。",
    "other-data-modality": "召回词主要描述非视觉语言输入的数据、表示或预测。",
    "data-or-training": "主要贡献在数据、知识或训练干预。",
    "framework-or-agent-system": "主要贡献在通用框架、调度、训练或智能体算法。",
    "other-contribution": "题名筛查定位为独立应用、通用理论或其他分析任务。",
}


def read_decisions(path):
    with path.open(encoding="utf-8", newline="") as stream:
        raw_rows = list(csv.DictReader(stream, delimiter="\t"))
    decisions = {}
    for row in raw_rows:
        paper_id = int(row.pop("official_id"))
        assert paper_id not in decisions
        assert row["scope"] in SCOPES and row["rationale"]
        assert row["modality"] in {"image_only", "both_image_and_video", "video_only", "3d_or_other", "not-inspected"}
        assert bool(row["bucket"]) == (row["scope"] != "exclude")
        if row["scope"] == "core":
            assert row["bucket"][:2] in {"01", "02", "03", "04", "05", "06"}
        if row["scope"] == "adjacent":
            assert row["bucket"][:2] in {"07", "08"}
        decisions[paper_id] = row
    return decisions


def is_common(row):
    return row["common_title_hit"] or row["common_abstract_hit"]


def read_residual_decisions(path):
    with path.open(encoding="utf-8", newline="") as stream:
        raw_rows = list(csv.DictReader(stream, delimiter="\t"))
    decisions = {int(row["official_id"]): row for row in raw_rows}
    assert len(decisions) == len(raw_rows)
    for row in raw_rows:
        assert row["exclusion_category"] in EXCLUSION_REASONS
        assert row["evidence"] in {"title_review", "title_or_author_abstract"}
    return decisions


def screening(row, decision, residual_decision):
    paper_id = row["official_id"]
    if decision:
        fulltext_check = FULLTEXT_CHECKS.get(paper_id)
        author_check = AUTHOR_RESPONSE_CHECKS.get(paper_id)
        screening_evidence = "title_or_author_abstract"
        evidence = [row["venue_url"], ABSTRACT_URL]
        if fulltext_check:
            evidence.extend(fulltext_check)
            screening_evidence = "title_or_author_abstract_plus_targeted_fulltext"
        if author_check:
            evidence.extend(author_check)
            screening_evidence = "title_or_author_abstract_plus_author_response"
        if paper_id in SUPPLEMENT:
            evidence.extend(SUPPLEMENT[paper_id])
        return decision | {
            "screening_evidence": screening_evidence,
            "reading_status": "partial" if fulltext_check else "screened",
            "evidence_locators": evidence,
        }
    if residual_decision:
        return {
            "scope": "exclude",
            "bucket": "",
            "modality": "not-inspected",
            "compression_location": "na_non_compressor",
            "rationale": EXCLUSION_REASONS[residual_decision["exclusion_category"]],
            "screening_evidence": residual_decision["evidence"],
            "reading_status": "screened",
            "evidence_locators": [row["venue_url"], ABSTRACT_URL] if residual_decision["evidence"] != "title_review" else [row["venue_url"]],
        }
    title_reviewed = (
        row["seed_id"] or row["title_hits"] or is_common(row) or row["upper_domain_check"]
        or row["topic"] == SCREENED_TOPIC
    )
    return {
        "scope": "exclude" if title_reviewed else "unresolved",
        "bucket": "",
        "modality": "not-inspected",
        "compression_location": "na_non_compressor" if title_reviewed else "not-inspected",
        "rationale": (
            "题名初筛的中心贡献落在其他任务、训练或效率粒度。边界项的单独判定记在手工表。"
            if title_reviewed else "仅宽摘要词命中，逐篇语义范围待核。"
        ),
        "screening_evidence": "title_review" if title_reviewed else "broad_abstract_match",
        "reading_status": "screened" if title_reviewed else "unread",
        "evidence_locators": [row["venue_url"]],
    }


def tabulate(rows, key):
    return dict(sorted(Counter(row[key] for row in rows).items()))


def summarize(rows, decisions, residual_decisions):
    core = [row for row in rows if row["scope"] == "core"]
    common = [row for row in rows if is_common(row)]
    seed = [row for row in rows if row["seed_id"]]
    core_by_common_rule = [row for row in core if is_common(row)]
    cores_outside_common = [row["official_id"] for row in core if not is_common(row)]
    assert all(row["scope"] != "unresolved" for row in common)
    assert all(row["scope"] != "unresolved" for row in rows if row["decision"] != "Accept (poster)")
    return {
        "status": "official-metadata-and-semantic-screen",
        "candidate_rows": len(rows),
        "explicit_decision_rows": len(decisions),
        "additional_title_or_abstract_exclusions": len(residual_decisions),
        "default_title_level_exclusions": len(rows) - len(decisions) - len(residual_decisions),
        "all_candidates_by_scope": tabulate(rows, "scope"),
        "screening_evidence_counts": tabulate(rows, "screening_evidence"),
        "scope_by_decision": {
            scope: tabulate([r for r in rows if r["scope"] == scope], "decision")
            for scope in sorted(set(row["scope"] for row in rows))
        },
        "scope_by_common_rule": tabulate(common, "scope"),
        "common_rule_core_by_decision": tabulate(core_by_common_rule, "decision"),
        "core_ids_outside_common_rule": sorted(cores_outside_common),
        "seed_by_scope": tabulate(seed, "scope"),
        "core_seed_rows": sum(bool(row["seed_id"]) for row in core),
        "core_outside_seed_rows": sum(not row["seed_id"] for row in core),
        "core_modality": tabulate(core, "modality"),
        "core_bucket": tabulate(core, "bucket"),
        "core_location": tabulate(core, "compression_location"),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=STUDY / "data")
    parser.add_argument("--out", type=Path, default=STUDY / "data")
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    candidates = read_jsonl(args.data / "catalog-candidates.jsonl")
    decisions = read_decisions(args.data / "catalog-decisions.tsv")
    residual_decisions = read_residual_decisions(args.data / "catalog-residual-decisions.tsv")
    assert len({row["paper_key"] for row in candidates}) == len(candidates)
    assert len({row["official_id"] for row in candidates}) == len(candidates)
    assert not (decisions.keys() & residual_decisions.keys())
    assert decisions.keys() | residual_decisions.keys() <= {row["official_id"] for row in candidates}
    rows = []
    for row in candidates:
        key = row["official_id"]
        screen = screening(row, decisions.get(key), residual_decisions.get(key))
        rows.append(row | screen | {"tier_source_url": SCHEDULE_URL})
    by_id = {row["official_id"]: row for row in rows}
    for alias in read_jsonl(args.data / "catalog-aliases.jsonl"):
        row = by_id[alias["official_id"]]
        assert alias["venue_title"] == row["title"] and row["forum"] == alias["forum"]
        assert re.fullmatch(r"[0-9a-f]{64}", alias["pdf_sha256"])
    summary = summarize(rows, decisions, residual_decisions)
    outputs = {
        "catalog-screened.jsonl": "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows),
        "catalog-screening-summary.json": json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
    }
    if args.check:
        for name, body in outputs.items():
            assert (args.out / name).read_text(encoding="utf-8") == body, name
    else:
        args.out.mkdir(parents=True, exist_ok=True)
        for name, body in outputs.items():
            (args.out / name).write_text(body, encoding="utf-8", newline="\n")
    print(json.dumps(summary, ensure_ascii=True))


if __name__ == "__main__":
    main()
