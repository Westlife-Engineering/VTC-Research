"""Index the Q20 receipts by review section, without reading samples or model outputs."""
import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import json
import math
from pathlib import Path
import re


RESULTS = Path(__file__).resolve().parents[1] / "results"
REVIEW = RESULTS / "review"
DOCS = ("FOUNDATIONS", "DINO", "MULTIMODAL-MN", "MULTIMODAL-OR")
TITLES = ("早期视觉、语言、预算与评测", "独立视觉与相关复核", "多模态 M、N", "多模态 O、P、R")
ALIASES = {("M", 7): 2, ("V", 5): 8, ("V", 6): 8, ("D", 32): 32, ("D", 36): 36}


def classify(entry):
    tag = entry.get("tag", entry.get("node"))
    prefix, number = re.match(r"^([A-Z]+)(\d+)", tag).groups()
    number = int(number)
    if prefix == "DINO" or (prefix, number) in ALIASES:
        return 1, "DINO" + str(ALIASES.get((prefix, number), number))
    if re.fullmatch("[MN][A-Z]", prefix):
        return 2, prefix
    if re.fullmatch("[OPR][A-Z]", prefix):
        return 3, prefix
    return 0, prefix


def collect():
    registry = {}
    groups = defaultdict(list)
    for path in sorted((RESULTS / "runs").glob("*.json")):
        data = path.read_bytes()
        item = json.loads(data)
        assert item["run_id"] == path.stem and not path.is_symlink(), path
        registry[path.stem] = {"bytes": len(data), "sha256": sha256(data).hexdigest()}
        groups[classify(item)].append(item)
    hashes = {name: value for value, name in
              (line.split() for line in (RESULTS / "integrity/q20.sha256").read_text().splitlines())}
    audit = (RESULTS / "integrity/q20.json").read_bytes()
    assert sha256(audit).hexdigest() == hashes["audit.json"]
    summary = json.loads(audit)
    snapshot = (json.dumps(registry, sort_keys=True, indent=2) + "\n").encode()
    assert sha256(snapshot).hexdigest() == hashes["registry.json"], "Receipts differ from Q20"
    return groups, summary


def counters(items):
    stats = Counter(r["status"] for r in items)
    hours = math.fsum(r["gpu_hours"] for r in items)
    return (f"{len(items):,} | {stats['passed']:,} | {stats['failed']:,} | "
            f"{stats['incomplete']:,} | {hours:.5f}")


def targets(section, names):
    doc = DOCS[section] + ".md"
    source = (REVIEW / doc).read_text(encoding="utf-8")
    links = re.findall(r"\[([^\]]+)\]\(([^)]+)\)", source)
    evidence = {}
    for label, url in links:
        for name in re.findall(r"(?<![A-Z0-9])(?:DINO\d+|[A-Z]+)(?![A-Z])", label):
            if name in names:
                evidence.setdefault(name, url)
    if section >= 2:
        assert set(names) <= evidence.keys(), set(names) - evidence.keys()
    for name in names:
        guard = r"(?!\d)" if section == 1 else r"(?![A-Z])"
        assert re.search(r"(?<![A-Z])" + name + guard, source), (doc, name)
        assert (REVIEW / evidence.get(name, doc)).is_file(), (doc, name)
    return evidence


def render():
    groups, audit = collect()
    entries = [row for records in groups.values() for row in records]
    assert Counter(r["status"] for r in entries) == audit["status"]
    assert len(entries) == audit["registered"]
    assert math.isclose(math.fsum(r["gpu_hours"] for r in entries), audit["gpu_hours"])
    header = " | 登记 | 通过 | 失败 | 未完成 | GPU·h |"
    sep = "|---|---:|---:|---:|---:|---:|"
    lines = [
        "# E001 · 按研究编号查运行登记", "",
        "[分支回顾](README.md) · [登记合集](../runs.jsonl) · [全部登记](../runs/) · "
        "[Q20 终查](../integrity/README.md) · [生成与复核](../../integrity/coverage_index.py)", "",
        "本表在仓内重建 Q20 的登记目录摘要。每条登记归入一行。通过包括建表、模拟、推理、计时和复核。"
        "同一批工件的重放、分片、重试和重新汇总没有产生新的独立样本。GPU·h 包含失败与中断的占用，"
        "中断按上界记，各行独立四舍五入。计数来自登记（local-measurement），分组仅作查找。", "",
        "| 回顾" + header, sep,
    ]
    detail = []
    for section, title in enumerate(TITLES):
        names = [name for part, name in groups if part == section]
        names.sort(key=(lambda n: int(n[4:])) if section == 1 else None)
        refs = targets(section, names)
        subset = [r for name in names for r in groups[section, name]]
        book = f"[{title}]({DOCS[section]}.md)"
        lines.append(f"| {book} | {counters(subset)} |")
        detail += ["", "## " + title, "", book + "。编号链接到代表证据或对应回顾，按编号在全文查找延伸分支。", "",
                   "| 编号" + header, sep]
        for name in names:
            ref = refs.get(name, DOCS[section] + ".md")
            detail.append(f"| [{name}]({ref}) | {counters(groups[section, name])} |")
    lines += [f"| **合计** | {counters(entries)} |", "",
              "以 tag 的大写字母前缀查找。最初三份角色登记使用 node。AD 含 A 线的合成对照，"
              "M07 归 DINO2，V05、V06 归 DINO8，D32、D36 归 DINO32、36。DINO81 为流程模拟，"
              "DINO82 为文献核查，没有另造运行。Q20 是登记外的只读审计。ML 是研究树根节点。"
              "交叉引用、同一硬件上的其他视觉读出或同一标签的多次尝试均不改变登记归属。"]
    return "\n".join(lines + detail) + "\n"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--check", action="store_true")
    action.add_argument("--write", action="store_true")
    args = parser.parse_args()
    target = REVIEW / "COVERAGE.md"
    content = render().encode()
    if args.write:
        target.write_bytes(content)
    elif target.read_bytes() != content:
        raise SystemExit("COVERAGE.md does not match the receipts and reviews")
    print("Q20 registry and review index verified")
