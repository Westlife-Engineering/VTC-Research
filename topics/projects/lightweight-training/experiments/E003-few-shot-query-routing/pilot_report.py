"""Regenerate the accepted E003 pilot engineering report, with CPU only."""

import argparse
from collections import Counter, defaultdict
import csv
import gzip
from hashlib import sha256
from html import escape
from io import StringIO
import json
import math
import os
from pathlib import Path
from statistics import mean


_RUN = "20261231T195426Z-gpu41-32789aed5e4d4d1081381aee9ff980d8"
_CONFIG_SHA = "c72108b3f6d7fb61703802834343abd78a3a650cf48ca8f0c18e35c01c5e61e4"
_ROOT = "vtc-runs/lightweight-training/E003-few-shot-query-routing"
_OUT = Path(__file__).resolve().parent / "results" / "pilot"
_FIELDS = ("vis", "type", "loc")
_STATES = ("visible", "normal", "invisible")
_SUFFIXES = ("A", "AB", "mixed", "r2", "shift", "scale", "zero", "p2", "cont")
_LABELS = {
    "Yes": "有可见缺陷", "No": "无可见缺陷", "no-visible-defect": "无可见缺陷",
    "upper-left": "左上", "upper-right": "右上", "lower-left": "左下", "lower-right": "右下",
}
_GIB = 1 << 30


def _require(ok, message):
    if not ok:
        raise ValueError(message)


def _gate(root):
    if (root / ".ops-20270101" / "LOW").exists():
        raise SystemExit("检测到 LOW，已暂停报告生成")


def _json(path):
    return json.loads(path.read_bytes())


def _rows(path):
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8") as stream:
        return [json.loads(line) for line in stream]


def _stamp(path, root):
    size = 0
    digest = sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 << 20), b""):
            _gate(root)
            size += len(block)
            digest.update(block)
    return dict(bytes=size, sha256=digest.hexdigest())


def _locked_inputs(root, out):
    lock = _json(out / "source-lock.json")
    _require((lock["run_id"], lock["attempt"], lock["worker"]) == (_RUN, "attempt-01", "worker-0"),
             "证据目录不是本次验收的小试")
    attempt = root / "runs" / _RUN / lock["attempt"]
    _require(lock["files"]["config.json"]["sha256"] == _CONFIG_SHA, "运行配置摘要改变")
    for relative, expected in lock["files"].items():
        _require(_stamp(attempt / relative, root) == expected, f"原始证据改变 {relative}")
    for name, expected in lock["manifests"].items():
        _require(_stamp(root / "manifests" / name, root) == expected, f"题单改变 {name}")

    config = _json(attempt / "config.json")
    _require(config["source_sha"] == lock["files"]["source.json"]["sha256"]
             and config["manifests"] == {k: v["sha256"] for k, v in lock["manifests"].items()},
             "源代码快照或题单与解析运行配置不一致")
    for name, digest in _json(attempt / "source.json").items():
        _require(_stamp(attempt / "src" / name, root)["sha256"] == digest, f"源码快照改变 {name}")
    dispatch = _json(attempt / "dispatch.json")
    _require(dispatch["passed"] and len(dispatch["results"]) == 1
             and dispatch["results"][0]["accepted"] and dispatch["results"][0]["rc"] == 0, "小试未验收")
    return attempt / lock["worker"], config, dispatch["results"][0]


def _case_data(worker, manifests):
    rows = _rows(manifests / "pilot48-main.jsonl")
    routers = _rows(manifests / "pilot48-router.jsonl")
    _require(len(rows) == len(routers) == 48 and len({r["view_id"] for r in rows}) == len(rows)
             and Counter(r["visibility"] for r in rows) == dict(zip(_STATES, (24, 12, 12))),
             "48 件样本数量、视角唯一性或分层错误")
    train = _rows(manifests / "train64-main.jsonl")
    _require(len(train) == 64 and not ({r["group_id"] for r in train} & {r["group_id"] for r in rows}),
             "训练前缀数量或工件隔离错误")

    arms = {a["name"]: a for a in _json(worker / "arms.json")}
    _require(list(arms) == ["full", *(f"{k}.{s}" for k in (16, 64) for s in _SUFFIXES)], "小试臂缺失")
    selected, by_view, predictions = {}, {}, {}
    for item in _rows(worker / "layouts.jsonl.gz"):
        i, owner = item["layout_id"].split("-", 1)
        i = int(i)
        row, ref = rows[i], routers[i]
        arm = arms[owner]
        key = (owner, i)
        support = [ref["router_support_ids"][ord(c) - 65] for c in arm["which"]]
        _require(key not in selected and item["arm"] == owner and row["group_id"] == item["group_id"]
                 and row["view_id"] == item["view_id"] and item["llm_support_ids"] == row["support_view_ids"]
                 and len(item["llm_support_ids"]) == 1 and item["router_support_ids"] == support
                 and item["shot"] == len(set(item["llm_support_ids"] + support))
                 and len(item["idx"]) == arm["k"] and item["idx"] == sorted(set(item["idx"]))
                 and 0 <= item["idx"][0] <= item["idx"][-1] < 256, "布局身份、支持数或栅格坐标错误")
        selected[key] = item
    _require(len(selected) == 912, "布局覆盖不完整")
    for i, row in enumerate(rows):
        by_view[row["view_id"]] = i
        for k in (16, 64):
            base = selected[f"{k}.AB", i]
            for suffix in ("shift", "scale", "zero", "p2", "cont"):
                item = selected[f"{k}.{suffix}", i]
                _require(all(item[field] == base[field] for field in ("idx", "raw", "h16", "z")),
                         "位置臂或训练对照改变了锁定选区")
            _require(selected[f"{k}.zero", i]["final"] == base["final"], "零头内容不等")

    for rec in _rows(worker / "pred.jsonl"):
        i, owner, field = by_view[rec["view_id"]], rec["route"], rec["field"]
        row = rows[i]
        q = row["questions"][field]
        key = owner, i, field
        _require(field in _FIELDS and key not in predictions and rec["layout_id"] == f"{i}-{owner}"
                 and row["group_id"] == rec["group_id"] and q["question_id"] == rec["question_id"]
                 and rec["support_view_ids"] == row["support_view_ids"] and rec["kq"] == arms[owner]["k"]
                 and rec["target"] == q["target"] and rec["generated"] == 1
                 and rec["option_order"] == [q["option_ids"][x] for x in q["letters"]]
                 and rec["prompt_sha256"] == sha256(q["prompt"].encode()).hexdigest(), "题目与布局没有对齐")
        predictions[key] = rec
    _require(len(predictions) == 2736, "题目覆盖不完整")
    return rows, arms, selected, predictions


def _quantile(values, p):
    ordered = sorted(values)
    rank = (len(ordered) - 1) * p
    lo = int(rank)
    hi = math.ceil(rank)
    return ordered[lo] + (rank - lo) * (ordered[hi] - ordered[lo])


def _timing(worker, arms, predictions, receipt):
    groups = defaultdict(list)
    for row in _rows(worker / "pilot-timing.jsonl"):
        _require(len(row["durations"]) == 3
                 and all(math.isfinite(x) and x > 0 for x in row["durations"])
                 and math.isclose(sum(row["durations"]), row["three_ms"])
                 and row["online_ms"] == row["durations"][0]
                 and predictions[row["arm"], row["i"], row["field"]]["length"] == row["length"],
                 "原始计时边界或输入长度不一致")
        groups[row["arm"]].append(row)
    _require(groups.keys() == arms.keys(), "计时臂不齐")
    output = []
    for name, arm in arms.items():
        rows = groups[name]
        _require(len(rows) == 48 and {x["i"] for x in rows} == set(range(48)), "每臂须有 48 件计时")
        first = [x["online_ms"] for x in rows]
        repeated = [duration for x in rows for duration in x["durations"][1:]]
        three = [x["three_ms"] for x in rows]
        n = len(rows)
        peak = max(x["mem"]["peak"] for x in rows)
        _require(math.isclose(mean(first), receipt["timing"][name]["online_ms"]["mean"])
                 and math.isclose(mean(three), receipt["timing"][name]["three_ms"]["mean"])
                 and peak == receipt["timing"][name]["peak"], "原始计时与 CPU 验收记录不一致")
        lengths = [predictions[name, i, f]["length"] for i in range(n) for f in _FIELDS]
        output.append(dict(
            arm=name, k_query=arm["k"], total_visual_tokens=arm["k"] + 16, n_parts=n,
            n_first_questions=n, n_reused_questions=len(repeated),
            first_mean_ms=mean(first), first_p50_ms=_quantile(first, .5), first_p95_ms=_quantile(first, .95),
            reused_mean_ms=mean(repeated), reused_p50_ms=_quantile(repeated, .5),
            reused_p95_ms=_quantile(repeated, .95), three_mean_ms=mean(three),
            three_p50_ms=_quantile(three, .5), three_p95_ms=_quantile(three, .95),
            amortized_mean_ms_per_question=mean(three) / 3,
            min_sequence_tokens=min(lengths), max_sequence_tokens=max(lengths),
            peak_allocated_GiB=peak / _GIB,
            peak_reserved_GiB=max(x["mem"]["reserved"] for x in rows) / _GIB,
        ))
    return output


def _training(worker, receipt):
    summaries, stats = {}, []
    for name in ("smoke-full", "smoke-p2-16", "smoke-cont-16", "smoke-p2-64", "smoke-cont-64"):
        directory = worker / name
        fit = _json(directory / "fit.json")
        summaries[name] = fit
        steps = _rows(directory / "steps.jsonl")
        hashes = fit["checkpoints"]
        gradients = [x["grad"] for x in steps]
        _require([x["step"] for x in steps] == list(range(1, 9))
                 and all(math.isfinite(x) and x > 0 for x in gradients)
                 and [x["step"] for x in hashes] == [0, 4, 8] and hashes[0]["weights"] != hashes[-1]["weights"]
                 and fit["steps"] == 8 and len(_rows(directory / "inputs.jsonl")) == 64
                 and (fit["adapter_in"] == fit["adapter_out"]) == fit["only_head"],
                 "训练步数、有限梯度或冻结规则与验收不一致")
        if fit["only_head"]:
            _require(all(x["head_grad"] > 0 for x in steps), "P2 缺非零梯度")
        time = [x["seconds"] for x in steps]
        _require(math.isclose(mean(time), receipt["training"][name]["steps"]["mean"]), "训练计时与验收不符")
        phases = {f"{key}_total_s": sum(x["components"][key] for x in steps)
                  for key in ("features_route", "adapter_pack", "forward_ce", "backward", "evidence")}
        stats.append(dict(
            branch=name, k_query=fit["k"], steps=len(steps), objects=64, questions=192,
            trainable_parameters=fit["trainable"], mean_step_s=mean(time), p50_step_s=_quantile(time, .5),
            p95_step_s=_quantile(time, .95), measured_fit_wall_s=fit["wall_s"],
            measured_fit_s_per_object=fit["wall_s"] / 64, measured_fit_s_per_question=fit["wall_s"] / 192,
            gradient_norm_min=min(gradients), gradient_norm_max=max(gradients), **phases,
            peak_allocated_GiB=fit["mem"]["peak"] / _GIB, peak_reserved_GiB=fit["mem"]["reserved"] / _GIB,
        ))
    for k in (16, 64):
        h, c = summaries[f"smoke-p2-{k}"], summaries[f"smoke-cont-{k}"]
        _require(h["adapter_in"] == c["adapter_in"] == summaries["smoke-full"]["adapter_out"]
                 and h["train_stream"] == c["train_stream"], "两类短训没有从同一 Adapter 与样本流起步")
        first, second = (_rows(worker / f"smoke-{name}-{k}" / "inputs.jsonl") for name in ("p2", "cont"))
        _require(all((a["idx"], a["raw"]) == (b["idx"], b["raw"]) for a, b in zip(first, second, strict=True)),
                 "P2 与继续训练对照用了不同选格或内容")
    return stats


def _pair_metrics(rows, predictions):
    output = []
    for k in (16, 64):
        contrasts = [("A", "AB"), *(("AB", s) for s in _SUFFIXES[2:]), ("cont", "p2")]
        for base, test in contrasts:
            left, right = f"{k}.{base}", f"{k}.{test}"
            for state in _STATES:
                indices = [i for i, r in enumerate(rows) if r["visibility"] == state]
                for metric in (*_FIELDS, "joint") if state == "visible" else ("alarm",):
                    fields = _FIELDS if metric == "joint" else (("vis",) if metric == "alarm" else (metric,))
                    totals, changed = Counter(), 0
                    for i in indices:
                        qs = rows[i]["questions"]
                        a, b = ([predictions[arm, i, f]["pred"] for f in fields] for arm in (left, right))
                        changed += a != b
                        expected = ([next(c for c, meaning in qs["vis"]["option_ids"].items() if meaning == "Yes")]
                                    if metric == "alarm" else [qs[f]["answer"] for f in fields])
                        totals[a == expected, b == expected] += 1
                    output.append(dict(
                        base=left, other=right, k_query=k, visibility=state, metric=metric, n=len(indices),
                        base_hits=totals[True, False] + totals[True, True],
                        other_hits=totals[False, True] + totals[True, True],
                        gain=totals[False, True], loss=totals[True, False],
                        retained=totals[True, True], neither=totals[False, False], answer_changes=changed,
                    ))
    return output


def _examples(rows, selected, predictions):
    conditions = (
        ("选区变动并救回", "16.AB", "16.r2", (False, True)),
        ("选区变动但仍答错", "16.AB", "16.r2", (False, False)),
        ("位置改变后丢失", "64.AB", "64.shift", (True, False)),
        ("同选区短训头救回", "16.AB", "16.p2", (False, True)),
    )
    examples = []
    for title, left, right, outcomes in conditions:
        candidates = []
        for i, row in enumerate(rows):
            if row["visibility"] != "visible":
                continue
            a_cells, b_cells = (selected[arm, i]["idx"] for arm in (left, right))
            if (a_cells != b_cells) != right.endswith(".r2"):
                continue
            for field in _FIELDS:
                q = row["questions"][field]
                a, b = (predictions[arm, i, field]["pred"] for arm in (left, right))
                if a != b and (a == q["answer"], b == q["answer"]) == outcomes:
                    candidates.append(dict(
                        title=title, left=left, right=right, index=i, field=field,
                        gid=row["group_id"], left_cells=a_cells, right_cells=b_cells,
                        label=q["option_ids"], choices=(a, b, q["answer"]),
                    ))
        _require(candidates, f"没有找到固定展示类型 {title}")
        examples.append(candidates[0])
    return examples


def _svg(examples):
    cell = 9
    grid = 16 * cell
    width, view_height = 590, 181
    height = 42 + view_height * len(examples)
    lines = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
             f'viewBox="0 0 {width} {height}" role="img">',
             '<title>E003 小试选格对照</title>', '<rect width="100%" height="100%" fill="white"/>',
             f'<defs><pattern id="grid" width="{cell}" height="{cell}" patternUnits="userSpaceOnUse">'
             f'<path d="M0 {cell}V0H{cell}" fill="none" stroke="#d3dce4" stroke-width="0.8"/>'
             '</pattern></defs>',
             '<g font-family="sans-serif" font-size="13" fill="#1f2937">',
             '<text x="16" y="25">蓝色：两臂共选；橙色：该臂独选。每格对应原始 16×16 待检网格。</text>']
    for i, case in enumerate(examples):
        y = 42 + i * view_height
        left = set(case["left_cells"])
        right = set(case["right_cells"])
        common = left & right
        lines.append(f'<text x="16" y="{y + 17}">{escape(case["title"])}</text>')
        lines.append(f'<text x="16" y="{y + 37}">{escape(case["gid"])}</text>')
        for x, arm, cells in ((252, case["left"], left), (417, case["right"], right)):
            lines.append(f'<text x="{x}" y="{y + 17}">{escape(arm)}</text>')
            lines.append(f'<g transform="translate({x} {y + 26})">')
            lines.append(f'<rect width="{grid}" height="{grid}" fill="#f6f8fb"/>')
            for j in sorted(cells):
                row, col = divmod(j, 16)
                fill = "#2c6da4" if j in common else "#ce7331"
                lines.append(f'<rect x="{col * cell}" y="{row * cell}" width="{cell}" '
                             f'height="{cell}" fill="{fill}"/>')
            lines.append(f'<rect width="{grid}" height="{grid}" fill="url(#grid)" stroke="#d3dce4"/></g>')
    return "\n".join([*lines, '</g></svg>', ''])


def _csv(rows):
    out = StringIO(newline="")
    writer = csv.DictWriter(out, fieldnames=rows[0].keys(), lineterminator="\n")
    writer.writeheader()
    for r in rows:
        writer.writerow({k: f"{v:.6f}" if isinstance(v, float) else v for k, v in r.items()})
    return out.getvalue()


def _bank_summary(bank, refs):
    _require(len(refs) == bank["count"] and sum(x["cache"]["total"] + x["a_bytes"] for x in refs)
             == bank["bytes"], "正常库特征账不一致")
    sums = [sum(x[key] for x in refs) for key in ("load_s", "vision_or_cache_s", "pool_s", "prep_s")]
    stages = " | ".join(f"{v:.3f}" for v in sums)
    return (f"{bank['count']} / {bank['a_count']} | {bank['wall_s']:.2f} | {stages} | "
            f"{bank['bytes']/(1<<20):.2f} | {bank['mem']['peak']/_GIB:.2f}")


def _description(worker, config, dispatch, selected, timing, training, examples, receipt):
    done, host, bank, train_cache = (_json(worker / f"{f}.json") for f in
                                     ("done", "host", "bank", "train-cache"))
    checks = _json(worker / "zero-check.json")
    _require(len(checks) == done["zero_checks"] == 288
             and all(x["x_same"] and x["p_same"] and not x["flip"] and x["max_diff"] == 0 for x in checks)
             and receipt["zero_max"] == 0 and receipt["zero_flips"] == 0, "P2 零头重放不一致")
    first = _json(worker / "first-layer.json")
    _require(len(first) == 19 and len({a["h16"] for a in first}) == len({a["llm_a"] for a in first}) == 1,
             "首层审计缺失或改变了视觉输入")
    _require(done["bank"] == {k: v for k, v in bank.items() if k != "references"}
             and done["questions"] == receipt["questions"] == 2736 and done["layouts"] == len(selected),
             "worker 结果与验收记录不一致")
    _require(host["trainable_backbone"] == 0 and host["device"]["uuid"] == done["device_end"]["uuid"]
             and host["device"]["pids"] == done["device_end"]["pids"] and len(host["device"]["pids"]) == 1,
             "独占设备或冻结主干的记录不一致")
    td = {r["arm"]: r for r in timing}
    fit = {r["branch"]: r for r in training}
    fit_total = sum(r["measured_fit_wall_s"] for r in training)
    timed_queries = sum(r["three_mean_ms"] * r["n_parts"] / 1000 for r in timing)
    relation = bank["references"][0]["cache"]
    extra_relation_bytes = relation["relations"] + relation["mask"]
    sizes = {k: mean(x["collisions"]["duplicate_fraction"]
                     for (a, _), x in selected.items() if a == f"{k}.scale") for k in (16, 64)}

    speed = []
    for name in ("full", "16.A", "16.AB", "16.r2", "64.A", "64.AB", "64.r2"):
        r = td[name]
        speed.append(f"| {name} | {r['k_query']} | {r['min_sequence_tokens']}–{r['max_sequence_tokens']} "
                     f"| {r['first_p50_ms']:.2f} / {r['first_p95_ms']:.2f} "
                     f"| {r['reused_p50_ms']:.2f} / {r['reused_p95_ms']:.2f} "
                     f"| {r['three_p50_ms']:.2f} / {r['three_p95_ms']:.2f} | {r['peak_allocated_GiB']:.2f} |")

    train_lines = []
    for r in training:
        train_lines.append(f"| {r['branch']} | {r['trainable_parameters']:,} | {r['measured_fit_wall_s']:.2f} "
                           f"| {r['p50_step_s']:.3f} / {r['p95_step_s']:.3f} "
                           f"| {r['features_route_total_s']:.3f} | {r['adapter_pack_total_s']:.3f} "
                           f"| {r['forward_ce_total_s']:.3f} | {r['backward_total_s']:.3f} "
                           f"| {r['evidence_total_s']:.3f} | {r['peak_allocated_GiB']:.2f} |")

    samples = []
    for case in examples:
        a, b = set(case["left_cells"]), set(case["right_cells"])
        labels = [case["label"].get(letter, "非法首词") for letter in case["choices"]]
        answers = [f"{letter}（{_LABELS.get(label, label)}）"
                   for letter, label in zip(case["choices"], labels, strict=True)]
        samples.append(
            f"| {case['title']} | {case['gid']} | {case['left']} → {case['right']} "
            f"| {case['field']} {answers[0]} → {answers[1]} | {answers[2]} | {len(a & b)}/{len(a | b)} |"
        )

    forecast = [("T1 Full 一轮", "smoke-full", 384),
                ("16 格 P2 位置头", "smoke-p2-16", 96), ("64 格 P2 位置头", "smoke-p2-64", 96),
                ("16 格 Adapter 续训", "smoke-cont-16", 96), ("64 格 Adapter 续训", "smoke-cont-64", 96)]
    estimates = [f"| {name} | {steps} × {fit[key]['mean_step_s']:.3f} s | "
                 f"{steps * fit[key]['mean_step_s'] / 60:.2f} min |" for name, key, steps in forecast]
    per_arm_est = [r["first_mean_ms"] * 192 * 3 / 1000 for r in timing]
    return f"""# E003 · 48 件工程小试

**已验收一轮 smoke。** 单张 RTX 3090 跑通 48 件、19 臂、912 个输入布局和 2,736 次首词推理。独立 CPU 验收复现全词表贪心首词、候选 logit 与 E001 计分。本轮用于验收工程路径与测算工时。方法筛选和质量结论留给正式 dev1/dev2。

## 工程验收

- **样本与短训。** 开发包含可见 24 件、正常 12 件、当前视角不可见 12 件。训练使用锁定分层前 64 件，与开发按工件隔离。E001 历史 A2-full 权重缺失。seed 42 的零输出 m512 先以待检 Full 训练 8 步，作为共享 smoke Adapter。两档 K 的 P2 各冻结 Adapter 训练 8 步，继续训练对照各用同起点、同顺序和同选区训练 8 步。每步 8 件，每件三问，候选 CE，AdamW 0.0001，weight decay 0。正式训练另起。
- **预算与输入。** 冻结 Qwen2.5-VL-7B-Instruct，BF16、SDPA、448²、视觉 B1，逐件核对 H16 为 256×4×1280、原生 merger 为 256×3584。LLM 始终接收同一份正常图 A16。Full、K16、K64 的总视觉 token 数分别为 272、32、80。单参考和双参考路由实际分别读取 1 张和 2 张正常图，Full 只在 LLM 入口读取 A。
- **路由和位置。** 实卡逐件核对 Wide(A)、Wide(A+B) 与 E001 的逐格分数、K=16/64/256 原生向量和顺序，验证参考重复、换序、混库分数约束及 R2 的 λ=0 重放。P1 平移、尺度、P2 零头与短训头及继续训练共享同 K 的 Wide(A+B) 选区。首件 19 臂核对实际首层的原生向量、适配及位置输入。P1 尺度的重复坐标比例（每件按 K 减唯一坐标数再除 K）均值为 {100*sizes[16]:.2f}%（K16）和 {100*sizes[64]:.2f}%（K64）。
- **首词和更新。** 题 ID、目标、候选顺序与布局吻合。独立 CPU 验收从 152,064 词的 BF16 全词表逐行重取首词。两档 K 共 288 条 P2 零头重放，输入和位置逐项相同，最大全词表 logit 差 0、首词翻转 0。五分支共 40 步梯度均非零且有限，目标参数变化，P2 的 Adapter 摘要一致。P3/P4、四参考和 R3 另行验证。封存数据及其复核不在本次范围。

## 实测资源和时间

以下为 **local-measurement**。gpu41 独占 RTX 3090 物理卡 {dispatch['gpu']}，UUID {host['device']['uuid']}，PyTorch {host['torch']}，CUDA {host['cuda']}。**GPU worker 墙钟 {done['wall_s']:.2f} s**（{done['wall_s']/60:.2f} min，按单卡折算 {done['wall_s']/3600:.3f} GPU·h），调度验收墙钟 {dispatch['wall_s']:.2f} s。模型加载 {done['model_load_s']:.2f} s，五段训练墙钟合计 {fit_total:.2f} s。开发在线评估阶段 {done['seconds']:.2f} s，含核对和证据写出；其中三问计时区间累计 {timed_queries:.2f} s。总墙钟另含首层审计及评分等开销。

| 正常图建库 | 参考图 / A 池化图 | 墙钟 s | 读图解码 s | 编码或读特征 s | A 池化 s | 路由预处理 s | 常驻张量 MiB | 峰值分配 GiB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 开发冷建 | {_bank_summary(bank, bank['references'])} |
| 训练缓存优先 | {_bank_summary(train_cache['bank'], train_cache['references'])} |

训练 64 件待检图预缓存另耗 {train_cache['seconds']:.2f} s。开发每张正常图的关系及有效位额外缓存共 {extra_relation_bytes:,} B。训练建库没有拆分缓存命中读取与未命中编码。

每臂轮转执行 48 件，每件三个独立 B1 请求。首问区间从**已解码 RGB**到首 token ID 回主机，包括预处理、完整视觉编码、参考读取、匹配、Adapter、位置、打包、prefill 和输出头。后两问复用该件的选区和 Adapter 输出，仍各自打包和 prefill，不复用 KV。每臂有 48 次首问、96 次后续题和 48 组三问计时。下表为 P50 / P95（ms），显存为 PyTorch 峰值分配。小试未启用在线细分 trace，推理各模块没有独立计时。

| 臂 | 待检 K | 输入长度 | 首问 | 后续单问 | 三问每件 | 峰值 GiB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
{chr(10).join(speed)}

[推理计时 CSV](timing.csv)含完整 19 臂、每题摊销和峰值保留显存。当前边界不包含 RGB 解码、后续生成或服务排队。正式测速另做 16 件预热、192 件单问的三轮交错和独立分段。

训练各分支 8 步、64 件、192 问。分模块列为 8 步实测累计秒数，墙钟含检查点等开销。训练峰值保留显存最高 {max(r['peak_reserved_GiB'] for r in training):.2f} GiB。

| 分支 | 可训练参数 | 墙钟 s | 每步 P50 / P95 s | 特征及路由 s | Adapter 及打包 s | 前向及 CE s | 反向 s | 证据 s | 峰值分配 GiB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
{chr(10).join(train_lines)}

[训练计时 CSV](training.csv)含每件、每问摊销与梯度范数范围。

## 同题配对与选格例

[配对计数 CSV](paired.csv)按预定对照记录三题各自变化、三题全对及两类无可见缺陷的报警变化。可见件每对每指标分母 24，其余两层各 12。gain 和 loss 在可见件指从错到对和从对到错，在无可见缺陷层指报警新增和移除。各例取固定对照和事件类型在锁定顺序中的第一个匹配工件与题。这些例子没有代表性要求。

| 验收示例 | 工件 | 对照 | 字段及首选变化 | 真值 | 选格交集 / 并集 |
| --- | --- | --- | --- | --- | ---: |
{chr(10).join(samples)}

![小试选格对照](selections.svg)

图只显示待检网格和选区。每对尺度一致，蓝色为共选，橙色为该臂独选。横纵位置对应原图栅格，未附 RGB 或缺陷掩码。

## 工时估计

以下为 **estimate**，采用单卡相同运行路径的小试平均步耗，只计热路径。缓存命中、样本长度与记录开销可能改变耗时，不作多卡线性换算。

| 工作量 | 换算式 | 单卡时间 |
| --- | --- | ---: |
{chr(10).join(estimates)}

按正式延迟边界 192 件 × 3 轮及本轮首问均值换算，每个已测臂的在线请求约 {min(per_arm_est)/60:.2f}–{max(per_arm_est)/60:.2f} min；若复跑同样 19 臂，串行在线合计约 {sum(per_arm_est)/60:.2f} min。加载、建库、预热、分段测量、按需上传控制和验收另计。R3、P3/P4、四参考及专项改配不从本轮推算。

## 证据定位与复算

执行端目录为 gpu41 的 `~/{_ROOT}/runs/{_RUN}/attempt-01/worker-0`。父 E001 提交 `{config['e001']}`，E003 运行的工作树基线 `{config['commit']}`，模型 revision `{config['model']}`。实际运行源码快照清单 SHA-256 为 `{config['source_sha']}`，原目录的 `resolved.json` 存放实际命令、配方与设备。

[source-lock.json](source-lock.json) 固定原始证据、CPU 验收收据、检查点和六份清单的 SHA-256 与字节数。权重、原图、全量逐题结果和全词表留在执行端。参见 [RUNBOOK](../../RUNBOOK.md) 的独立 CPU 验收及[小试协议](../../PROTOCOL.md)。在 E003 目录执行以下 CPU 命令复算并逐字节核对产物。

```bash
bash with-e001.sh -m pilot_report --check
```
"""


def generate(root, out, *, check_only=False):
    _gate(root)
    worker, config, dispatch = _locked_inputs(root, out)
    rows, arms, selected, predictions = _case_data(worker, root / "manifests")
    receipt = _json(worker / "cpu-verified.json")
    timing = _timing(worker, arms, predictions, receipt)
    training = _training(worker, receipt)
    pairs = _pair_metrics(rows, predictions)
    examples = _examples(rows, selected, predictions)
    files = {
        "README.md": _description(worker, config, dispatch, selected, timing, training, examples, receipt),
        "timing.csv": _csv(timing),
        "training.csv": _csv(training),
        "paired.csv": _csv(pairs),
        "selections.svg": _svg(examples),
    }
    for name, content in files.items():
        _gate(root)
        path = out / name
        if check_only:
            _require(path.read_bytes() == content.encode("utf-8"), f"报告产物与复算不一致 {name}")
        else:
            temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
            with temporary.open("x", encoding="utf-8", newline="") as stream:
                stream.write(content)
            temporary.replace(path)
    return sorted(files)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--check", action="store_true", help="compare all generated bytes without writing")
    cli.add_argument("--root", type=Path, default=Path(os.environ.get("LT_ROOT", Path.home() / _ROOT)))
    args = cli.parse_args()
    files = generate(args.root.resolve(), _OUT, check_only=args.check)
    print(("已核对" if args.check else "已生成") + " " + "、".join(files))


if __name__ == "__main__":
    main()
