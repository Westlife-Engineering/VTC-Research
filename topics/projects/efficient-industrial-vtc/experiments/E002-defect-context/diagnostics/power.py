"""Size hypothetical E002 follow-ups from the design intervention receipts only."""

from collections import Counter, defaultdict
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
import json

import numpy as np

from .analysis import BOOTSTRAPS
from .editplan import DIVISORS, SELECTORS
from .effects import (Analysis, BACKGROUND, BASELINE, CONTEXT, DEFECT, EXACT_ONLY, Eligibility,
                      Scope, _arms, _contrast_specs, _hash_file, _json, _scope)
from .effects_reads import finite, require
from .effects_stats import ALARM, CORRECT, Contrast, pair
from .operators import SEEDS
from .power_stats import (ALARM_INCREASES, DIRECTION_EFFECTS, MIN_CLASS_SUPPORT, OUTER_DRAWS,
                          PER_CLASS, POWER_TARGET, SEED, TOLERANCE, ZERO_EVENT_N, simulate, zero_event_upper)


SCHEMA = "e002-development-power-v1"
AUTO_KINDS = ("binary", "type", "location")
SIGNS = {
    "defect-add": 1, "defect-remove": -1,
    **dict.fromkeys(CONTEXT, 1),
    "factorial-near1": 1, "factorial-near2": 1, "factorial-far": 1,
    "background-remove": 1, "background-reverse": -1,
    "background-full-remove": 1, "background-short-add": -1,
}
UNIDENTIFIABLE = {
    "same-view-defect-and-structure": "需要预指定缺陷题、核实的结构题和两臂逐题正确性。",
    "relation": "需要双人核实的参照物、关系题和对应的合格干预。",
    "structure": "需要正常与异常件的人工结构真值及依据区域。",
    "latency": "需要按 E001 口径采集同输入成对在线耗时。",
}
METRICS = tuple((kind, kind + "/strict-correct", CORRECT.start, False) for kind in AUTO_KINDS)
NORMAL_METRICS = (*METRICS, ("binary", "binary/strict-false-alarm", ALARM.start, True),
                  ("binary", "binary/fixed-threshold-false-alarm", ALARM.start + 2, True))
ZERO_SIZES = (4, 8, 16, 24, 32, 64, 96, 192, 384)


@dataclass(frozen=True, slots=True)
class Study:
    selector: str
    divisor: int
    visibility: str
    name: str
    contrast: Contrast
    scope: tuple[Scope, ...] | None

    @property
    def direction(self):
        if self.visibility == "visible" and self.contrast.role in {"matched", "dose-endpoint", "interaction"}:
            return SIGNS[self.name]
        return 0

    @property
    def label(self):
        return dict(selector=self.selector, divisor=self.divisor, visibility=self.visibility,
                    comparison=self.name, contrast=self.contrast.name, terms=self.contrast.terms,
                    contrast_role=self.contrast.role, scope=_scope(self.scope))

    def applies_alarm_gate(self, metric):
        return (self.visibility == "normal" and metric == "binary/fixed-threshold-false-alarm"
                and self.contrast.paired and self.contrast.terms[0] == ("full", -1)
                and self.name not in EXACT_ONLY)


@dataclass(frozen=True, slots=True)
class Readout:
    delta: float
    gain: float | None
    loss: float | None
    reference_positive: float | None
    stable: bool


def _readout(spec, arms, scores, column):
    paths = [[by_name[arm] for arm, _ in spec.terms] for by_name in arms]
    if any(path not in scores for row in paths for path in row):
        return None
    reads = [[scores[path] for path in row] for row in paths]
    values = np.array([[read.vector[column] for read in row] for row in reads])
    stable = all(not (read.unstable or read.missing_replay) for row in reads for read in row)
    delta = float(np.mean(values @ [weight for _, weight in spec.terms]))
    if spec.paired:
        before, after = values.T
        gain = float(np.mean((before == 0) & (after == 1)))
        loss = float(np.mean((before == 1) & (after == 0)))
        return Readout(delta, gain, loss, float(before.mean()), stable)
    return Readout(delta, None, None, None, stable)


def _specs(name, scope, visibility):
    specs = _contrast_specs(name, scope)
    primary = tuple(spec for spec in specs if spec.role in {"baseline", "matched", "dose-endpoint", "interaction"})
    if visibility == "visible":
        return primary
    # The normal sham exchange is paired with the original short input and Full as well as its paired edit.
    if name in DEFECT:
        return (*primary, *(spec for spec in specs if spec.role in {"original-reference", "full-reference"}))
    if name in BACKGROUND and name not in EXACT_ONLY:
        return (*primary, *(spec for spec in specs if spec.role == "anchor-reference"),
                *(pair("full", arm, "full-reference") for arm in ("ordinary", "high-similarity")))
    return primary


class PowerPanel(Analysis):
    """Validate one stream and retain only seed-averaged, view-level summaries."""

    def __init__(self, threshold, band):
        super().__init__(threshold, band, {"replay-details": lambda _: None})
        self.studies = defaultdict(dict)
        self.arm_availability = defaultdict(dict)
        self.roles = {}

    def add(self, item):
        case = item["plan"]["case"]
        require(case["split"] == "design", "E002 power accepts only development design receipts")
        require(case["annotation"] == "automatic-proxy" and all(q["kind"] in AUTO_KINDS for q in item["questions"]),
                "E002 automatic power diagnostic requires the frozen automatic annotations and questions")
        require(self.roles.setdefault(case["piece"], case["visibility"]) == case["visibility"],
                "A physical object appears in both normal and visible slices")
        super().add(item)

    def _record(self, view, plan, ident, rows, scored, qids, path_coverage):
        selector, divisor, name = ident
        scope = tuple(Scope.from_row(row) for row in rows)
        arms = [_arms(row) for row in rows]
        require(name in CONTEXT or all(a.keys() == arms[0].keys() for a in arms),
                "Intervention arm labels changed across seeds")
        paths = set().union(*(a.values() for a in arms))
        observed = all(paths <= results.keys() for results in scored.values())
        shared_labels = set(arms[0]).intersection(*(a.keys() for a in arms[1:]))
        self.arm_availability[ident][view.view] = {
            arm: all(all(row[arm] in results for row in arms) for results in scored.values())
            for arm in sorted(shared_labels)
        }
        self.coverage[ident][view.view] = Eligibility(scope, set(), observed, {})
        for spec in _specs(name, scope, view.visibility):
            study = Study(selector, divisor, view.visibility, name, spec, scope if name in EXACT_ONLY else None)
            metrics = METRICS if view.visibility == "visible" else NORMAL_METRICS
            self.studies[study][view.view] = {
                metric: _readout(spec, arms, scored[kind], column)
                for kind, metric, column, _ in metrics if kind in scored
            }

    def population(self):
        require(self.views and self.cohort is not None, "Require a nonempty development design stream")
        pairs = defaultdict(dict)
        by_role = defaultdict(list)
        for view in self.views.values():
            slots = pairs[view.pair]
            require(view.visibility not in slots, "More than one view of the same role in one frozen pair")
            slots[view.visibility] = view
            by_role[view.visibility].append(view)
        for slots in pairs.values():
            if len(slots) == 2:
                left, right = slots.values()
                require((left.category, left.camera) == (right.category, right.camera) and left.piece != right.piece,
                        "Normal and visible mates must be different objects from the same camera and class")
        frozen_pairs = self.cohort[1]
        require(frozen_pairs > 0 and len(pairs) <= frozen_pairs, "View roster exceeds the frozen design denominator")
        return by_role, sum(len(slots) == 2 for slots in pairs.values())

    def operation_coverage(self, by_role):
        for selector in (s for s in SELECTORS if s in self.selectors):
            for divisor in DIVISORS:
                for name in (BASELINE, *SIGNS):
                    recorded = self.coverage[selector, divisor, name]
                    arm_reads = self.arm_availability[selector, divisor, name]
                    for visibility, views in sorted(by_role.items()):
                        categories = defaultdict(list)
                        for view in views:
                            categories[view.category].append(view)
                        stats = {}
                        for category, rows in sorted(categories.items()):
                            entries = [recorded[view.view] for view in rows if view.view in recorded]
                            eligible = [entry for entry in entries if entry.scope is not None]
                            reasons = Counter(reason for entry in entries for reason in entry.reasons)
                            if len(entries) < len(rows):
                                reasons["selector-not-planned"] += len(rows) - len(entries)
                            planned_arms = Counter(arm for view in rows for arm in arm_reads.get(view.view, {}))
                            read_arms = Counter(arm for view in rows for arm, read in arm_reads.get(view.view, {}).items()
                                                if read)
                            stats[category] = dict(
                                candidate_views=len(rows), candidate_objects=len({v.piece for v in rows}),
                                eligible_views=len(eligible),
                                eligible_objects=len({v.piece for v in rows if v.view in recorded
                                                      and recorded[v.view].scope is not None}),
                                observed_all_questions=sum(entry.observed for entry in eligible),
                                varying_seed_scope=sum(len(set(entry.scope)) > 1 for entry in eligible),
                                excluded_reasons=dict(sorted(reasons.items())),
                                each_arm={arm: dict(planned_all_seeds=n, observed=read_arms[arm])
                                          for arm, n in sorted(planned_arms.items())})
                        yield dict(selector=selector, divisor=divisor, comparison=name,
                                   visibility=visibility, classes=stats)


def _transitions(reads):
    n = len(reads)
    if not n or reads[0].gain is None:
        return None
    gain = sum(read.gain for read in reads)
    loss = sum(read.loss for read in reads)
    positive = sum(read.reference_positive for read in reads)
    negative = n - positive
    return dict(zero_to_one_views=gain, one_to_zero_views=loss,
                reference_one_views=positive, reference_zero_views=negative,
                zero_to_one_rate=gain / negative if negative > 0 else None,
                one_to_zero_rate=loss / positive if positive > 0 else None,
                unconditional_zero_to_one_rate=gain / n, unconditional_one_to_zero_rate=loss / n)


def _pilot_row(views, data, metric, alarm):
    eligible = [v for v in views if v.view in data]
    with_question = [v for v in eligible if metric in data[v.view]]
    pairs = [(v, data[v.view][metric]) for v in with_question if data[v.view][metric] is not None]
    reads = [read for _, read in pairs]
    changes = _transitions(reads)
    pieces = {v.piece for v, _ in pairs}
    stable_pieces = {piece for piece in pieces if all(
        read.stable for v, read in pairs if v.piece == piece)}
    adverse_pieces = {v.piece for v, read in pairs if (read.gain if alarm else read.loss)}
    return dict(candidate_views=len(views), candidate_objects=len({v.piece for v in views}),
                eligible_views=len(eligible), eligible_objects=len({v.piece for v in eligible}),
                question_views=len(with_question), observed_views=len(reads), observed_objects=len(pieces),
                stable_views=sum(read.stable for read in reads), stable_objects=len(stable_pieces),
                mean_delta=sum(read.delta for read in reads) / len(reads) if reads else None, transitions=changes,
                objects_with_any_adverse_flip=len(adverse_pieces) if changes else None,
                zero_adverse_event_upper=zero_event_upper(len(pieces)) if changes and not adverse_pieces else None)


def _correlations(names, effects, denominators):
    rows = []
    for i, name in enumerate(names):
        for j, peer in enumerate(names[:i]):
            available = (denominators[:, i] > 0) & (denominators[:, j] > 0)
            x = effects[available, i] / denominators[available, i]
            y = effects[available, j] / denominators[available, j]
            rho = float(np.corrcoef(x, y)[0, 1]) if len(x) >= 3 and np.ptp(x) > 0 and np.ptp(y) > 0 else None
            rows.append(dict(metrics=[peer, name], common_objects=len(x), pearson=rho))
    return rows


def _first_with_power(projections, metric):
    for scenario in sorted(projections, key=lambda s: s["objects"]):
        probability = _diagnostic_probability(scenario, metric)
        if probability >= POWER_TARGET:
            return dict(allocation=scenario["allocation"], objects=scenario["objects"],
                        per_class=scenario["per_class"], probability=probability,
                        coverage_all_trials=scenario["coverage_all_trials"]["probability"],
                        all_classes_at_least_two=scenario["all_classes_at_least_two"]["probability"],
                        minimum_objects_across_classes_q05_q50_q95=scenario["minimum_objects_across_classes_q05_q50_q95"])
    return None


def _project_role(studies, views):
    if not studies:
        return []
    pieces = sorted({(v.category, v.piece) for v in views})
    owner = {piece: index for index, (_, piece) in enumerate(pieces)}
    classes = [category for category, _ in pieces]
    categories = defaultdict(list)
    for view in views:
        categories[view.category].append(view)
    metrics = METRICS if views[0].visibility == "visible" else NORMAL_METRICS
    columns = [(study, metric, alarm) for study, _ in studies for _, metric, _, alarm in metrics]
    deltas = np.zeros((len(pieces), len(columns)))
    counts = np.zeros_like(deltas)
    report, question_groups = [], {}
    for index, (study, data) in enumerate(studies):
        offset = index * len(metrics)
        question_groups[index] = list(range(offset, offset + len(AUTO_KINDS)))
        per_metric = {}
        for column, (_, name, _, alarm) in enumerate(metrics, offset):
            for v in views:
                read = data.get(v.view, {}).get(name)
                if read is not None:
                    row = owner[v.piece]
                    deltas[row, column] += read.delta
                    counts[row, column] += 1
            per_metric[name] = dict(
                direction=study.direction, normal_gate=study.applies_alarm_gate(name),
                pilot=_pilot_row(views, data, name, alarm),
                by_class={k: _pilot_row(v, data, name, alarm) for k, v in sorted(categories.items())})
        slot = slice(offset, offset + len(AUTO_KINDS))
        names = [name for _, name, _, _ in metrics[:len(AUTO_KINDS)]]
        report.append(dict(**study.label, metrics=per_metric,
                           auto_question_correlations=_correlations(names, deltas[:, slot], counts[:, slot])))

    projections, joint = simulate(classes, deltas, counts, [study.direction for study, _, _ in columns],
                                  [study.applies_alarm_gate(metric) for study, metric, _ in columns], question_groups,
                                  outer=OUTER_DRAWS, inner=BOOTSTRAPS)
    for index, study_result in enumerate(report):
        study_result["simultaneous_auto_diagnostics"] = joint[index]
        offset = index * len(metrics)
        for column, result in enumerate(study_result["metrics"].values(), offset):
            result["projections"] = projections[column]
            result["first_grid_at_80pct"] = _first_with_power(projections[column], result)
    return report


def _pct(value):
    return "—" if value is None else f"{100 * value:.1f}%"


def _diagnostic_probability(projection, metric):
    if metric["normal_gate"]:
        row = next(row for row in projection["centered_alarm_sensitivity"] if row["delta"] == 0.)
        return row["support"]["probability"]
    if metric["direction"]:
        row = next(row for row in projection["centered_direction_sensitivity"] if abs(row["effect"]) == .05)
        return row["support"]["probability"]
    return projection["width_at_most_four_pp"]["probability"]


def _render(summary, studies):
    lines = [
        "# E002 设计组的样本量诊断",
        "",
        "本报告只用已核设计组收据。样本量、效应和概率为依赖该设计分布的规划情景（`estimate`）。",
        "观测转移和资格来自配对收据（`local-measurement`），完整分母与分层结果见 [scenarios.json](scenarios.json)。",
        "",
        f"- 设计锁 `{summary['cohort_sha256']}`，修订 `{summary['revision']}`，"
        f"实物 {summary['objects']} 件，视角 {summary['views']} 张，"
        f"完整同相机配对 {summary['pairs']}/{summary['frozen_pairs']} 对，题目 {summary['questions']} 道。",
        f"- Full 校准阈值为 `{summary['threshold']}`，严格 `s > τ` 报警。原运行带宽为 `{summary['band']}`。",
        "- 每个对比在同题同视角逐种子配对，取种子 42、43、44 的均值。正常件和可见缺陷件分别统计。",
        "  保留初次读出，逐类登记受重放影响的稳定分母、未出题、缺读出和编辑资格。",
        "",
        "## 情景与判定",
        "",
        f"- 外层 {OUTER_DRAWS} 次在每个类别里对物件有放回抽样。内层 {BOOTSTRAPS} 次对每次抽得的实物"
        "按类别重抽，使用百分位 95% 区间。以视角均值为估计量，同件视角、所有自动题、同种子两臂和空资格一并抽取。",
        "  因此预估可用实物数随抽样变化。正式 effects 区间固定各类已经合格的实物分母。",
        "- 使用实际类别配额和每种可见性每类 4、8、16、32、64、128 件的平衡扩样。扩样假定类别、"
        "筛选效应、相机、大小、缺失及题目相关结构可由当前实物代表。未观测类别和类别内未见的转移无法由重抽补齐。",
        "- 以每个情景的经验估计量为中心移动区间，考察预设方向的 0、2、5、10 个百分点效应及"
        "固定阈值误报变化 0、+2、+4 个百分点。位移固定经验方差和相关结构，是局部敏感性假设。",
        "  方向按区间严格离开零判定。正常误报按上界 ≤ +2 点、下界 > +2 点两端判定。未定结果留在概率分母。",
        "- 经验覆盖率指模拟区间覆盖经验中心的频率。无足够经验变化、重抽出现空分母或区间零宽时，"
        "该次区间缺失。每类有 2 件可配对实物只是支持度筛查。更多物件仍不能补救不可复验的臂或缺标。",
        "- 表中标有 80% 的是单指标情景参考线。方向用预设方向的 5 点效应，"
        "正常对 Full 用实际误报变化为零时通过 +2 点上界的概率，其余用区间宽度不超过 4 点的概率。",
        "  单项覆盖、各自动题区间的方向及精度共现、每类实物数和模拟概率的 Wilson 误差区间见数据文件。",
        "",
        "## 设计分母",
        "",
        "| 类别 | 可见缺陷实物 | 正常实物 |",
        "| --- | ---: | ---: |",
    ]
    for category, counts in summary["objects_by_class"].items():
        lines.append(f"| {category} | {counts.get('visible', 0)} | {counts.get('normal', 0)} |")
    lines.extend([
        "",
        "## 成对读出的可用分母和规划概率",
        "",
        "`试点 Δ` 的单位为百分点。每项列出现有配置和 128 件/类的规划概率，确切剂量与长度见数据文件。",
        "",
        "| 选择器及预算 | 实物状态、操作和对比 | 读出 | 已配对/候选实物 | 试点 Δ | 现有概率 | 128/类概率 | 首个 ≥80% 的总实物数 | 该档各类最低合格件数中位数 |",
        "| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ])
    for study in studies:
        head = f"{study['selector']} 1/{study['divisor']}"
        scope = study["scope"]
        detail = f"{study['visibility']} · {study['comparison']} · {study['contrast']}"
        if scope and "doses" in scope and scope["doses"]:
            detail += f" · 剂量 {scope['doses'][0][1]}–{scope['doses'][-1][1]}"
        elif scope and "treated_rows" in scope:
            detail += f" · {scope['treated_rows']} 行"
        elif scope:
            detail += " · 按种子锁定长度"
        for name, result in study["metrics"].items():
            pilot = result["pilot"]
            first = result["first_grid_at_80pct"]
            point = "—" if pilot["mean_delta"] is None else f"{100 * pilot['mean_delta']:+.1f}"
            observed = _diagnostic_probability(result["projections"][0], result)
            expanded = _diagnostic_probability(result["projections"][-1], result)
            lines.append(f"| {head} | {detail} | {name} | {pilot['observed_objects']}/{pilot['candidate_objects']} |"
                         f" {point} | {_pct(observed)} | {_pct(expanded)} | {first['objects'] if first else '—'} |"
                         f" {int(first['minimum_objects_across_classes_q05_q50_q95'][1]) if first else '—'} |")
    lines.extend([
        "",
        "## 小样本约束",
        "",
        "若在 n 个独立合格实物中观察到零个含不利翻转的实物，"
        "则理想独立抽样下的单侧 97.5% 上限为 `1 − 0.025^(1/n)`。"
        "多视角或多随机种子时事件指同件任一视角、任一种子发生翻转。",
        "该实物事件的上限与视角加权净差不同。只在简单同分布对象抽样假设下解读此基准。",
        "",
        "| 合格实物 n | 零不利实物的比率上限 |",
        "| ---: | ---: |",
    ])
    lines.extend(f"| {n} | {_pct(zero_event_upper(n))} |" for n in ZERO_SIZES)
    lines.extend([
        "",
        f"零不利事件下至少需要 {summary['independent_zero_event_n_for_two_pp']} 件独立合格实物，"
        "上限才降至 2 点以内。实际门槛还取决于可比实物数、类别内变化、正常校准和同时评估的指标。",
        "",
        "## 正式验收仍缺的量",
        "",
    ])
    lines.extend(f"- `{key}` · {reason}" for key, reason in UNIDENTIFIABLE.items())
    lines.extend([
        "",
        "样本量须由全部验收指标中需求最高者决定，当前状态为证据不足。"
        "需补齐精标与配对计时，再建独立机制复核与正式验收清单。",
    ])
    return "\n".join(lines) + "\n"


def analyze(items, threshold, band, output: Path):
    """Consume a design-only receipt stream and publish the planning diagnostic."""
    require(finite(threshold) and finite(band) and band >= 0, "Expected a finite design threshold and nonnegative band")
    output = Path(output)
    require(not output.exists() and not output.is_symlink(), "Use a new E002 power output directory")
    panel = PowerPanel(threshold, band)
    for item in items:
        panel.add(item)
    by_role, pairs = panel.population()
    report = []
    for role, views in sorted(by_role.items()):
        views.sort(key=lambda view: view.view)
        studies = sorted(((study, data) for study, data in panel.studies.items() if study.visibility == role),
                         key=lambda item: _json(item[0].label))
        report.extend(_project_role(studies, views))
    cohort, frozen, _, revision, annotation, grid, plan_code = panel.cohort
    class_counts = defaultdict(Counter)
    for role, views in by_role.items():
        for category, _ in {(view.category, view.piece) for view in views}:
            class_counts[category][role] += 1
    summary = dict(schema=SCHEMA, scope="development-design", cohort_sha256=cohort, revision=revision,
                   annotation=annotation, grid=grid, plan_code_sha256=json.loads(plan_code),
                   views=len(panel.views), objects=len(panel.pieces), pairs=pairs, frozen_pairs=frozen,
                   complete_design=pairs == frozen, questions=len(panel.questions), threshold=threshold, band=band,
                   objects_by_class=dict(sorted(class_counts.items())), studies=len(report),
                   outer_draws=OUTER_DRAWS, interval_draws=BOOTSTRAPS, seed=SEED, intervention_seeds=SEEDS,
                   candidate_objects_per_class=PER_CLASS, direction_effects=DIRECTION_EFFECTS,
                   alarm_increase_scenarios=ALARM_INCREASES, normal_alarm_tolerance=TOLERANCE,
                   planning_probability_target=POWER_TARGET, minimum_class_support=MIN_CLASS_SUPPORT,
                   independent_zero_event_n_for_two_pp=ZERO_EVENT_N,
                   unidentifiable=UNIDENTIFIABLE, formal_acceptance_size="insufficient-evidence")
    code = ("power.py", "power_stats.py", "effects.py", "effects_stats.py", "effects_reads.py")
    summary["analysis_code_sha256"] = {name: sha256(Path(__file__).with_name(name).read_bytes()).hexdigest()
                                       for name in code}
    data = dict(studies=report, operation_coverage=list(panel.operation_coverage(by_role)),
                hypothetical_zero_event_bounds={str(n): zero_event_upper(n) for n in ZERO_SIZES})
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".e002-power-", dir=output.parent) as staging:
        root = Path(staging) / "power"
        root.mkdir()
        (root / "scenarios.json").write_text(_json(data) + "\n", encoding="utf-8")
        (root / "POWER.md").write_text(_render(summary, report), encoding="utf-8")
        summary["files"] = {path.name: dict(bytes=path.stat().st_size, sha256=_hash_file(path))
                            for path in sorted(root.iterdir())}
        payload = _json(summary)
        (root / "summary.json").write_text(payload + "\n", encoding="utf-8")
        require(not output.exists() and not output.is_symlink(), "E002 power output already exists")
        root.rename(output)
    return json.loads(payload)
