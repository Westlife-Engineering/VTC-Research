"""Exercise the CPU scorer with fabricated generations over the locked question roster."""
from __future__ import annotations

import csv
import gzip
import math
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from ivt.spec import RUNS, digest, put, read, sha, stable
from real_eval import paired, scoring
from real_eval.stimuli import Cohort, DESIGN


HASH = "a" * 64
SCRATCH = RUNS / "E001" / "tmp-score"


def fabricated(source, stim, arm, proj, edge, response, s=0.0):
    scale = float(arm.removeprefix("resize-")) if arm.startswith("resize-") else 1.0
    side = math.floor(edge * scale / 28 + 0.5)
    n = side * side if stim.native_image else 0
    chosen = None
    if arm != "full" and not arm.startswith("resize-"):
        divisor = int(arm.rsplit("-", 1)[1])
        chosen = list(range((2*n + divisor) // (2*divisor)))
    k = n if chosen is None else len(chosen)
    options = [9454, 2753] if stim.kind == "binary" else list(range(10, 10 + len(stim.labels)))
    logits = [s, 0.0] if stim.kind == "binary" else [float(i) for i in range(len(options))]
    score = dict(yes=-40.0+s, no=-40.0, s=s) if stim.kind == "binary" else {}
    return dict(source=source, native_image=stim.native_image, question_id=stim.question_id,
                kind=stim.kind, variant=stim.variant, repeat=stim.repeat, prompt_hash=digest(stim.prompt),
                arm=arm, projection=proj, edge=edge, generated_ids=[101, 151645], raw_response=response,
                first_id=101, nt=2, stop="eos", n=n, k=k, reference_n=0, text_n=15, length=k+15,
                grid=[[1, 2*side, 2*side]] if n else [], position_hash=HASH,
                pre_position_hash=HASH, visual_hash=HASH, input_hash=HASH, first_hash=HASH,
                selected=chosen, selected_sha=None if chosen is None else HASH, trace={},
                option_ids=options, option_logits=logits, **score)


def write_run(base, cohort, *, group, scope, name, response, arms=("full",), projections=("last",),
              edge=672, index=0, total=1):
    folder = base / name
    out = folder / "output"
    out.mkdir(parents=True)
    names = cohort.select(scope, index, total)
    count = 0
    data_path = out / "answers.jsonl.gz"
    with gzip.open(data_path, "wt") as handle:
        for source in names:
            for request in cohort.batches[group][source]:
                for arm in arms:
                    for proj in projections:
                        answer, score = response(source, request, arm, proj)
                        row = fabricated(source, request, arm, proj, edge, answer, score)
                        handle.write(stable(row) + "\n")
                        count += 1
    put(out / "summary.json", dict(group=group, scope=scope, names=names, index=index, total=total,
        requests=count, cohort_sha256=cohort.sha, outputs_sha256=sha(data_path),
        arms=arms, projections=projections, edge=edge))
    put(folder / "request.json", dict(run_id=name, source=HASH, git="1"*40,
        cmd=["python", "-m", "real_eval.quality"],
        module="real_eval.quality", experiment="E001"))
    files = {str(p.relative_to(folder)): [p.stat().st_size, sha(p)] for p in out.iterdir()}
    put(folder / "exit.json", dict(run_id=name, rc=0, conflict=False, files=files))
    return folder


def rows_of(folder, name):
    files = sorted(folder.glob(f"{name}.csv")) or sorted(folder.glob(f"{name}.*.csv"))
    output = []
    for path in files:
        if path.stat().st_size >= 1_000_000:
            raise AssertionError("oversized aggregate")
        with path.open(newline="") as stream:
            output.extend(csv.DictReader(stream))
    return output


class ScoringTests(unittest.TestCase):
    def test_strict_response_and_only_one_optional_period(self):
        for text, strict, optional in (
            (" A\n", "A", "A"), ("A.", None, "A"), ("A..", None, None),
            ("A .", None, None), ("a", None, None), ("A: option", None, None),
        ):
            row = dict(kind="type", nt=2, raw_response=text)
            self.assertEqual(scoring.parse(row), strict)
            self.assertEqual(scoring.parse(row, period=True), optional)
        self.assertIsNone(scoring.parse(dict(kind="type", nt=9, raw_response="A")))
        self.assertEqual(scoring.parse(dict(kind="binary", nt=2, raw_response=" yes\n")), "Yes")
        self.assertIsNone(scoring.parse(dict(kind="binary", nt=33, raw_response="Yes")))

    def test_ties_in_continuous_ranking_and_piece_pair_bootstrap(self):
        q = lambda piece, answer: paired.Question("", "", "cat", piece, "pair", "C1",
                                                   "visible", "tiny", "binary", answer, answer, {})
        questions = {"p":q("1", "Yes"), "p2":q("1", "Yes"), "n":q("2", "No")}
        readings = {
            key: paired.Reading.from_row(dict(kind="binary", nt=1, raw_response="No", s=0.0), 0)
            for key in questions
        }
        summary = paired.ranking(questions.keys(), questions, readings)
        self.assertEqual(summary["auroc"], 0.5)
        self.assertAlmostEqual(summary["ap"], 2/3)
        changed = paired.paired_transition(list(questions), questions, lambda _: False, lambda k: k != "n")
        self.assertEqual((changed["pieces"], changed["n"], changed["wrong_to_right"]), (2, 3, 2))
        self.assertEqual(changed["bootstrap_draws"], 2000)
        swapped = paired.paired_transition(list(questions), questions, lambda _: False, lambda _: True, swap=True)
        self.assertEqual((swapped["clusters"], swapped["bootstrap_draws"]), (1, 0))

    @unittest.skipUnless((DESIGN / "summary.json").is_file(),
                         "requires the locked local design roster")
    def test_cpu_cli_freeze_and_score_on_fabricated_outputs(self):
        SCRATCH.mkdir(parents=True, exist_ok=True)
        cohort = Cohort()
        questions, controls, _ = paired.roster(cohort)
        order = {key: i for i, key in enumerate(cohort.keys["calibration"], 1)}
        with tempfile.TemporaryDirectory(prefix="test-real-score-", dir=SCRATCH) as temp:
            root = Path(temp)

            def normal(source, stimulus, arm, projection):
                i = order[source]
                return "No", (i-228) / 16 + (stimulus.repeat-1) * (i % 4) / 16

            a = write_run(root, cohort, group="calibration", scope="calibration", name="cal-a",
                          response=normal, index=0, total=2)
            b = write_run(root, cohort, group="calibration", scope="calibration", name="cal-b",
                          response=normal, index=1, total=2)
            with self.assertRaisesRegex(ValueError, "all three repeats"):
                partial, sources = scoring.collect([a], cohort, {"calibration"})
                scoring.calibration(partial, cohort, sources)
            listing = root / "cal-runs.txt"
            listing.write_text("# synthetic CPU fixture\ncal-a\ncal-b\n")
            path = root / "threshold.json"
            scoring.main(["freeze-calibration", "--run-list", str(listing), "--output", str(path)])
            frozen = read(path)
            self.assertEqual((frozen["rank"], frozen["n"], frozen["threshold"], frozen["noise_band"]),
                             (228, 240, 0.0, 0.375))
            self.assertEqual((frozen["repeats"][0]["above"], frozen["repeats"][0]["equal"]), (12, 1))

            def original(source, stimulus, arm, projection):
                truth = questions[stimulus.question_id].truth
                score = 0.0 if truth in ("Yes", "No") else 0.5
                return (truth + "." if arm == "div-3" and stimulus.kind != "binary" else truth), score

            def control(source, stimulus, arm, projection):
                return controls[stimulus.question_id, stimulus.variant].truth, 0.0

            quick = write_run(root, cohort, group="original", scope="quick", name="quick",
                              response=original, arms=("full", "div-3"), projections=("last", "all"))
            edge = write_run(root, cohort, group="original", scope="quick", name="1024",
                             response=original, edge=1024)
            variants = write_run(root, cohort, group="control", scope="quick", name="quick-controls", response=control)
            output = root / "report"
            scoring.main(["score", "--run", str(quick), "--run", str(edge), "--run", str(variants),
                          "--calibration", str(path), "--output", str(output)])
            all_quality = rows_of(output, "quality")
            hits = [r for r in all_quality if r["cohort"] == "quick" and r["arm"] == "div-3"
                    and r["projection"] == "last" and r["kind"] == "type" and r["slice"] == "all"]
            self.assertEqual({r["rule"]: (r["accuracy"], r["invalid"]) for r in hits},
                             {"generated": ("0", "8"), "period": ("1", "0")})
            self.assertTrue(all(r["cohort"] == "quick" for r in all_quality))
            self.assertTrue(any(r["n_max"] == "1369" for r in all_quality if r["edge"] == "1024"))
            control_rows = [r for r in rows_of(output, "controls") if r["variant"] == "swapped-image"
                            and r["rule"] == "generated" and r["kind"] == "binary" and r["slice"] == "all"]
            self.assertEqual((control_rows[0]["after"], control_rows[0]["original_truth_correct"]), ("8", "0"))
            self.assertEqual(control_rows[0]["clusters"], "4")
            table_paths = (output / name for name in read(output / "provenance.json")["tables"])
            first_id = next(iter(questions))
            self.assertTrue(all(first_id not in p.read_text() for p in table_paths))
            with self.assertRaisesRegex(ValueError, "overlapping predictions"):
                scoring.collect([quick, quick], cohort, {"original"})
            with (a / "output/answers.jsonl.gz").open("ab") as artifact:
                artifact.write(b"0")
            with self.assertRaisesRegex(ValueError, "launcher receipt"):
                scoring.load_run(a, cohort, {"calibration"})

    def test_csv_size_and_header_continuity(self):
        SCRATCH.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(prefix="test-real-csv-", dir=SCRATCH) as temp:
            root = Path(temp)
            with patch.object(paired, "FILE_LIMIT", 60):
                names = paired.write_table(root, "long", [{"number": n, "info": "工件"} for n in range(15)])
            self.assertGreater(len(names), 1)
            self.assertEqual([int(row["number"]) for row in rows_of(root, "long")], list(range(15)))


if __name__ == "__main__":
    unittest.main()
