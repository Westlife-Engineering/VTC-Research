"""Regression checks for persisted research records and concurrent Run registration."""

import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest


TOOLS = Path(__file__).resolve().parents[1] / "tools"


class RepositoryCommandTest(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        subprocess.run(["git", "init", "--quiet", self.root], check=True)
        topic_root = self.root / "topics"
        topic_root.mkdir()
        (topic_root / "README.md").write_text(
            "# 课题\n\n<!-- BEGIN GENERATED INDEX -->\n<!-- END GENERATED INDEX -->\n\n"
            "## 人工关系图\n\n保留的说明。\n",
            encoding="utf-8",
        )

    def cli(self, program, *arguments, code=0):
        completed = subprocess.run(
            [sys.executable, "-X", "utf8", TOOLS / f"{program}.py", "--root", self.root, *arguments],
            capture_output=True, text=True, encoding="utf-8",
        )
        self.assertEqual(completed.returncode, code, completed.stdout + completed.stderr)
        return completed.stdout + completed.stderr

    def test_topic_and_experiment_templates(self):
        self.cli("new_topic", "--topic", "scope", "--title", "待查新方向")
        self.cli("new_topic", "--topic", "scope", "--title", "重复 ID", "--category", "survey",
                 code=1)
        self.cli("new_experiment", "--topic", "scope", "--name", "new-question", code=1)
        self.cli("new_topic", "--topic", "confirmed", "--category", "project", "--title", "项目")
        self.cli("new_experiment", "--topic", "confirmed", "--name", "same-question")
        output = self.cli("new_experiment", "--topic", "confirmed", "--name", "same-question", code=1)
        self.assertIn("E001-same-question", output)
        self.cli("new_experiment", "--topic", "confirmed", "--name", "second-question")
        self.assertTrue((self.root / "topics/projects/confirmed/experiments/E002-second-question/PLAN.md").is_file())
        self.assertIn("保留的说明", (self.root / "topics/README.md").read_text(encoding="utf-8"))
        self.cli("validate_repository")

    def test_runs_are_independent_and_generated_metrics_are_checked(self):
        self.cli("new_topic", "--topic", "project", "--category", "project", "--title", "项目")
        self.cli("new_experiment", "--topic", "project", "--name", "question")
        experiment = self.root / "topics/projects/project/experiments/E001-question"
        report = experiment / "REPORT.md"
        report.write_text("<!-- BEGIN GENERATED METRICS -->\n<!-- END GENERATED METRICS -->\n",
                          encoding="utf-8")
        first_id = "20261206T120000Z-gpu39-" + "1" * 32
        second_id = "20261206T120000Z-gpu41-" + "2" * 32
        record = {"run_id": first_id, "kind": "inference", "status": "passed",
                  "artifact_uri": "ssh://gpu39/runs/one", "git_commit": "1" * 40,
                  "config_hash": "2" * 64, "command": "python run.py", "model_revision": "r1",
                  "dataset_revision": "val", "evaluator_revision": "r2", "environment": "python3.11",
                  "hardware": "gpu39", "gpu_hours": 1}
        first = self.root / "first.json"
        second = self.root / "second.json"
        first.write_text(json.dumps(record), encoding="utf-8")
        second.write_text(json.dumps(dict(record, run_id=second_id, kind="score-only",
                                          parent_run_ids=[first_id], hardware="gpu41",
                                          metrics=[{"name": "score", "value": 10}])), encoding="utf-8")
        common = ["--topic", "project", "--experiment", "E001", "--record"]
        self.cli("register_run", *common, second, code=1)
        self.cli("register_run", *common, first)
        self.cli("register_run", *common, first)
        self.cli("register_run", *common, second)
        first.write_text(json.dumps(dict(record, status="failed")), encoding="utf-8")
        self.cli("register_run", *common, first, code=1)
        self.cli("build_index")
        self.cli("build_index", "--check")
        self.cli("validate_repository")
        runs_path = experiment / "results/runs.jsonl"
        run_ids = [json.loads(line)["run_id"] for line in runs_path.read_text().splitlines()]
        self.assertEqual(run_ids, [first_id, second_id])
        self.assertIn(second_id, report.read_text(encoding="utf-8"))
        report.write_text(report.read_text(encoding="utf-8").replace(" | 10 |", " | 99 |"),
                          encoding="utf-8")
        self.assertIn("REPORT.md", self.cli("validate_repository", code=1))

    def test_two_experiments_allocated_concurrently(self):
        self.cli("new_topic", "--topic", "project", "--title", "研究", "--category", "project")
        commands = [
            [sys.executable, "-X", "utf8", TOOLS / "new_experiment.py", "--root", self.root,
             "--topic", "project", "--name", name]
            for name in ("alpha", "beta")
        ]
        processes = [subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
                     for cmd in commands]
        for process in processes:
            _, err = process.communicate(timeout=30)
            self.assertEqual(process.returncode, 0, err)
        directory = self.root / "topics/projects/project/experiments"
        self.assertEqual(sorted(p.name[:4] for p in directory.iterdir() if p.is_dir()),
                         ["E001", "E002"])
        self.cli("build_index", "--check")
        allocated = self.cli("register_run", "--new-id", "--host", "gpu39").strip()
        self.assertRegex(allocated, r"^[0-9]{8}T[0-9]{6}Z-gpu39-[0-9a-f]{32}$")

    def test_relative_links_and_reference_style(self):
        readme = self.root / "README.md"
        readme.write_text("# 中文标题\n\n[锚点](#中文标题)\n\n[说明][r]\n\n"
                          "[r]: topics/README.md\n\n[知识库](../MLLM/wiki/asset.md)\n",
                          encoding="utf-8")
        output = self.cli("validate_repository", "--links-only")
        self.assertIn("MLLM references (outside this checkout): 1", output)
        readme.write_text(readme.read_text(encoding="utf-8").replace("topics/README", "topic/README"),
                          encoding="utf-8")
        self.assertIn("missing link target topic/README.md",
                      self.cli("validate_repository", "--links-only", code=1))


if __name__ == "__main__":
    unittest.main()
