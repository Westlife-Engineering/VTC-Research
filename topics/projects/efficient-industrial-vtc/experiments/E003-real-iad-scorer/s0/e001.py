"""Run trained S0 rankings through the existing E001 compaction and generation path."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import platform
from string import ascii_uppercase
import sys

import torch

from .capture import TRAIN_GRID
from .geometry import MODEL_REVISION, WIDTH
from .head import budget_count, image_scores, peak_quadrant, rank_rows, select_rows
from .records import Sources, canonical, read_json, sha_bytes, sha_file


BINARY = "Does this image show a defective product or surface? Answer yes or no only."


def host_components():
    root = Path(__file__).resolve().parents[2] / "E001-lightweight-routing"
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
    from ivt import model, route, spec
    from e007 import common, features, vision

    if spec.PROMPT != BINARY or spec.BASELINE != MODEL_REVISION:
        raise ValueError("E001 host revision or binary prompt changed")
    if (
        model.masked_forward is not vision.masked_forward
        or model.tensor_hash is not features.tensor_hash
        or model.import_qwen is not vision.import_qwen
    ):
        raise ValueError("E001 host helpers do not resolve to the expected E007 implementation")
    model_files = {
        "assets": spec.RUNS / "provenance/assets.json",
        **{mod.__name__: Path(mod.__file__) for mod in (model, route, spec, common, features, vision)},
    }
    identity = dict(
        files={name: sha_file(path) for name, path in model_files.items()},
        python=platform.python_version(), platform=platform.platform(),
        torch=str(torch.__version__), transformers=model.transformers.__version__,
        cuda_build=torch.version.cuda,
    )
    return model.Host, sha_bytes(canonical(identity))


@dataclass(frozen=True)
class Question:
    question_id: str
    view_id: str
    text: str
    options: tuple[str, ...]

    def __post_init__(self):
        fields = (self.question_id, self.view_id, self.text, *self.options)
        if not all(
            isinstance(field, str) and bool(field) and field.strip() == field and field.isprintable()
            for field in fields
        ):
            raise ValueError("questions need single-line, nonempty IDs, text and options")
        if self.text == BINARY and not self.options:
            return
        if not 2 <= len(self.options) <= len(ascii_uppercase) or len(set(self.options)) != len(self.options):
            raise ValueError("invalid multiple-choice menu")

    @property
    def labels(self):
        return ascii_uppercase[:len(self.options)] if self.options else ("Yes", "No")

    @property
    def prompt(self):
        if not self.options:
            return self.text
        menu = [f"{label}. {option}" for label, option in zip(self.labels, self.options, strict=True)]
        return "\n".join((self.text, *menu, "Answer with one option letter only."))


def design_questions(path: Path, sha256: str, sources: Sources) -> tuple[Question, ...]:
    raw = read_json(path, sha256)
    if set(raw) != {"schema", "source_sha256", "role", "questions"} or (
        raw["schema"] != "e003-questions-v1"
        or raw["source_sha256"] != sources.sha256
        or raw["role"] != "design"
    ):
        raise ValueError("expected an independently frozen design question manifest")
    questions = []
    seen = set()
    for item in raw["questions"]:
        if set(item) != {"question_id", "view_id", "text", "options"} or not isinstance(item["options"], list):
            raise ValueError("question manifest includes undeclared data or invalid menu")
        question = Question(**dict(item, options=tuple(item["options"])))
        sources.manifest.require(question.view_id, "design")
        if question.question_id in seen:
            raise ValueError(f"duplicate question {question.question_id!r}")
        seen.add(question.question_id)
        questions.append(question)
    if not questions:
        raise ValueError("empty design question manifest")
    return tuple(questions)


@torch.no_grad()
def answers_for_view(host, head, original_rgb, questions: tuple[Question, ...]):
    """Encode and route each request independently. E001 retains the original M-RoPE."""
    if not questions or len({question.view_id for question in questions}) != 1:
        raise ValueError("expected a nonempty question slice for one image")
    previous_rank, previous_hash = None, None
    for question in questions:
        prompt = host.prepare(original_rgb, question.prompt, check=True)
        if prompt.shape != (TRAIN_GRID.h, TRAIN_GRID.w) or prompt.ref_n or prompt.query.shape != (TRAIN_GRID.n, WIDTH):
            raise ValueError("expected the complete 672px query-only merger grid")
        logits = head(prompt.query, TRAIN_GRID)
        rank = rank_rows(logits)
        if previous_rank is not None and not torch.equal(previous_rank, rank):
            raise ValueError("S0 ranking differed for the same query under another prompt")
        previous_rank = rank
        maximum, top_fraction = image_scores(logits)
        direct = dict(max=float(maximum), top_one_percent=float(top_fraction),
                      quadrant=peak_quadrant(logits, TRAIN_GRID))
        try:
            ids = host.options(prompt, question.labels)
        except AssertionError as exc:
            if str(exc) != "non-single-ID option requires a separate likelihood readout":
                raise
            ids = []

        runs = ((1, None), *((d, select_rows(rank, budget_count(len(rank), d))) for d in (3, 8)))
        for divisor, keep in runs:
            out = host.answer(prompt, keep, "last", limit=8 if question.options else 32, check=True)
            result = host.result(prompt, keep, out, ids, detail=True)
            if previous_hash is not None and result["visual_hash"] != previous_hash:
                raise ValueError("host changed full visual features for the same query under another prompt")
            previous_hash = result["visual_hash"]
            response = result["raw_response"].strip()
            result.update(
                question_id=question.question_id, view_id=question.view_id, divisor=divisor,
                projection="last", answer=response if response in question.labels else None,
                option_diagnostic="first-token" if ids else "sequence-likelihood-pending",
                direct_scores=direct,
            )
            yield result
