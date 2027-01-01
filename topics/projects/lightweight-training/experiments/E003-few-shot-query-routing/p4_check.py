"""Standalone P4 replay and backward check on the frozen deployment host."""

import json
from pathlib import Path

import torch

from lt.host import tensor_hash
from lt.locks import digest
from lt.routes import route
from position_extra import P4, differentiable_rope, with_offsets



def _write(path, report):
    with path.open("x") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write("\n")


def _case(host, features, row, k, out, case_id):
    support = route("pool", features.refs[0], [], 16)
    query = features.route("wide", k)
    indices = query["idx"]
    question = row["questions"]["vis"]
    packed = host.pack([support, query], question)
    embeddings, positions, choices, spans = packed
    start, end = spans[-1]
    fixed = torch.tensor([1, -1], device=positions.device).expand(k, 2)
    fixed_positions = positions.clone()
    fixed_positions[1:, start:end] += fixed.T
    offset_positions = with_offsets(positions, start, fixed.float())
    zero = torch.zeros_like(fixed, dtype=torch.float32)
    zero_positions = with_offsets(positions, start, zero)

    def logits(table):
        return host.logits([(embeddings, table, choices, spans)])[0]

    native_forward = host.lm.rotary_emb.forward
    with torch.no_grad():
        p0 = logits(positions).float()
        fixed_native = logits(fixed_positions).float()
        with differentiable_rope(host.lm):
            zero_p4 = logits(zero_positions).float()
            fixed_p4 = logits(offset_positions).float()

    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(42)
        head = P4().to(host.device)
    with torch.enable_grad(), differentiable_rope(host.lm):
        offsets = head(indices)
        grad_logits = logits(with_offsets(positions, start, offsets))
        loss = -grad_logits[choices].log_softmax(-1)[question["target"]]
        offset_grad, weight_grad = torch.autograd.grad(
            loss, (offsets, head.network[-1].weight)
        )
    frozen = all(parameter.grad is None for parameter in host.model.parameters())

    evidence = out / f"{case_id}.pt"
    values = dict(p0=p0, zero_p4=zero_p4, fixed_native=fixed_native, fixed_p4=fixed_p4,
                  grad_logits=grad_logits, positions=positions, zero_positions=zero_positions,
                  fixed_positions=fixed_positions, offset_positions=offset_positions,
                  offsets=offsets, offset_grad=offset_grad, weight_grad=weight_grad)
    torch.save({key: value.detach().cpu() for key, value in values.items()}, evidence)

    def comparison(expected, actual):
        delta = (expected - actual).abs()
        return dict(max_logit_diff=delta.max().item(), candidate_max_logit_diff=delta[choices].max().item(),
                    expected_first=expected.argmax().item(), actual_first=actual.argmax().item())

    report = dict(
        view_id=row["view_id"], group_id=row["group_id"], question_id=question["question_id"],
        router_support_ids=row["support_view_ids"], llm_support_ids=row["support_view_ids"][:1],
        k=k, query_indices=indices.tolist(), visual_spans=spans, choices=list(choices),
        target=question["target"], embedding_sha256=tensor_hash(embeddings),
        position_sha256=tensor_hash(positions), evidence=evidence.name, evidence_sha256=digest(evidence),
        zero=comparison(p0, zero_p4), fixed=comparison(fixed_native, fixed_p4),
        grad_zero=comparison(p0, grad_logits.detach()),
        integer_effect=comparison(p0, fixed_native), frozen=frozen, loss=loss.item(),
        offset_grad_l2=offset_grad.float().norm().item(),
        weight_grad_l2=weight_grad.float().norm().item(),
    )
    checks = dict(
        zero_positions=torch.equal(zero_positions, positions),
        fixed_positions=torch.equal(offset_positions, fixed_positions),
        zero_head=bool((offsets == zero).all()),
        zero_logits=torch.equal(zero_p4, p0),
        fixed_logits=torch.equal(fixed_p4, fixed_native),
        finite_grad=bool(torch.isfinite(offset_grad).all() and torch.isfinite(weight_grad).all()),
        nonzero_grad=bool(offset_grad.count_nonzero() and weight_grad.count_nonzero()),
        frozen_host=frozen,
        restored_forward=host.lm.rotary_emb.forward == native_forward,
    )
    report["checks"] = checks
    _write(out / f"{case_id}.json", report)
    failed = [check for check, passed in checks.items() if not passed]
    if failed:
        raise RuntimeError(f"P4 replay failed for {case_id} ({', '.join(failed)}); evidence: {evidence}")
    return report


def run(host, rows, out):
    """Record exact inference replay and candidate-CE backward for each supplied row."""
    if not rows or host.device.type != "cuda" or torch.is_inference_mode_enabled():
        raise ValueError("P4 replay requires an active CUDA Host, train rows and autograd support")
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    if any(out.iterdir()):
        raise FileExistsError(f"P4 replay requires an empty evidence directory: {out}")
    reports = []
    for item, row in enumerate(rows):
        if len(row["support_view_ids"]) != 2 or len(set(row["support_view_ids"])) != 2:
            raise ValueError("P4 replay expects an original row with distinct A/B support views")
        features = host.images(row, slots=(0, 1), cache=False)
        for k in (16, 64):
            reports.append(_case(host, features, row, k, out, f"{item:02d}-k{k}"))
    result = dict(success=True, model_receipt=host.lock, backend="sdpa", torch=str(torch.__version__),
                  device=torch.cuda.get_device_name(host.device), cases=reports)
    _write(out / "summary.json", result)
    return result
