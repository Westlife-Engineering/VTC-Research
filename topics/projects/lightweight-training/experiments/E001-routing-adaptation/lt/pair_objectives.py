"""P3 paired inspection. Each view is read once for its own valid single questions."""
from collections import Counter
from hashlib import sha256
import math
from pathlib import Path

import torch
from torch.nn import functional as F

from .data_build import NONE, require
from .pair_fields import FIELDS, SIDES, examples, identity, pair_aux_fields, pair_fields

PANEL = {"visible": 2., "invisible": 1., "normal": .5}


def prepare(rows, c):
    """Called after grouped_pairs validated the full original visibility manifest."""
    require(c["action"] == "train" and c["fields"] == list(FIELDS) and c["balance"] == "panel",
            "P3 requires the three single questions and panel balance")
    require(c["objects_per_step"] == 8 and c["routes"] == ["wide"] and c["slots"] == [0]
            and c.get("feature") in (None, "map"), "expected eight objects and one wide reference")
    require(c["pair_mode"] in ("task", "probe", "change", "permuted")
            and c["pair_target"] in ("vis", "all") and c.get("gamma", 1.) == 1.,
            "invalid P3 objective")
    require(c.get("probe_terms", ["change"]) == ["change"] and c.get("probe_steps", 3) == 3,
            "probe the first three batches, change only")
    if c["pair_mode"] in ("change", "permuted"):
        weight = c.get("pair_weights", {}).get("change", 0.)
        require(math.isfinite(weight) and 0 < weight <= 1., "use the same-object change probe weight")
    return pair_fields(rows, c["pair_fields"])


def stream_info(rows, c):
    from .locks import digest
    return dict(pair_fields=c["pair_fields"], pair_target=c["pair_target"], derived=identity(rows),
                objectives_sha256=digest(__file__),
                fields_sha256=digest(Path(__file__).with_name("pair_fields.py")))


def view_ce(view, scores):
    """The caller averages over the two views and eight objects, without object renormalization."""
    require(scores.keys() == view["questions"].keys() and {"vis", "type"} <= scores.keys()
            and scores.keys() <= set(FIELDS), "view field coverage")
    losses = [-scores[f].float().log_softmax(0)[q["target"]] for f, q in view["questions"].items()]
    return torch.stack(losses).mean() * PANEL[view["visibility"]]


def _margin(q, values, positive, negative):
    order = [q["option_ids"][l] for l in q["letters"]]
    require(values.shape == (len(order),) and positive != negative and
            positive in order and negative in order, "unavailable semantic contrast")
    return values[order.index(positive)].float() - values[order.index(negative)].float()


def change_terms(left, right, a, b, fields, gamma=1.):
    """Hinges use the actual positive view's semantic answer on both independently read views."""
    state = left["visibility"], right["visibility"]
    if state == ("normal", "normal"):
        require(left["group_id"] == right["group_id"], "mispaired normals")
        return {}
    require(set(state) == {"visible", "invisible"} and "vis" in fields, "expected a change pair")
    p, n, x, y = (left, right, a, b) if state[0] == "visible" else (right, left, b, a)
    terms = {}
    for f in fields:
        require(f in x and f in y, "change field lacks paired supervision")
        qp, qn = p["questions"][f], n["questions"][f]
        positive = qp["semantic_answer"]
        negative = "No" if f == "vis" else NONE
        require(qn["semantic_answer"] == negative, "expected negative view answer")
        gap = _margin(qp, x[f], positive, negative) - _margin(qn, y[f], positive, negative)
        terms[f] = F.relu(gamma - gap)
    return terms


def _read(host, model, view, c, step, source, side, fields, audit):
    from .host import tensor_hash
    from .learn import inputs, slot_info
    from .worker import dump
    routes = host.images(view, c["slots"], must_hit=c.get("require_cache", True))
    slots = inputs(routes, c["routes"][0], c["k"], c)
    questions = view["questions"]
    packed = [host.pack(slots, q, model) for q in questions.values()]
    logits = host.logits(packed)
    scores, records = {}, []
    for (f, q), item, vec in zip(questions.items(), packed, logits, strict=True):
        options = vec[item[2]].float()
        scores[f] = options
        records.append(dict(field=f, qid=q["question_id"], target=q["target"], change_eligible=f in fields,
                            order=[q["option_ids"][l] for l in q["letters"]],
                            prompt_sha256=sha256(q["prompt"].encode()).hexdigest(),
                            positions=tensor_hash(item[1]), length=len(item[0]),
                            logits=options.detach().tolist()))
    dump(audit, dict(step=step, source_group=source, side=side, group_id=view["group_id"],
                     view_id=view["view_id"], supports=view["support_view_ids"][:1],
                     visibility=view["visibility"], slots=slot_info(slots), questions=records))
    return scores


def update(host, model, batch, c, step, weights, audit):
    """Accumulate one 16-view Task and one four-object Change gradient per training update."""
    mode = c["pair_mode"]
    allowed = pair_aux_fields(batch)
    require(len(batch) == 8 and Counter(p["relation"] for p in batch) == dict(change=4, stable=4),
            "invalid P3 bundle")
    probe = mode == "probe"
    weight = weights.get("change", 0.)
    if probe:
        up = model.up.weight
        grads = {k: torch.zeros_like(up) for k in ("task", "change")}
    totals, counts, hinge, used = Counter(), Counter(), Counter(), Counter()
    for left, right in examples(batch, permuted=mode == "permuted"):
        gid = left["group_id"]
        fields = ("vis",) if c["pair_target"] == "vis" else allowed[gid]
        if left["visibility"] == "normal":
            fields = ()
        x, y = (_read(host, model, v, c, step, gid, s, fields, audit)
                for s, v in zip(SIDES, (left, right), strict=True))
        counts.update(x.keys())
        counts.update(y.keys())
        task = (view_ce(left, x) + view_ce(right, y)) / 16
        terms = change_terms(left, right, x, y, fields, c.get("gamma", 1.))
        change = torch.stack(list(terms.values())).mean()/4 if terms else None
        if probe:
            grads["task"].add_(torch.autograd.grad(task, up, retain_graph=bool(terms))[0])
            if terms:
                grads["change"].add_(torch.autograd.grad(change, up)[0])
        elif terms and weight:
            (task + weight*change).backward()
        else:
            task.backward()
        totals["ce"] += float(task.detach())
        if terms:
            totals["change"] += float(change.detach())
            for f, term in terms.items():
                hinge[f] += float(term.detach())
                used[f] += 1
            del term
        del x, y, task, terms, change
    require(used["vis"] == 4 and counts["vis"] == counts["type"] == 16, "bad P3 coverage")
    stats = dict(ce=totals["ce"], change=totals["change"], weights={"change":weight},
                 effective=dict(task=8, change=4), task_views=dict(counts), change_pairs=dict(used),
                 hinge_mean={f:hinge[f]/used[f] for f in used})
    if probe:
        norms = {k:float(g.norm()) for k,g in grads.items()}
        require(all(math.isfinite(v) for v in norms.values()), "nonfinite probe")
        cosine = F.cosine_similarity(grads["task"].flatten(), grads["change"].flatten(), dim=0)
        stats.update(norms=norms, task_cosine={"change":float(cosine) if all(norms.values()) else None})
    return stats
