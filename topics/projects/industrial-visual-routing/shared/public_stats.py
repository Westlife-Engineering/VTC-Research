from __future__ import annotations
from shared.statistics_utils import *
from shared.specs import *
from functools import lru_cache
from collections import Counter
import ast


@lru_cache(None)
def ocr_scorer():
    path = Path(os.environ["SRC"]).parent / "lmms-eval/lmms_eval/tasks/ocrbench/utils.py"
    assert digest(path) == "d4b69f0cbc46b706af56add2a8323e9f888a1b081bc022308cb0c81a18e41416"
    name = "ocrbench_process_results"
    (fn,) = [
        v for v in ast.parse(path.read_text()).body if isinstance(v, ast.FunctionDef) and v.name == name
    ]
    ns = {}
    exec(compile(ast.Module(body=[fn], type_ignores=[]), str(path), "exec"), ns)
    return ns[name]


def summarize(d, expected, byarm, base, paper=None, pairs=()):
    from s2prune import metrics

    w = weights(expected)
    size = w.sum(axis=1)
    out = []
    interval = []
    trans = []
    slices = []
    estimates = {}
    scores = {}
    for label, data in byarm.items():
        rows = aligned(data, expected)
        if d == "OCRBench":
            for s in expected:
                assert s["question_type"] == s["category"]
            for s, r in zip(expected, rows, strict=True):
                val = ocr_scorer()(s, [r["raw"]])["ocrbench_accuracy"]
                r["score"] = val["score"]
                r["final"] = val["prediction"]
            for c in sorted({s["category"] for s in expected}):
                cohort = [r for s, r in zip(expected, rows, strict=True) if s["category"] == c]
                slices.append(
                    dict(arm=label, category=c, n=len(cohort), total=sum(r["score"] for r in cohort))
                )
        else:
            for s, r in zip(expected, rows, strict=True):
                assert metrics.score_sample(r["raw"], s, d) == (r["final"], r["score"])
        x = scores[label] = np.asarray([r["score"] for r in rows], dtype=float)
        means = ratio(w @ x, size)
        m = estimates[label] = {"score": means}
        entry = dict(
            source=d,
            arm=label,
            n=len(rows),
            groups=len(set(s["group_id"] for s in expected)),
            mean=means[0],
            points=x.sum(),
            empty=sum(not r["raw"].strip() for r in rows),
            invalid=sum(not r["final"] for r in rows),
            mean_generated=np.mean([r["nt"] for r in rows]),
            cap=sum(r.get("stop") == "limit" or r["nt"] == 1024 for r in rows),
        )
        if d == "POPE":
            ref = metrics.pope_statistics([dict(gold=r["gold"], final_answer=r["final"]) for r in rows])
            refkey = np.array([r["gold"] == "yes" for r in rows])
            yp, yn = [np.array([r["final"] == a for r in rows]) for a in ("yes", "no")]
            tp = w @ (yp & refkey)
            tn = w @ (yn & ~refkey)
            fp = w @ (yp & ~refkey)
            fn = w @ (yn & refkey)
            pos = w @ refkey
            neg = w @ ~refkey
            f1 = ratio(2 * tp, np.maximum(2 * tp + fp + fn, 1))
            assert abs(ref["f1"] - f1[0]) < 1e-10
            m.update(f1=f1, tpr=ratio(tp, pos), fpr=ratio(fp, neg))
            entry.update(
                **ref,
                TP=int(tp[0]),
                FP=int(fp[0]),
                TN=int(tn[0]),
                FN=int(fn[0]),
                pos=int(pos[0]),
                neg=int(neg[0]),
                invalid_pos=int((pos - tp - fn)[0]),
                invalid_neg=int((neg - fp - tn)[0]),
                invalid_rate_pos=ratio(pos - tp - fn, pos)[0],
                invalid_rate_neg=ratio(neg - fp - tn, neg)[0],
                tpr=m["tpr"][0],
                fpr=m["fpr"][0],
                answer_yes=int(yp.sum()),
                answer_no=int(yn.sum()),
            )
        point = entry["points"] if d == "OCRBench" else 100 * entry.get("f1", entry["mean"])
        if paper and label in paper:
            entry.update(paper=paper[label], local_minus_paper=point - paper[label])
        out.append(entry)
    for label, control in list(
        dict.fromkeys([(l, base) for l in estimates if l != base] + list(pairs))
    ):
        a, b = estimates[label], estimates[control]
        common = dict(source=d, arm=label, reference=control)
        for metric in a:
            interval.append(dict(**common, metric=metric, **ci(a[metric] - b[metric])))
        if d != "TextVQA":
            trans.append(dict(**common, **transfer(scores[control], scores[label])))
    return out, interval, trans, slices
