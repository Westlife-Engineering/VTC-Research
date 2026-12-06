"""Validate native sample coverage and align both sides of every comparison."""

import csv
import json
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean
from protocol import ARMS, METRICS, TASKS


def lines(path):
    with path.open() as f:
        return [json.loads(line) for line in f]


def indexed(rows, n):
    result = {int(r["doc_id"]): r for r in rows}
    if len(rows) != n or set(result) != set(range(n)):
        raise ValueError(f"Expected {n} distinct contiguous native doc IDs")
    return result


def answer(row):
    value = row.get("filtered_resps")
    while isinstance(value, list) and len(value) == 1:
        value = value[0]
    if not isinstance(value, str):
        raise ValueError(f"Malformed answer: {row['doc_id']}")
    return value


def files(folder, task):
    (result,) = folder.rglob("*_results.json")
    (samples,) = folder.rglob(f"*_samples_{task}.jsonl")
    return result, samples


def validate(folder, task, n, audit=None):
    result, samples = files(folder, task)
    report = json.loads(result.read_text())
    rows = indexed(lines(samples), n)
    trace = indexed(lines(folder / "trace.jsonl"), n)
    assert report["n-samples"][task]["effective"] == n
    metric = METRICS[task]
    score = report["results"][task][metric + ",none"]
    for i, r in rows.items():
        answer(r)
        assert trace[i]["pixels"] and metric in r
    if audit is not None:
        audit["empty_answers"] = sum(not answer(row).strip() for row in rows.values())
    vals = [r[metric] for r in rows.values()]
    expected = (
        sum(v["score"] for v in vals) / 1000 if task == "ocrbench" else mean(vals)
    )
    assert abs(float(score) - expected) < 1e-7, (score, expected)
    return float(score)


def pair(left, right, i):
    a, t = left
    b, u = right
    for key in ("prompt", "mask", "pixels", "source_rgb", "size", "options", "vit"):
        assert t[i][key] == u[i][key], (i, key)
    for key in ("input", "target"):
        assert a[i][key] == b[i][key], (i, key)


def load(folder, task, n):
    return indexed(lines(files(folder, task)[1]), n), indexed(
        lines(folder / "trace.jsonl"), n
    )


def write_csv(path, rows):
    if not rows:
        return
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def diagnosis(task, paths, out):
    from offline_tasks import native

    ds = native(task).test_docs()
    if "image" in ds.column_names:
        ds = ds.remove_columns("image")
    n = TASKS[task]
    left = load(paths["vanilla"], task, n)
    summary = []
    for arm in list(ARMS)[1:]:
        right = load(paths[arm], task, n)
        buckets = defaultdict(Counter)
        changes = Counter()
        examples = []
        sums = Counter()
        delta_bins = Counter()
        sources = set()
        with (out / f"{task}-{arm}-pairs.jsonl").open("w") as f:
            for i in range(n):
                pair(left, right, i)
                doc = ds[i]
                r, s = left[0][i], right[0][i]
                pix = left[1][i]
                w, h = pix["size"]
                category = doc.get("question_type") or ", ".join(
                    doc.get("question_types") or ["unlabeled"]
                )
                source = (
                    (str(doc["ucsf_document_id"]), str(doc["ucsf_document_page_no"]))
                    if task == "docvqa_val"
                    else pix["source_rgb"]
                )
                sources.add(source)
                truth = doc.get("answers", doc.get("answer"))

                def scores(row):
                    if task == "docvqa_val":
                        return [float(row["anls"])]
                    score = row["ocrbench_accuracy"]["score"]
                    answers = truth if isinstance(truth, list) else [truth]
                    norm = lambda x: x.strip().replace("\n", " ").replace(" ", "")
                    fixed = (
                        int(any(norm(x) in norm(answer(row)) for x in answers))
                        if doc["dataset"] == "HME100k"
                        else score
                    )
                    return [score, fixed]

                a, b = scores(r), scores(s)
                for label, x, y in zip(["native", "hme_casefix"], a, b):
                    transition = f"{int(x==1)}->{int(y==1)}"
                    buckets[(label, "all", "all")][transition] += 1
                    for by, group in [
                        ("category", category),
                        (
                            "source_pixels",
                            str(
                                next(
                                    (
                                        v
                                        for v in [250000, 500000, 1000000, 2000000]
                                        if w * h <= v
                                    ),
                                    ">2000000",
                                )
                            ),
                        ),
                        ("input_visual_tokens", "576"),
                    ]:
                        buckets[(label, by, group)][transition] += 1
                    sums[label + "_vanilla"] += x
                    sums[label + "_fourier"] += y
                delta = b[0] - a[0]
                changes["up" if delta > 0 else "down" if delta < 0 else "equal"] += 1
                delta_bins[round(delta, 2)] += 1
                record = dict(
                    doc_id=i,
                    category=category,
                    size=[w, h],
                    original=576,
                    retained=ARMS[arm],
                    question=doc["question"],
                    target=truth,
                    vanilla=answer(r),
                    fourier=answer(s),
                    vanilla_scores=a,
                    fourier_scores=b,
                    delta=delta,
                )
                f.write(json.dumps(record, ensure_ascii=False) + "\n")
                if a[0] == 1 and b[0] < 1:
                    examples.append(record)
        strata = [
            dict(
                scoring=k[0],
                by=k[1],
                bucket=k[2],
                n=sum(v.values()),
                both=v["1->1"],
                lost=v["1->0"],
                gained=v["0->1"],
                neither=v["0->0"],
            )
            for k, v in buckets.items()
        ]
        write_csv(out / f"{task}-{arm}-strata.csv", strata)
        examples.sort(key=lambda r: (r["delta"], r["doc_id"]))
        (out / f"{task}-{arm}-top25.json").write_text(
            json.dumps(examples[:25], ensure_ascii=False, indent=2)
        )
        summary.append(
            dict(
                arm=arm,
                n=n,
                unique_sources=len(sources),
                source_key=(
                    "UCSF document/page"
                    if task == "docvqa_val"
                    else "RGB content SHA256"
                ),
                score_sums=dict(sums),
                movement=dict(changes),
                native_delta_histogram_rounded_2dp=dict(delta_bins),
                visual_per_image=ARMS[arm],
                visual_per_question=ARMS[arm],
            )
        )
    (out / f"{task}-summary.json").write_text(json.dumps(summary, indent=2))
