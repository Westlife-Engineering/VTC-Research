"""One batch is a run. Each job owns whole image groups in immutable logical shards."""

from shared.specs import *
import itertools, random, collections


def reviewed_trodo(rows):
    # Original pilots retain their recorded labels. Apply this overlay to
    # held-out inference, scoring and a separate dev sensitivity calculation.
    sheet = load(R / "inputs/TRODO.review.json")
    assert sheet["base"] == digest(manifest("TRODO"))
    for s in rows:
        record = sheet["by_id"].get(s["id"])
        if record:
            assert record["original"] == s["gold"] and record["split"] == s["split"]
            assert (
                record["annotation_sha256"] == s["annotation_sha256"]
                and record["group"] == s["group_id"]
            )
            assert set(record["changes"]) <= {
                "gold",
                "verified_chars",
                "char_maps",
                "target",
                "char_height_672",
                "leading",
                "reason",
            }
            s.update(record["changes"])
            s["review"] = record["kind"]
    return rows


def prepared(d, split):
    rows = load(manifest(d))
    if split == "pilot":
        if d in ("OCRBench", "MMBench"):
            rows = rows[:8]
        else:
            rows = select_dev(rows)
    elif split == "probe":
        rows = select_dev(rows)[:8] if d not in ("OCRBench", "MMBench") else rows[:8]
    elif split in ("cal", "test"):
        rows = [s for s in rows if s["split"] == split]
        if d == "TRODO" and split == "test":
            rows = reviewed_trodo(rows)
    elif split == "full":
        assert d in PUBLIC
    else:
        raise KeyError(split)
    return rows


def controls(rows):
    # A separate, wrong image from another group, leaving the question and gold untouched.
    # Shuffle questions at the router only by a genuine permutation.
    shuffled = sorted(range(len(rows)), key=lambda i: shash("42|" + rows[i]["id"]))
    for i, idx in enumerate(shuffled):
        a = rows[idx]
        opts = [
            rows[j] for j in shuffled[i + 1 :] + shuffled[:i] if rows[j]["group_id"] != a["group_id"]
        ]
        if opts:
            row = next((b for b in opts if field(b) != field(a)), opts[0])
            a["wrong_id"] = row["id"]
    if rows and rows[0]["source"] in ("POPE", "TextVQA"):
        by_text = sorted(shuffled, key=lambda i: rows[i]["question"])
        counts = collections.Counter(s["question"] for s in rows)
        maxrep = max(counts.values())
        if maxrep * 2 <= len(rows):
            for i, j in enumerate(by_text):
                alt = rows[by_text[(i + maxrep) % len(rows)]]
                assert rows[j]["question"] != alt["question"]
                rows[j]["shuffled_question"] = alt["question"]
                rows[j]["shuffled_id"] = alt["id"]
    return rows


def arms_for(s, labels):
    out = []
    for l in labels:
        if l in ORACLE and ("target" not in s or s["split"] != "dev"):
            continue
        if l == "ROI" and (not s.get("box") or s["split"] != "dev"):
            continue
        if l == "Wrong" and not s.get("wrong_id"):
            continue
        if l == "Qshuffle" and not s.get("shuffled_question"):
            continue
        out.append(l)
    return out


def build(kind, scale, extras=()):
    jobs = []

    def add(d, split, labels, shards, *, parity=False, subset=None):
        rows = prepared(d, split)
        if subset is not None:
            rows = subset(rows)
        if split in ("pilot", "probe"):
            controls(rows)
        groups = [[] for i in range(shards)]
        for s in rows:
            j = int(shash(s["group_id"])[:16], 16) % shards
            groups[j].append(s)
        for i, batch in enumerate(groups):
            if not batch:
                continue
            codes = list(dict.fromkeys(labels))
            name = f"{len(jobs):04}-{d}-{split}-{codes[0]}-{i:03}"
            jobs.append(
                dict(
                    name=name,
                    source=d,
                    split=split,
                    labels=codes,
                    ids=[s["id"] for s in batch],
                    parity=parity,
                    shard=i,
                    num_shards=shards,
                    predictions=sum(len(arms_for(s, codes)) for s in batch),
                )
            )

    if kind == "parity":
        if scale == "7B":
            for d in ("MMBench", "POPE", "TextVQA"):
                add(d, "probe", ["D", "C", "C64"] if d != "TextVQA" else ["D", "C"], 4, parity=True)
            add("TextVQA", "probe", R2, 7, parity=True)
            add(
                "TRODO",
                "probe",
                ["D", "Z", "Z308", "Z448", "V", "Q", "C", "C128", "FastV"],
                6,
                parity=True,
            )
            add("KSDD2", "probe", ["D", "U", "N", "Q", "L", "FastV"], 6, parity=True)
            for d in ("VisA", "MVTec"):
                add(d, "probe", ["D", "C"], 4, parity=True)
        else:
            for d in IND:
                add(d, "probe", ["D", "C", "V", "Q", "Z"], 5, parity=True)
    elif kind == "prefix":
        for d in ("POPE", "TextVQA"):
            add(d, "pilot", ["C"], 24)
            for j in jobs:
                j["prefix"] = True
    elif kind == "hi3check":
        assert scale == "3B"
        add("TRODO", "probe", ["Hi", "HiPad", "Pad", "ROI"], 8, parity=True)
    elif kind == "hi3":
        assert scale == "3B"
        add("TRODO", "pilot", GEOMETRY, 18)
    elif kind == "sizecheck":
        for d in ("TRODO", "KSDD2"):
            add(d, "probe", ["Z504", "Z560", "Z616"], 8, parity=True)
        add(
            "OCRBench",
            "full",
            ["O_Q256"],
            1,
            parity=True,
            subset=lambda rows: [s for s in rows if s["id"] == "805"],
        )
    elif kind == "peercheck":
        add("OCRBench", "probe", R2, 12, parity=True)
    elif kind == "r2pilot":
        add("TextVQA", "pilot", R2 + ["O_Q512neg", "O_Q512compact", "O_Q256neg", "O_Q256compact"], 16)
    elif kind == "r2":
        add("OCRBench", "full", R2, 72)
    elif kind == "dev":
        for d in IND:
            labels = MAIN + ["Rand", "Wrong"]
            if scale == "7B":
                labels += M2 + M3 + M4 + ["Qneg", "Qcompact", "B128g9", "C128g9"] + ORACLE
                if d in ("KSDD2", "TRODO"):
                    labels += PRESSURE + GEOMETRY
                if d == "TRODO":
                    labels += EXTEND
            add(d, "pilot", labels, 18)
        if scale == "7B":
            for d in ("POPE", "TextVQA"):
                add(
                    d,
                    "pilot",
                    MAIN
                    + DIAG
                    + ["Wrong", "V128", "Q128", "B128", "C128"]
                    + (PRESSURE if d == "POPE" else []),
                    30,
                )
    elif kind == "pressure":
        add("POPE", "full", PRESSURE, 72)
    elif kind in ("cal", "test"):
        for d in IND:
            if d == "TRODO" and kind == "cal":
                continue
            labels = MAIN[:]
            if scale == "7B":
                labels += M2 + M3 + M4 + list(extras)
                if d in ("KSDD2", "TRODO"):
                    labels += PRESSURE
                if d == "TRODO":
                    labels += EXTEND
            n = {
                ("test", "TRODO"): 96,
                ("test", "MVTec"): 54,
                ("test", "VisA"): 64,
                ("test", "KSDD2"): 36,
                ("cal", "MVTec"): 90,
                ("cal", "VisA"): 190,
                ("cal", "KSDD2"): 56,
            }[kind, d]
            # Largest groups first, so repeated appearances do not form a long tail.
            add(d, kind, labels, n)
    else:
        raise ValueError(kind)
    jobs.sort(key=lambda j: -j["predictions"] * (2 if j["source"] in ("TRODO", "OCRBench") else 1))
    return jobs
