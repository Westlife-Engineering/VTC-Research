"""Score original OCRBench predictions and matched TextVQA development probes."""

from shared.public_stats import *
from shared.evidence import *
from transformers import AutoTokenizer
import sys


def kit(s, raw):
    # VLMEvalKit cb1b907... image_vqa.py L181-199, in memory.
    hand = s["category"] == "Handwritten Mathematical Expression Recognition"
    assert hand == (s["dataset"] == "HME100k")

    def clean(x):
        v = x.strip().replace("\n", " ")
        return v.replace(" ", "") if hand else v.lower()

    return int(any(clean(a) in clean(raw) for a in s["answer"]))


def main():
    dest = Path(sys.argv[1])
    tok = AutoTokenizer.from_pretrained(MODELS["7B"], local_files_only=True)
    for run in parentruns():
        cfg = verify_config(run)
        if cfg["kind"] == "parity":
            rows = parity(run)
            write(
                dest / "parity.csv",
                [
                    dict(
                        source=r["source"],
                        arm=r["arm"],
                        id=r["id"],
                        scale=r["scale"],
                        nl=r["equal_kv_layers"],
                        max_diff=r["max_logit_diff"],
                        teacher_max=max(r["teacher_diffs"]),
                        steps=len(r["actual_ids"]),
                        release=r.get("release_greedy_same"),
                        selector=r.get("erc_selector_same"),
                        peak=r["max_allocated"],
                    )
                    for r in rows
                ],
            )
            continue
        d = cfg["jobs"][0]["source"]
        assert d in ("TextVQA", "OCRBench")
        labels = cfg["jobs"][0]["labels"]
        assert labels[:5] == R2
        pilot = d == "TextVQA"
        expected = prepared(d, "pilot" if pilot else "full")
        by = defaultdict(list)
        counts = defaultdict(Counter)
        waste = defaultdict(list)
        for s, pairs in groups(run, d):
            for l, r in pairs.items():
                assert (
                    tok.decode(r["generated_ids"][: r["nt"]], skip_special_tokens=True).strip()
                    == r["raw"].strip()
                )
                counts[l]["negative_steps"] += int(r.get("negative_steps", 0))
                counts[l]["degenerate_steps"] += int(r.get("degenerate_steps", 0))
                counts[l]["predictions"] += 1
                w, h = r["mapping"].get("before_padding", s["size"])
                edge = max(w, h)
                # Partial cells are weighted by their overlap with the padded frame.
                i = np.array(r["selected"])
                side = 36
                dx, dy = r["mapping"]["pad"]
                xx = i % side * edge / side
                yy = i // side * edge / side
                px = np.maximum(0, np.minimum(w + dx, xx + edge / side) - np.maximum(dx, xx))
                py = np.maximum(0, np.minimum(h + dy, yy + edge / side) - np.maximum(dy, yy))
                waste[l].append(float(1 - (px * py).mean() * (side / edge) ** 2))
                if not pilot:
                    r["kit"] = kit(s, r["raw"])
                by[l].append(
                    {
                        k: r[k]
                        for k in (
                            "id",
                            "group_id",
                            "image",
                            "raw",
                            "gold",
                            "nt",
                            "stop",
                            "score",
                            "final",
                            "kit",
                        )
                        if k in r
                    }
                )
        comparisons = [("O_Q512", "O_V512"), ("O_Q256", "O_V256")]
        if pilot:
            comparisons += [(n + m, n) for n in ("O_Q256", "O_Q512") for m in ("neg", "compact")]
        paper = None if pilot else dict(zip(R2, [863, 800, 827, 692, 749], strict=True))
        tables = summarize(d, expected, by, "O_D", paper, comparisons)
        for entry in tables[0]:
            l = entry["arm"]
            entry.update(counts[l])
            entry.update(pad_fraction=np.mean(waste[l]))
            if not pilot:
                entry["kit"] = sum(r["kit"] for r in by[l])
        prefix = "pilot" if pilot else cfg["tag"]
        for name, t in zip(("scores", "paired", "transitions", "category"), tables, strict=True):
            if t:
                write(dest / f"{prefix}_{name}.csv", t)
        write(
            dest / f"{prefix}_items.csv",
            [
                dict(arm=l, id=x["id"], score=x["score"], nt=x["nt"], stop=x["stop"], kit=x.get("kit"))
                for l, a in by.items()
                for x in a
            ],
        )
        print(prefix, [(r["arm"], r["mean"], r["points"], r["cap"]) for r in tables[0]], flush=True)


if __name__ == "__main__":
    main()
