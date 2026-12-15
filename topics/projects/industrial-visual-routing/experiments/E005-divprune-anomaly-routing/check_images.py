"""E005 KSDD2 development-only input wiring check. No calibration or tuning."""
import argparse
import gzip
import json
import os
from pathlib import Path

from evaluate import auc
from protocol import hashfile, jobs, require
from worker import checked_engine, predict


def pairs(n):
    _, rows = jobs("KSDD2", "dev")
    groups = [[s for s in rows if s["gold"] == label][:n] for label in (0, 1)]
    require(groups[0][:8] + groups[1][:8] == jobs("KSDD2", "smoke")[1], "smoke drift")
    return list(zip(*groups, strict=True))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--smoke", type=Path, required=True)
    p.add_argument("--folder", type=Path, required=True)
    args = p.parse_args()
    out = args.folder
    require(Path(os.environ["R"]).resolve() in out.resolve().parents, "private only")
    receipt = json.loads(Path(str(args.smoke) + ".done.json").read_bytes())
    require(hashfile(args.smoke) == receipt["sha256"] and receipt["phase"] == "smoke", "smoke")
    arms = {m: (m, 0.) for m in ("D", "V")}
    with gzip.open(args.smoke, "rt") as fp:
        original = {(r["id"], r["arm"]): r for r in map(json.loads, fp) if r["arm"] in arms}
    require(len(original) == 32, "incomplete smoke")
    engine, base, specs = checked_engine()
    keys = ("yes", "no", "s", "position_hash", "selected", "generated_ids", "mapping")
    report = dict(smoke_sha256=receipt["sha256"], expansion_rule="either D or V AUROC <= 0.60",
                  verified_fields=keys, stages={})
    audit = []
    for n in (8, 32):
        for pair in pairs(n)[len(audit)//4:]:
            for target, donor in (pair, pair[::-1]):
                if (donor["id"], "D") not in original:
                    for r in predict(engine, base, specs, donor, arms, "diagnostic", "image-check", None):
                        original[donor["id"], r["arm"]] = r
                # Keep query id and target label, replace the image, verify against its own hash.
                swapped = dict(target, **{k: donor[k] for k in ("image_path", "size", "sha256", "pixel_sha")})
                for r in predict(engine, base, specs, swapped, arms, "diagnostic", "image-check", None):
                    ref = original[donor["id"], r["arm"]]
                    require(all(r[k] == ref[k] for k in keys), "image swap did not follow donor")
                    require(r["gold"] == target["gold"] != donor["gold"] and
                            r["image"] == donor["sha256"] != target["sha256"], "invalid swap")
                    audit.append(dict(id=target["id"], donor=donor["id"], y=target["gold"],
                                      arm=r["arm"], swapped=r["s"], image=r["image"],
                                      visual_hash=r["mapping"]["visual_hash"]))
        for row in audit:
            baseline = original[row["id"], row["arm"]]
            row["original"] = baseline["s"]
            require(row["visual_hash"] != baseline["mapping"]["visual_hash"], "identical visual")
        stats = {}
        for m in arms:
            subset = [x for x in audit if x["arm"] == m]
            stats[m] = {k: auc((x["y"], x[k]) for x in subset) for k in ("original", "swapped")}
            stats[m]["changed"] = sum(x["original"] != x["swapped"] for x in subset)
            require(len(subset) == 2 * n and abs(stats[m]["original"] + stats[m]["swapped"] - 1) < 1e-12,
                    "unpaired image swaps")
        report["stages"][str(n)] = stats
        print(n, stats, flush=True)
        if min(s["original"] for s in stats.values()) > .60:
            break
    report.update(pairs=n, rows=len(audit), exact_donor_matches=len(audit),
                  strong_control=all(s["original"] > .60 for s in stats.values()),
                  peak_allocated=base.torch.cuda.max_memory_allocated(),
                  peak_reserved=base.torch.cuda.max_memory_reserved())
    for name, data in (("swaps.json", audit), ("result.json", report)):
        with (out / name).open("x") as f:
            json.dump(data, f, indent=2, allow_nan=False)


if __name__ == "__main__":
    main()
