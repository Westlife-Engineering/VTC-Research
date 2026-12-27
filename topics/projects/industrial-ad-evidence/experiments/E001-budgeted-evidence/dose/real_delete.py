"""DOSE5. Leave one calibration-pool or dev normal out separately across matched arms."""

import numpy as np
from common import parent_file, save
from dose.real_effect import load, k_for
from evidence.verify import groups, mask_cells, localization
from contrast.score import P
from scorecard import read, parents, table
from scale.score import alerts
from vision.analyze import reduce


def main():
    root = parents()[0]
    jobs = read(root)["jobs"]
    arms = ("natural", "avgP")
    keys = ("m14", "m14_hit", "micro", "fp", "joint", "tp")
    data = []
    summary = []
    with np.load(parent_file(root, "scores.npz")) as arrays:
        for p in P:
            rows, h, g, ref = groups(p)
            maps = load(jobs, p, rows + h, ref)
            pos, neg = g["pos"], g["neg"]
            assert len(neg) >= 15
            tiny = pos[g["tiny"][pos]]
            masks = mask_cells([rows[i] for i in tiny], 24)
            for policy in ("two", "pct"):
                flags = {}
                for name in arms:
                    k = k_for(672, policy)
                    z = reduce(maps[name], k)
                    np.testing.assert_array_equal(z, arrays[f"{p}.{policy}.{name}"])
                    hit = localization(maps[name][tiny], masks, k)["hit"]
                    flags[name] = (z, hit)
                for kind, all_ids in (("trainfit", np.arange(16)), ("dev", neg)):
                    current = []
                    for idx in [-1, *all_ids]:
                        stats = {}
                        out = dict(
                            product=p,
                            policy=policy,
                            delete=kind,
                            index=idx,
                            uid=rows[idx]["id"] if idx != -1 else "",
                        )
                        for name, (z, hit) in flags.items():
                            use = z[all_ids]
                            keep = all_ids[all_ids != idx]
                            pool = keep if kind == "trainfit" else np.arange(16)
                            control = neg if kind == "trainfit" else keep
                            t = z[pool].max()
                            w = alerts(z[tiny, None] > z[control], 14)
                            values = dict(
                                m14=w.mean(),
                                m14_hit=(w * hit).mean(),
                                micro=(z[tiny] > t).sum(),
                                fp=(z[control] > t).sum(),
                                joint=((z[tiny] > t) & hit).sum(),
                                tp=(z[pos] > t).sum(),
                            )
                            stats[name] = values
                            out.update({name + "_" + key: v for key, v in values.items()})
                            out[name + "_cut"] = t
                            out[name + "_top"] = int(all_ids[use.argmax()] == idx)
                            out[name + "_removed"] = z[idx] if idx != -1 else None
                        for key in keys:
                            out[key] = stats["avgP"][key] - stats["natural"][key]
                        current.append(out)
                        data.append(out)
                    for key in (("m14", "m14_hit") if kind == "dev" else ("micro", "joint", "tp", "fp")):
                        v = np.array([r[key] for r in current[1:]])
                        summary.append(
                            dict(
                                product=p,
                                policy=policy,
                                delete=kind,
                                metric=key,
                                base=current[0][key],
                                n=len(v),
                                low=v.min(),
                                high=v.max(),
                                negative=(v < 0).sum(),
                                positive=(v > 0).sum(),
                                drop_raw=next(r[key] for r in current[1:] if r["natural_top"]),
                                drop_shift=next(r[key] for r in current[1:] if r["avgP_top"]),
                            )
                        )
    table("leave.csv", data)
    table("impact.csv", summary)
    save("summary.json", dict(root=root, rows=len(data), verified=True))


if __name__ == "__main__":
    main()
