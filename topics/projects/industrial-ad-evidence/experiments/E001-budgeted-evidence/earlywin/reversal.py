"""K32. Which cases reach the suffix? Exact m14 stop-stage and paired rescue decomposition."""

from math import comb
from itertools import product
import numpy as np
from common import expired, read_jsonl, parent_file, save
from decision.sequence import ARMS, reference, decisions
from earlywin.score import top2, readpos
from earlywin.taper import load
from earlywin.width import FILL, load as load_base
from evidence.policy import standard
from evidence.verify import mask_cells
from scale.score import alerts
from scorecard import read, parents, table
from vision.analyze import reduce

LEVELS = (8, 12, 20)
POLICIES = ("mean256_at12", "peak256_at12", "peak256_at8", "single256_at8", "full")
PAIRS = (
    ("mean256_at12", "full"),
    ("mean256_at12", "peak256_at12"),
    ("peak256_at12", "full"),
    ("peak256_at8", "full"),
    ("single256_at8", "full"),
)
RULE = ARMS["tri12"]


def policy(maps, arm):
    z = {k: standard(reduce(maps[arm, k], 2)) for k in LEVELS}
    end = reference(z, *RULE)
    cut = end[:16].max()
    report, depth, reads = decisions(z, cut, *RULE)
    assert np.array_equal(report, end > cut)
    return z, end, cut, report, depth, reads


def stop(z, counts, idx, controls):
    score = reference(z, *RULE)
    candidates = np.unique(score[controls])
    n = len(controls)
    allowed = score[controls][None, :] <= candidates[:, None]
    cdf = alerts(allowed, 14)
    probs = np.diff(cdf, prepend=0.0)
    assert abs(probs.sum() - 1) < 1.0e-10
    zz = {k: v[idx, None] for k, v in z.items()}
    pred, stage, _ = decisions(zz, candidates[None], *RULE)
    np.testing.assert_array_equal(pred, score[idx, None] > candidates[None, :])
    np.testing.assert_allclose(pred @ probs, alerts(score[idx, None] > score[controls], 14), atol=1.0e-12)
    return pred, stage, allowed, probs


def by_level(hit, stage):
    found = np.zeros_like(stage, dtype=bool)
    for depth, h in hit.items():
        v = h[:, None] if stage.ndim == 2 else h
        found |= (stage == depth) & v
    return found


def gains(allowed, probs, choice, controls, pred):
    n = len(controls)
    met = choice[:, None] > controls
    # Both arms see the same unordered subset of normal workpieces. CDF of target
    # threshold intersected with the comparator detecting the current positive.
    s = (allowed[None] & met[:, None, :]).sum(-1)
    dist = np.array([comb(j, 14) / comb(n, 14) for j in range(n + 1)])
    common = np.diff(dist[s], axis=1, prepend=0.0)
    mass = pred * (probs[None] - common)
    assert mass.min() > -1.0e-12
    return np.maximum(0.0, mass)


def aggregate(parts, keys, macro=()):
    by = {}
    for rec in parts:
        by.setdefault(tuple(rec[k] for k in keys), []).append(rec)
    total = []
    for group, data in by.items():
        assert len(data) == 6
        result = dict(zip(keys, group))
        for k in data[0]:
            if k in keys or k == "product":
                continue
            result[k] = (np.mean if k in macro else np.sum)([r[k] for r in data])
        total.append(result)
    return total


def main():
    k29 = parents()[0]
    index = read(k29)["index"]
    base = read(read(k29)["source"])["index"]
    events = []
    details = []
    outcomes = []
    paired = []
    for p, job in index.items():
        expired()
        _, rows, h, g, ref, maps = load(job)
        maps.update(load_base(base[p])[-1])
        pos, neg = g["pos"], g["neg"]
        tiny = pos[g["tiny"][pos]]
        mask = mask_cells([rows[i] for i in tiny], 14) > 0
        cache = {}
        for arm in POLICIES:
            z, score, cut, report, depth, reads = policy(maps, arm)
            hit = {k: readpos(mask, top2(maps[arm, k][tiny])).any(1) for k in LEVELS}
            chosen = maps[arm, 20][tiny] != FILL
            covered = (mask & chosen).any(1)
            final = by_level(hit, depth[tiny])
            pred, stage, allowed, probs = stop(z, mask, tiny, neg)
            location = by_level(hit, stage)
            early = z[12] > cut
            delayed = depth == 20
            new = delayed & report & ~early
            removed = delayed & ~report & early
            read_hit = report[tiny] & final
            entry = dict(
                product=p,
                arm=arm,
                fp=report[neg].sum(),
                micro=report[tiny].sum(),
                cont=delayed[tiny].sum(),
                ng_cont=delayed[neg].sum(),
                rescue=new[tiny].sum(),
                revoke=removed[tiny].sum(),
                ng_new=new[neg].sum(),
                ng_removed=removed[neg].sum(),
                rescue_covered=(new[tiny] & covered).sum(),
                rescue_early=(new[tiny] & hit[12]).sum(),
                rescue_hit=(new[tiny] & hit[20]).sum(),
                terminal_hit=hit[20].sum(),
                last_hit=final.sum(),
                last_hit_alert=read_hit.sum(),
                last_m14=np.mean(pred @ probs),
                last_joint=np.mean((pred & location) @ probs),
                late_m14=np.mean((pred & (stage == 20)) @ probs),
                late_joint=np.mean((pred & (stage == 20) & location) @ probs),
            )
            for k in LEVELS:
                at = depth[tiny] == k
                entry[f"stop{k}"] = at.sum()
                entry[f"stop{k}_hit"] = (at & hit[k]).sum()
                entry[f"stop{k}_alarm"] = (at & report[tiny]).sum()
            outcomes.append(entry)
            cache[arm] = dict(
                z=z,
                s=score,
                t=cut,
                y=report,
                d=depth,
                hit=hit,
                pred=pred,
                stage=stage,
                allowed=allowed,
                probs=probs,
                covered=covered,
                loc=location,
                last=final,
            )
            for i, r in enumerate(tiny):
                details.append(
                    dict(
                        product=p,
                        arm=arm,
                        id=rows[r]["id"],
                        stop=depth[r],
                        cut=cut,
                        score=score[r],
                        z8=z[8][r],
                        z12=z[12][r],
                        z20=z[20][r],
                        alert=int(report[r]),
                        covered=int(covered[i]),
                        hit12=int(hit[12][i]),
                        hit20=int(hit[20][i]),
                        last_hit=int(final[i]),
                        rescue=int(new[r]),
                        revoke=int(removed[r]),
                    )
                )
        for arm, control in PAIRS:
            a, b = cache[arm], cache[control]
            assert np.array_equal(a["z"][8], b["z"][8])
            if arm.endswith("at12"):
                assert np.array_equal(a["z"][12], b["z"][12])
            gain = a["y"] & ~b["y"]
            loss = b["y"] & ~a["y"]
            common = a["s"] > b["t"]
            late = a["d"][tiny] == 20
            mass = gains(a["allowed"], a["probs"], b["s"][tiny], b["s"][neg], a["pred"])
            m = lambda x, y: alerts(x[tiny, None] > y[neg], 14)
            aa = m(a["s"], a["s"])
            bb = m(b["s"], b["s"])
            ab = m(a["s"], b["s"])
            ba = m(b["s"], a["s"])
            shared = alerts((a["s"][tiny, None] > a["s"][neg]) & (b["s"][tiny, None] > b["s"][neg]), 14)
            np.testing.assert_allclose(mass.sum(1), aa - shared, atol=1.0e-12)
            before = a["stage"] != 20
            paired.append(
                dict(
                    product=p,
                    arm=arm,
                    base=control,
                    gain=gain[tiny].sum(),
                    loss=loss[tiny].sum(),
                    gain_late=(gain[tiny] & late).sum(),
                    gain_late_covered=(gain[tiny] & late & a["covered"]).sum(),
                    gain_late_hit=(gain[tiny] & late & a["hit"][20]).sum(),
                    gain_last_hit=(gain[tiny] & a["last"]).sum(),
                    fp_up=gain[neg].sum(),
                    fp_down=loss[neg].sum(),
                    fixed_up=(common[tiny] & ~b["y"][tiny]).sum(),
                    fixed_down=(~common[tiny] & b["y"][tiny]).sum(),
                    fixed_fp_delta=int(common[neg].sum()) - int(b["y"][neg].sum()),
                    m14_delta=(aa - bb).mean(),
                    m14_pos=0.5 * (ab - bb + aa - ba).mean(),
                    m14_normal=0.5 * (ba - bb + aa - ab).mean(),
                    m14_gain=mass.sum(),
                    m14_loss=(bb - shared).sum(),
                    gain_first=(mass * before).sum(),
                    gain_tail=(mass * ~before).sum(),
                    gain_tail_hit=(mass * ~before * a["loc"]).sum(),
                    gain_tail_covered=(mass * ~before * a["covered"][:, None]).sum(),
                    gain_joint=(mass * a["loc"]).sum(),
                )
            )
    table("samples.csv", details)
    table("products.csv", outcomes)
    table("product_effects.csv", paired)
    total = aggregate(outcomes, ("arm",), ("last_m14", "last_joint", "late_m14", "late_joint"))
    differences = aggregate(paired, ("arm", "base"), ("m14_delta", "m14_pos", "m14_normal"))
    table("summary.csv", total)
    table("paired.csv", differences)
    save(
        "summary.json",
        dict(
            arms=POLICIES,
            controls=PAIRS,
            rule="tri12",
            tiny=213,
            definition="Fixed cut rescue compares final decision with z12>same cut among actual depth-20 cases.",
        ),
    )


if __name__ == "__main__":
    main()
