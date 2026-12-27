"""DOSE2. Cross endpoint, location and compact control, with normal-threshold sensitivity."""

from itertools import permutations, product
import csv
import numpy as np
from common import parent_file, save
from dose.score import SHAPES
from scorecard import parents, read, table


def fields(z, m, cut):
    y = z["score"][:, :, :, m]
    control = z["score"][:, :, :, 2]
    point = z["hit"][:, :, :, m]
    clean = np.broadcast_to(z["base"][:, None, None] <= cut, point.shape)
    return clean, y > cut, point, control <= cut


def value(terms):
    a = np.logical_and.reduce(terms)
    return np.array([a.sum(), np.logical_and.accumulate(a[..., ::-1], axis=-1).sum(), a[..., -1].sum()])


def attribute(names, fn):
    d = len(names)
    start = (0,) * d
    stop = (1,) * d
    delta = fn(stop) - fn(start)
    tally = []
    for order in permutations(range(d)):
        c = np.zeros((d, len(delta)))
        state = list(start)
        before = fn(tuple(state))
        for j in order:
            state[j] = 1
            after = fn(tuple(state))
            c[j] = after - before
            before = after
        tally.append(c)
    credit = np.mean(tally, axis=0)
    np.testing.assert_allclose(delta, credit.sum(0), atol=1.0e-10)
    return [
        dict(
            metric=k,
            low=fn(start)[i],
            high=fn(stop)[i],
            delta=delta[i],
            **{s: credit[j, i] for j, s in enumerate(names)},
        )
        for i, k in enumerate(("passing", "tail", "at_max"))
    ]


def main():
    pilot, repeat = parents()[:2]
    allterms = []
    cells = []
    up = []
    phaseparts = []
    example = []
    checks = 0
    decisions = []
    for kind in ("3B", "7B"):
        previous = None
        for source, job in (("pilot", pilot), ("repeat", repeat)):
            cfg = read(job)
            (active,) = [r for r in cfg["jobs"] if read(r)["kind"] == kind]
            sides = read(active)["sides"]
            records = list(csv.DictReader(parent_file(job, "summary.csv").open()))
            d = {}
            with np.load(parent_file(job, kind + ".npz")) as z:
                for phase in range(2):
                    for level, side in enumerate(sides):
                        k = f"{side}.{phase}."
                        d[phase, level] = {name[len(k) :]: z[name] for name in z.files if name.startswith(k)}
            if previous is None:
                previous = d
            else:
                for key in d:
                    np.testing.assert_array_equal(d[key]["fit"], previous[key]["fit"])
                    checks += 1
            for m, shape in enumerate(SHAPES[:2]):
                origin = dict(kind=kind, series=source, shape=shape)
                truth = []
                for phase in range(2):
                    info = dict(**origin, phase=phase)
                    for cutoff in (phase, 1 - phase):
                        gate = []
                        for lv, side in enumerate(sides):
                            obs = d[phase, lv]
                            t = d[cutoff, lv]["cut"]
                            clean, alarm, point, ctrl = fields(obs, m, t)
                            gate.append((clean & alarm, point, ctrl))
                            allterms.append(
                                dict(
                                    **info,
                                    cutoff=cutoff,
                                    side=side,
                                    normal_cut=float(t),
                                    clean=clean.sum(),
                                    alarm=alarm.sum(),
                                    point=point.sum(),
                                    ctrl=ctrl.sum(),
                                    paired=(alarm & clean).sum(),
                                    total=alarm.size,
                                )
                            )
                            if cutoff == phase:
                                result = value(gate[-1])
                                (old,) = [
                                    r
                                    for r in records
                                    if r["kind"] == kind
                                    and r["phase"] == str(phase)
                                    and r["shape"] == shape
                                    and r["side"] == str(side)
                                    and r["metric"] == "strict"
                                ]
                                np.testing.assert_array_equal(
                                    result, [int(old[k]) for k in ("passing", "streak", "persistent")]
                                )
                        if cutoff == phase:
                            truth.append(int(value(gate[1])[0] - value(gate[0])[0]))
                        for point_on, control_on in product((0, 1), repeat=2):
                            ys = []
                            for e, pt, ct in gate:
                                ys.append(
                                    value(
                                        (
                                            e,
                                            pt if point_on else np.ones_like(pt),
                                            ct if control_on else np.ones_like(ct),
                                        )
                                    )
                                )
                            cells.append(
                                dict(
                                    **info,
                                    cutoff=cutoff,
                                    point=point_on,
                                    control=control_on,
                                    low=ys[0][0],
                                    high=ys[1][0],
                                    diff=ys[1][0] - ys[0][0],
                                    tail_low=ys[0][1],
                                    tail_high=ys[1][1],
                                    max_low=ys[0][2],
                                    max_high=ys[1][2],
                                )
                            )

                        def step(c):
                            return value([gate[j][k] for k, j in enumerate(c)])

                        for row in attribute(("paired_alarm", "location", "control"), step):
                            up.append(dict(**info, cutoff=cutoff, **row))
                        if cutoff == phase:
                            for a, b, c in product((0, 1), repeat=3):
                                hits = step((a, b, c))
                                example.append(
                                    dict(
                                        **info,
                                        source_alarm=a,
                                        source_location=b,
                                        source_control=c,
                                        passing=hits[0],
                                        tail=hits[1],
                                        at_max=hits[2],
                                    )
                                )

                # Effect of shifting the entire mechanism on the high minus low contrast.
                def changed(c):
                    scores = []
                    for lv in (0, 1):
                        t = d[c[0], lv]["cut"]
                        terms = [fields(d[ph, lv], m, t) for ph in (0, 1)]
                        scores.append(value([terms[ph][k] for k, ph in enumerate(c[1:])]))
                    return scores[1] - scores[0]

                for row in attribute(("cut", "base", "response", "location", "control"), changed):
                    phaseparts.append(dict(**origin, **row))
                if shape == "arc":
                    expected = (1, -1) if kind == "3B" else (1, 1)
                    decisions.append(
                        dict(
                            kind=kind,
                            series=source,
                            original=truth[0],
                            shift=truth[1],
                            expected=str(expected),
                            match=int(tuple(np.sign(truth)) == expected),
                        )
                    )
    for name, rows in (
        ("checks", decisions),
        ("terms", allterms),
        ("cells", cells),
        ("credit", up),
        ("swaps", example),
        ("phase", phaseparts),
    ):
        table(name + ".csv", rows)
    save(
        "summary.json",
        dict(
            pilot=pilot,
            repeat=repeat,
            equal_normal_score_vectors=checks,
            interpretation="Effects on sums of strict passing, suffix counts and last-dose success. All swaps are diagnostic only.",
        ),
    )


if __name__ == "__main__":
    main()
