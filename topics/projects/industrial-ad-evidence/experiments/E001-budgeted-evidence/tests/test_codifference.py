import torch
from codifference.edges import contrasts, locations
from codifference.read import select
from specqa.design import targets
from specqa.score import evaluate


def test_tile_choice():
    a = torch.zeros(196, 1)
    b = a.clone()
    a[14] = 2
    b[15] = 3
    out, choices, score = select(a, b)
    assert score[0] == [0, 0, 4, 9]
    assert [x[0] for x in choices["I"]] == [2, 3]
    assert all([x[0] for x in choices[k]] == [3, 3] for k in ("P", "A"))
    assert choices["X"][0][14] == 3 and sum(choices["X"][0]) == 3
    for key, pair in out.items():
        if key != "F":
            assert all(torch.equal(ix, out["M"][0][1]) for _, ix in pair)
    assert out["P"][0][0][0] == 0 and out["P"][1][0][0] == 3
    assert out["M"][0][0][0] == .5 and out["M"][1][0][0] == .75
    assert select(b, a)[1]["P"] == choices["P"]


def test_oracle():
    def answer(v):
        return dict(stop="eos", raw=v, tokens=[1 if v=="Yes" else 2], scores=[v=="Yes", v=="No"])
    for i in (1, 2):
        cases = {}
        for j in range(4):
            truth = targets(i, j, ("157", "167"))
            row = evaluate(dict(gold_codes=truth[4:], changed=(i ^ j).bit_count()),
                           list(map(answer, truth)), truth, [1, 2])
            cases[j] = (row, [0]*49)
        edges = list(contrasts(cases, dict(i=i), [10, 14]))
        assert len(edges) == 8 and sum(x["reverse"] for x in edges) == 4
        for x in edges:
            assert x["right"] == x["isolated"] == x["four"] == x["eight"] == x["copy8"] == x["up"] == 1
            assert x["false_flip"] == x["wrong"] == x["ref_changes"] == 0
        assert all(r["dd"] == r["located"] == 1 for r in locations(cases, dict(i=i)))


def test_visual_drift():
    from codifference.edges import visual_edges
    rows = []
    for c in ("same", "other", "font"):
        for j in range(4):
            score = [[(j ^ 1) >> 1], [(j ^ 1) % 2]]
            picks = {k:[[0, 0]]*2 for k in "CAXP"}
            rows.append(dict(product="x", i=1, context=c, j=j, score=score, picks=picks))
    results = list(visual_edges(rows, [0, 1]))
    assert len(results) == 48 and all(z["specific"] and z["grows"] for z in results)


def test_isolated_is_not_joint():
    def yn(s):
        return "No" if s == "Yes" else "Yes"
    cases = {}
    for j in range(4):
        truth = targets(1, j, ("125", "129"))
        pred = list(truth)
        pred[2] = yn(pred[2])
        answers = [dict(stop="eos", raw=v, tokens=[1 if v == "Yes" else 2],
                        scores=[v == "Yes", v == "No"]) for v in pred]
        z = evaluate(dict(gold_codes=truth[4:], changed=(1 ^ j).bit_count()), answers, truth, [1, 2])
        cases[j] = (z, [0]*49)
    for row in contrasts(cases, dict(i=1), [0, 1]):
        assert row["eight"] == 0 and row["copy8"] == 1
        if row["reverse"]:
            assert row["four"] == 1
        elif row["side"] == "left":
            assert row["isolated"] == 1 and row["four"] == 0
        else:
            assert row["wrong"] == 1 and row["right"] == row["isolated"] == 0
