"""OY03. Offline monotonicity and interference checks with frozen questions and predictions."""
from collections import defaultdict
from batchlogic.design import edges, parse, truth, RULES, RECORDS
from scorecard import table
from slotqa.design import METHODS


def contrast(q):
    yes, no = q["scores"][:2]
    return yes-no


def diagnostics(answers, text, colors):
    trace, place = [], []
    for scope, cs in [("Y", "Y"), ("WR", "WR"), ("all", "YWR"), ("text", "-")]:
        if scope != "text" and not set(cs).issubset(colors):
            continue
        for a in METHODS if scope != "text" else ["gold"]:
            change, count = defaultdict(list), defaultdict(list)
            for c in cs:
                d = text if c == "-" else {r: answers[c, r][a]["answers"] for r in RECORDS}
                for x, y, p in edges():
                    for k in RULES:
                        t = int(truth(y)[k]) - int(truth(x)[k])
                        u = contrast(d[y][k]) - contrast(d[x][k])
                        change[k, x.count("2"), t].append(u)
                    if c != "-":
                        for j, k in enumerate("123"):
                            u, v = parse(d[x][k], digit=True), parse(d[y][k], digit=True)
                            count[j+1, p == j].append((u, v, x[j], y[j]))
            for (k, n, t), values in sorted(change.items()):
                trace.append(dict(scope=scope, arm=a, rule=k, before=n, direction=t, n=len(values),
                    up=sum(x > 0 for x in values), down=sum(x < 0 for x in values),
                    along=sum(x*t > .25 for x in values), against=sum(x*t < -.25 for x in values),
                    mean=round(sum(values)/len(values), 4)))
            for (j, target), values in sorted(count.items()):
                place.append(dict(scope=scope, arm=a, pos=j, target=int(target), n=len(values),
                    change=sum(u != v for u, v, x, y in values),
                    both=sum(u == x and v == y for u, v, x, y in values),
                    one_as_two=sum(int(u == "2" and x == "1")+int(v == "2" and y == "1")
                                   for u, v, x, y in values),
                    two_as_one=sum(int(u == "1" and x == "2")+int(v == "1" and y == "2")
                                   for u, v, x, y in values)))
    table("scores.csv", trace)
    table("position.csv", place)
