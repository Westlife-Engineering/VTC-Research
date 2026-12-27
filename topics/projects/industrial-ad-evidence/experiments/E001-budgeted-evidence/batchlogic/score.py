"""OY. Paired comparisons are over a fixed graph, without treating repeated photos as independent."""
from collections import defaultdict
from batchlogic.design import parse, truth, RULES, PAIRS, RECORDS, edges, prompts
from batchlogic.freeze import build
from batchlogic.sensitivity import diagnostics
from common import save, read_jsonl, parent_file
from scorecard import parents, read, table
from slotqa.design import METHODS, questions
from temporalqa.freeze import restore, COLORS


def index(ds, key):
    out = {r[key]: r for r in ds}
    assert len(out) == len(ds)
    return out


def evaluate(rows, colors, arms):
    acc, by_rule, transitions = [], [], []
    for scope in [*colors] + (["overall"] if len(colors) > 1 else []):
        cs = colors if scope == "overall" else [scope]
        keys = [(c, r) for c in cs for r in RECORDS]
        for route, arm in arms:
            path = route, arm
            meta = dict(scope=scope, route=route, arm=arm)
            o = {i: rows[i][path] for i in keys}
            g = {i: truth(i[1]) for i in keys}
            exact = sum(o[i] == g[i] for i in keys)
            counts = []
            for k in RULES:
                flipped, stable = [], []
                for c in cs:
                    for x, y, p in edges():
                        i, j = (c, x), (c, y)
                        if g[i][k] != g[j][k]:
                            flipped.append(o[i][k] == g[i][k] and o[j][k] == g[j][k])
                        else:
                            stable.append(o[i][k] != o[j][k])
                counts.append(dict(correct=sum(o[i][k] == g[i][k] for i in keys),
                    yes=sum(o[i][k] is True for i in keys), valid=sum(o[i][k] is not None for i in keys),
                    both=sum(flipped), flips=len(flipped), drift=sum(stable), stable=len(stable)))
                by_rule.append(dict(**meta, rule=k, **counts[-1]))
            def complement(i, a, b):
                return None not in (o[i][a], o[i][b]) and o[i][a] != o[i][b]
            acc.append(dict(**meta, n=len(keys), exact=exact,
                complement=sum(complement(i, a, b) for i in keys for a, b in PAIRS),
                pair_right=sum(all(o[i][k] == g[i][k] for k in pair) for i in keys for pair in PAIRS),
                **{k: sum(row[k] for row in counts) for k in counts[0]}))
            refs = []
            if arm in ("mean", "body"):
                refs.append((route, "full"))
            if arm == "body":
                refs.append((route, "mean"))
            if route in ("index", "single"):
                refs.append(("direct", arm))
            for ref in refs:
                old = {i: rows[i][ref] for i in keys}
                def changed(a, b):
                    return sum(a[i][k] != g[i][k] == b[i][k] for i in keys for k in RULES)
                transitions.append(dict(**meta, ref=".".join(ref), n=len(keys)*6, gain=changed(old, o),
                    loss=changed(o, old), exact_gain=sum(old[i] != g[i] == o[i] for i in keys),
                    exact_loss=sum(o[i] != g[i] == old[i] for i in keys)))
    table("totals.csv", acc)
    table("rules.csv", by_rule)
    table("transitions.csv", transitions)


def main():
    ids = parents()
    freeze, words, oc, *vision = ids
    f = read(freeze)
    q, y = build(*f["inputs"])
    assert q == restore(freeze, "queries") and y == restore(freeze, "targets")
    assert f["prompts"] == prompts() and read(words)["inputs"][0] == freeze
    raw = read(words, "answers.json")
    assert set(raw) == set(RECORDS) and all(set(x) == set(RULES) for x in raw.values())
    text = {r: {k: parse(v) for k, v in z.items()} for r, z in raw.items()}
    assert read(oc)["prompts"] == questions()
    single = index(read_jsonl(parent_file(oc, "read.jsonl")), "ticket")
    assert len(single) == 60
    rows, audits, colors = {}, [], []
    answers = {}
    fields = defaultdict(list)
    for run in vision:
        vs = read(run)
        assert vs["inputs"][:4] == [freeze, read(words)["inputs"][1], words, oc]
        colors.extend(vs["phase"])
        data = restore(run, "outputs")
        expected = [(x, t) for x, t in zip(q, y, strict=True) if x["color"] in vs["phase"]]
        equals = {a: sum(single[ticket]["arms"][a]["visual"] == d[a]
                         for ticket, d in vs["digests"].items()) for a in METHODS}
        strict, valid, n, wordsizes = 0, 0, 0, []
        for z, (x, t) in zip(data, expected, strict=True):
            assert z["key"] == x["key"] == t["key"] and x["color"] == t["color"]
            c, r = t["color"], t["record"]
            assert (c, r) not in rows
            answers[c, r] = z["arms"]
            row = rows[c, r] = {("text", "gold"): text[r]}
            photos = [single[u["ticket"]] for u in x["frames"]]
            assert all(u["sha256"] == b["sha256"] for u, b in zip(x["frames"], photos, strict=True))
            wordsizes.append(z["text"])
            for a in METHODS:
                assert z["arms"][a]["visual"] == (588 if a == "full" else 147)
                out = z["arms"][a]["answers"]
                assert set(out) == set(prompts())
                row["direct", a] = {k: parse(out[k]) for k in RULES}
                strict += sum(parse(out[k], strict=True) is not None for k in RULES)
                valid += sum(parse(out[k]) is not None for k in RULES)
                n += len(RULES)
                individual = [b["arms"][a] for b in photos]
                assert all(b["text"][0] == 35 for b in individual)
                for route, data3 in (("index", [out[str(j)] for j in range(1, 4)]),
                                     ("single", [b["answers"]["count"] for b in individual])):
                    record = "".join(parse(o, digit=True) or "?" for o in data3)
                    row[route, a] = truth(record)
                    row[route+"_text", a] = text.get(record, dict.fromkeys(RULES))
                    fields[c, route, a].append(dict(ok=sum(u == v for u, v in zip(record, r, strict=True)),
                        exact=record == r, invalid=record.count("?"),
                        total=record in RECORDS and record.count("2") == r.count("2"),
                        agree=sum(row["direct", a][k] is not None and row["direct", a][k] == row[route, a][k]
                                  for k in RULES)))
        assert all(w == wordsizes[0] for w in wordsizes)
        audits.append(dict(run=run, strict=strict, valid=valid, n=n, lengths=wordsizes[0], equal=equals))
    assert colors == list(COLORS[:len(colors)])
    assert len(rows) == 8*len(colors)
    table("fields.csv", [dict(scope=c, route=m, arm=a, n=len(vs),
          **{k: sum(x[k] for x in vs) for k in vs[0]}) for (c, m, a), vs in fields.items()])
    evaluate(rows, colors, list(next(iter(rows.values()))))
    diagnostics(answers, raw, colors)
    save("summary.json", dict(inputs=ids, n=len(rows), checks=audits,
         text_strict=sum(parse(v, strict=True) is not None for z in raw.values() for v in z.values())))


if __name__ == "__main__":
    main()
