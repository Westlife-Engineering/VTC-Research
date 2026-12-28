"""Question-only audit. No model, images, other manifests or cross-question features."""
import argparse
from collections import Counter, defaultdict
import csv
from dataclasses import dataclass
from hashlib import sha256
from itertools import product
import json
import os
from pathlib import Path
import platform
from random import Random
from statistics import mean
from string import ascii_uppercase

LOCKS = {
    "warm": (768, "4556302aed5a38f9cdbd1a5b3267716c6e4ef7b5e4e697242a3dbd722f3c6632"),
    "tune": (384, "05c72685647a7a05b99b97b0e51de083bfb8ef204669fca346fa280e1f5b447d"),
    "dev1": (192, "688bb78b027d5c9e7b74ff832893d28f587949f1520cf456bf5bf69e3cac8fdc"),
    "dev2": (192, "b4ca7277a0595e98c3504deba7f00918db7f052e039119e5734786614c652eb6"),
}
FIELDS = {"vis": 2, "type": 9, "loc": 5, "binding": 5}
SEED = 42
DRAWS = 64
NONE = "No visible defect"
NEG = {"vis": "No", "type": NONE, "loc": NONE, "binding": NONE}
PREFIX = " in the "


@dataclass(frozen=True)
class Sample:
    menu: tuple
    truth: str
    visibility: str  # reporting only


def parse(prompt, field):
    """Only the displayed alternatives cross the feature boundary."""
    stem, *lines, suffix = prompt.splitlines()
    assert len(lines) == FIELDS[field] and suffix == "Answer with one option letter only."
    assert all(line.startswith(f"{letter}. ") for letter, line in zip(ascii_uppercase, lines))
    menu = tuple(line[3:] for line in lines)
    assert len(set(menu)) == len(menu) and NEG[field] in menu
    return stem, menu


def axes(menu):
    pairs = [tuple(item.split(PREFIX)) for item in menu if item != NONE]
    types, locs = map(set, zip(*pairs, strict=True))
    assert len(types) == len(locs) == 2 and set(pairs) == set(product(types, locs))
    return tuple(sorted(types)), tuple(sorted(locs))


def structure(menu, field):
    """Anonymize the two grid axes independently in first-appearance order."""
    if field != "binding":
        return menu.index(NEG[field])
    types, locs = {}, {}
    key = []
    for item in menu:
        if item == NONE:
            key.append(None)
        else:
            t, q = item.split(PREFIX)
            key.append((types.setdefault(t, len(types)), locs.setdefault(q, len(locs))))
    return tuple(key)


def read_inputs(root):
    records = {}
    stems = defaultdict(set)
    seen = set()
    vocab = defaultdict(set)
    for name, (n, expected) in LOCKS.items():
        blob = (root / (name + ".jsonl")).read_bytes()
        assert sha256(blob).hexdigest() == expected
        by_field = {f: [] for f in FIELDS}
        role = "train" if name in ("warm", "tune") else "design"
        for raw in blob.splitlines():
            row = json.loads(raw)
            assert row["role"] == role and row["group_id"] not in seen
            seen.add(row["group_id"])  # never used in fitting, prediction or permutations
            visibility = row["visibility"]
            for field in FIELDS:
                q = row["questions"][field]
                stem, menu = parse(q["prompt"], field)
                stems[role, field].add(stem)
                vocab[field].add(tuple(sorted(menu)))
                assert list(q["options"].values()) == list(menu)
                assert q["letters"] == list(ascii_uppercase[:len(menu)])
                truth = menu[q["target"]]
                assert truth == q["options"][q["answer"]]
                assert (truth != NEG[field]) == (visibility == "visible")
                by_field[field].append(Sample(menu, truth, visibility))
            bind = by_field["binding"][-1]
            types, locs = axes(bind.menu)
            assert set(types) <= set(by_field["type"][-1].menu)
            assert set(locs) <= {s.lower() for s in by_field["loc"][-1].menu}
            if visibility == "visible":
                assert bind.truth == by_field["type"][-1].truth + PREFIX + by_field["loc"][-1].truth.lower()
        for field, samples in by_field.items():
            assert len(samples) == n
            assert Counter(s.visibility for s in samples) == dict(visible=n//2, normal=n//4, invisible=n//4)
            if field in ("vis", "binding"):
                assert matched(samples, NEG[field])
        records[name] = by_field
    assert all(len(vocab[f]) == 1 for f in ("vis", "type", "loc"))
    for f in FIELDS:
        assert len(stems["train", f]) == len(stems["design", f]) == 1
        assert stems["train", f].isdisjoint(stems["design", f])
    return records


def matched(samples, null):
    return Counter(s.menu for s in samples if s.truth == null) == Counter(
        s.menu for s in samples if s.truth != null)


def mode(counts, choices):
    return min(choices, key=lambda x: (-counts[x], x))


class Model:
    """Fit only on (alternative strings, displayed correct alternative)."""

    def __init__(self, field, observations, forced=False):
        self.field, self.neg, self.forced = field, NEG[field], forced
        self.sem, self.letter = Counter(), Counter()
        self.by_slot, self.by_shape, self.by_menu = (defaultdict(Counter) for _ in range(3))
        self.types, self.locs = Counter(), Counter()
        self.gate = defaultdict(Counter)
        self.positive = Counter()
        self.joint, self.vocab = Counter(), set()
        for menu, truth in observations:
            if forced and truth == self.neg:
                continue
            y = menu.index(truth)
            self.sem[truth] += 1
            self.gate[menu.index(self.neg)][truth != self.neg] += 1
            if truth != self.neg:
                self.positive[truth] += 1
            self.letter[y] += 1
            self.by_slot[menu.index(self.neg)][y] += 1
            self.by_shape[structure(menu, field)][y] += 1
            self.by_menu[menu][truth] += 1
            self.vocab.update(menu)
            for j, option in enumerate(menu):
                self.joint[y, j, option] += 1
            if field == "binding" and truth != self.neg:
                t, q = truth.split(PREFIX)
                self.types[t] += 1
                self.locs[q] += 1
        assert self.sem and self.neg in self.vocab

    def predict(self, menu):
        """Return displayed answers. Never receives a panel, stem, truth or sample key."""
        allowed = [j for j, item in enumerate(menu) if not self.forced or item != self.neg]
        semantic = mode(self.sem, [menu[j] for j in allowed])
        slot = self.by_slot.get(menu.index(self.neg), Counter())
        # Laplace-smoothed categorical naive Bayes over the strings at each position.
        scores = {}
        for y in allowed:
            count = self.letter[y]
            likelihood = count + 1.
            for j, item in enumerate(menu):
                likelihood *= (self.joint[y, j, item] + 1) / (count + len(self.vocab))
            scores[y] = likelihood
        result = dict(letter=menu[mode(self.letter, allowed)], semantic=semantic,
                      slot=menu[mode(slot, allowed)], nb=menu[mode(scores, allowed)],
                      exact=mode(self.by_menu[menu], [menu[j] for j in allowed]) if menu in self.by_menu else semantic)
        if not self.forced:
            gate = self.gate.get(menu.index(self.neg), Counter())
            positive = mode(self.positive, [v for v in menu if v != self.neg])
            result["gate"] = positive if gate[True] > gate[False] else self.neg
        if self.field == "binding":
            shape = self.by_shape.get(structure(menu, self.field), Counter())
            result["shape"] = menu[mode(shape, allowed)]
            if self.forced:
                types, locs = axes(menu)
                result["factor"] = mode(self.types, types) + PREFIX + mode(self.locs, locs)
        return result


def empirical_bound(samples, key):
    """In-sample oracle for a fixed information partition. Never used as a predictor."""
    counts = defaultdict(Counter)
    for a, b in samples:
        counts[key(a)][b] += 1
    return sum(max(c.values()) for c in counts.values())


def diagnostics(field, samples, train):
    neg = NEG[field]
    visible = [s for s in samples if s.truth != neg]
    seen = {s.menu for s in train}
    shapes = {structure(m, field) for m in seen}
    menus = Counter(s.menu for s in samples)
    semantic = [(s.menu, s.truth) for s in samples]
    letters = [(s.menu, s.menu.index(s.truth)) for s in samples]
    same = matched(samples, neg)
    pos = [(s.menu, s.truth) for s in visible]
    info = dict(n=len(samples), visible=len(pos), distinct=len(menus), train_match=sum(s.menu in seen for s in samples),
                matched=same, pair_both_ceiling=0 if same else None,
                canonical_shape_match=sum(structure(s.menu, field) in shapes for s in samples) if train else None,
                letters=Counter(ascii_uppercase[y] for _, y in letters),
                visible_letters=Counter(ascii_uppercase[m.index(t)] for m, t in pos),
                visible_answers=Counter(t for _, t in pos),
                null_slot_visible=Counter(ascii_uppercase[m.index(neg)] for m, _ in pos),
                null_slot_negative=Counter(ascii_uppercase[m.index(neg)] for m, y in semantic if y == neg),
                best_constant_letter=empirical_bound(letters, lambda _: 0),
                best_constant_sem=empirical_bound(semantic, lambda _: 0),
                best_constant_visible=empirical_bound(pos, lambda _: 0),
                full_prompt_ceiling=empirical_bound(semantic, lambda x: x),
                visible_unordered_ceiling=empirical_bound(pos, lambda x: tuple(sorted(x))),
                slot_letter_ceiling=empirical_bound(letters, lambda x: x.index(neg)))
    if field == "binding":
        info.update(visible_type_pair_ceiling=empirical_bound(
            [(m, t.split(PREFIX)[0]) for m, t in pos], lambda x: axes(x)[0]),
            visible_loc_pair_ceiling=empirical_bound(
            [(m, t.split(PREFIX)[1]) for m, t in pos], lambda x: axes(x)[1]),
            shapes=len({structure(m, field) for m in menus}),
            distinct_unordered=len({tuple(sorted(m)) for m in menus}))
    return info


def score(samples, estimates, field):
    null = NEG[field]
    hits = Counter()
    choices = Counter()
    for s, guess in zip(samples, estimates, strict=True):
        assert guess in s.menu
        hits[s.visibility] += guess == s.truth
        choices[s.visibility] += guess != null
    out = dict(total=sum(hits.values()), n=len(samples), visible=hits["visible"],
               negative=hits["normal"] + hits["invisible"], normal=hits["normal"],
               invisible=hits["invisible"], visible_call=choices["visible"],
               negative_call=choices["normal"] + choices["invisible"])
    if field == "binding":
        for j, label in enumerate(("type_hits", "loc_hits")):
            out[label] = sum(s.truth != null and g != null and s.truth.split(PREFIX)[j] == g.split(PREFIX)[j]
                             for s, g in zip(samples, estimates, strict=True))
    return out


def compare_order(samples, old, new, shuffled):
    sem, letter, gain, loss = 0, 0, 0, 0
    for s, a, b in zip(samples, old, new, strict=True):
        sem += a == b
        letter += s.menu.index(a) == shuffled[s.menu].index(b)
        gain += a != s.truth and b == s.truth
        loss += a == s.truth and b != s.truth
    return dict(same_sem=sem, same_letter=letter, gain=gain, loss=loss)


def permutations(menus, field):
    offset = FIELDS[field] // 2
    yield {m: m[offset:] + m[:offset] for m in menus}
    rng = Random(SEED)
    for _ in range(DRAWS):
        # Repeated prompts must be indistinguishable, even under a random intervention.
        yield {m: tuple(rng.sample(m, len(m))) for m in menus}


def evaluate(panel, field, samples, model, output):
    menus = sorted({s.menu for s in samples})
    baseline = {m: model.predict(m) for m in menus}
    items = [s for s in samples if not model.forced or s.truth != NEG[field]]
    methods = list(baseline[menus[0]])
    base = {k: [baseline[s.menu][k] for s in items] for k in methods}
    outcomes = {k: score(items, base[k], field) for k in methods}
    random_counts = defaultdict(list)
    random_changes = defaultdict(list)
    for step, shuffled in enumerate(permutations(menus, field)):
        changed = {m: model.predict(shuffled[m]) for m in menus}
        for k in methods:
            new = [changed[s.menu][k] for s in items]
            delta = compare_order(items, base[k], new, shuffled)
            if step == 0:
                outcomes[k].update(delta, rotated=score(items, new, field)["total"])
            else:
                random_counts[k].append(outcomes[k]["total"] + delta["gain"] - delta["loss"])
                random_changes[k].append(len(items) - delta["same_sem"])
            if field in ("vis", "binding") and not model.forced:
                assert outcomes[k]["total"] + delta["gain"] - delta["loss"] <= len(items)//2
    for k in methods:
        counts = sorted(random_counts[k])
        result = outcomes[k]
        assert result["total"] + result["gain"] - result["loss"] == result["rotated"]
        if field in ("vis", "binding") and not model.forced:
            assert result["total"] <= len(items)//2
        result.update(random_avg=mean(counts), random_4th=counts[3], random_61st=counts[60],
                      random_changes=mean(random_changes[k]))
        output.append(dict(panel=panel, field=field, scope="forced" if model.forced else "all",
                           model=k, **result))


def run(root, out):
    records = read_inputs(root)
    all_results, info = [], defaultdict(dict)
    for field in FIELDS:
        train = records["warm"][field] + records["tune"][field]
        for name in ("warm", "tune", "dev1", "dev2"):
            info[name][field] = diagnostics(field, records[name][field], train if name.startswith("dev") else [])
        for forced in ([False] if field == "vis" else [False, True]):
            model = Model(field, ((s.menu, s.truth) for s in train), forced)
            for name in ("dev1", "dev2"):
                evaluate(name, field, records[name][field], model, all_results)
    out.mkdir(parents=True, exist_ok=False)
    with (out / "counts.csv").open("x", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(dict.fromkeys(k for r in all_results for k in r)))
        writer.writeheader()
        writer.writerows(all_results)
    (out / "diagnostics.json").write_text(json.dumps(info, sort_keys=True, indent=2) + "\n")
    receipt = dict(python=platform.python_version(), seed=SEED, random_draws=DRAWS, inputs=LOCKS,
                   source=sha256(Path(__file__).read_bytes()).hexdigest(),
                   results={p.name: sha256(p.read_bytes()).hexdigest() for p in sorted(out.iterdir())})
    (out / "summary.json").write_text(json.dumps(receipt, indent=2) + "\n")
    print(json.dumps(receipt))
    for r in all_results:
        print(*(r[k] for k in ("panel", "field", "scope", "model", "total", "n", "visible", "negative",
                               "rotated", "same_sem", "same_letter", "random_avg")))


if __name__ == "__main__":
    if not __debug__ or os.environ.get("CUDA_VISIBLE_DEVICES") != "":
        raise RuntimeError("source env.sh and run without -O")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    run(Path(os.environ["LT_ROOT"]) / "manifests", args.out)
