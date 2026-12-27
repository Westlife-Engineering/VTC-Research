"""OY. Closed two-count domain with all eight ordered records."""
from itertools import product

RECORDS = tuple(map("".join, product("12", repeat=3)))
PAIRS = (("all2", "any1"), ("all1", "any2"))
RULES = ("all2", "any1", "all1", "any2", "one2", "one1")
INTRO = "Each of the three bottles has either one or two stickers. "


def prompts():
    out = {}
    for k in RULES:
        obj = "one sticker" if k[-1] == "1" else "two stickers"
        start = {"all": "Do all three bottles", "any": "Does at least one bottle",
                 "one": "Does exactly one bottle"}[k[:-1]]
        out[k] = f"{INTRO}{start} have {obj}? Answer Yes or No only."
    for i in range(1, 4):
        out[str(i)] = (f"{INTRO}For bottle number {i}, how many stickers are there? "
                       "Answer with one digit only.")
    return out


def text(record):
    assert record in RECORDS
    return "Sticker counts: " + ", ".join(f"bottle {i} = {x}" for i, x in enumerate(record, 1)) + ". "


def truth(record):
    if record not in RECORDS:
        return dict.fromkeys(RULES)
    out = {}
    for k in RULES:
        n = record.count(k[-1])
        out[k] = {"all": n == 3, "any": n > 0, "one": n == 1}[k[:-1]]
    return out


def edges():
    for x in RECORDS:
        for i, v in enumerate(x):
            if v == "1":
                yield x, x[:i] + "2" + x[i+1:], i


def parse(z, digit=False, strict=False):
    if z["stop"] != "eos":
        return None
    v = z["raw"].strip()
    if digit:
        return v if v in ("1", "2") else None
    return {"Yes": True, "No": False}.get(v if strict else v.removesuffix("."))
