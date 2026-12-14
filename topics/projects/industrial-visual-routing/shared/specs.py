"""Names, placement and geometry are fixed before industrial evaluation."""

from dataclasses import dataclass, asdict
import os, json, hashlib, math
from pathlib import Path
from functools import lru_cache

R = Path(os.environ["R"])
MODELS = {
    "7B": Path(os.environ["DATA"]) / "Qwen2.5-VL-7B-Instruct",
    "3B": Path.home() / "vtc-assets/models-by-rev/Qwen/Qwen2.5-VL-3B-Instruct@66285546d2b8",
}
REV = {
    "7B": "cc594898137f460bfe9f0759e9844b3ce807cfb5",
    "3B": "66285546d2b821cf421d4f5eb2576359d3770cd3",
}
IND = ("TRODO", "KSDD2", "MVTec", "VisA")
DEF = IND[1:]
PUBLIC = ("POPE", "TextVQA", "MMBench", "OCRBench")
MAIN = "D Z U V N Q A B C L".split()
M2 = "Z308 V128 N128 Q128 A128 B128 C128 L128".split()
M3 = "UP UD LP LD".split()
M4 = "G H R42 R43 R44".split()
PRESSURE = "FastV C64 V64 Q64".split()
EXTEND = "UP252 UD252 LP252 LD252 Z448".split()
R2 = "O_D O_V512 O_Q512 O_V256 O_Q256".split()
DIAG = "Qneg Qcompact Qshuffle Rand B128g9 C128g9".split()
ORACLE = "Vtarget Vrandom Ctarget Crandom".split()
GEOMETRY = "Pad Hi HiPad ROI".split()
SIZES = (308, 392, 448, 504, 560, 616, 672)
TIME7 = MAIN + M3
TIME3 = "D Z V Q C".split()


@dataclass(frozen=True)
class Arm:
    label: str
    mode: str
    k: int
    side: int = 672
    depth: int = 0
    grid: int = 0
    geometry: str = "direct"
    seed: int = 42
    swap: str = ""
    text: str = "positive"
    compact: bool = False

    @property
    def n(self):
        return (self.side // 28) ** 2

    @property
    def key(self):
        return (self.side, self.geometry)

    def dump(self):
        return dict(**asdict(self), n=self.n)


def zlabel(side):
    return {392: "Z", 672: "D"}.get(side, "Z" + str(side))


@lru_cache(None)
def spec(l):
    if l.startswith("O_"):
        return Arm(
            l,
            l[2],
            1296 if l[2] == "D" else int(l[3:6]),
            1008,
            geometry="pad",
            text="negative" if l.endswith("neg") else "positive",
            compact=l.endswith("compact"),
        )
    if l in ["D", "Z", "Wrong", "Pad", "Hi", "HiPad", "ROI"] or l.startswith("Z"):
        side = (
            1008
            if l in ("Hi", "HiPad")
            else 392
            if l == "Z"
            else int(l[1:])
            if l.startswith("Z")
            else 672
        )
        geo = {"Pad": "pad", "HiPad": "pad", "ROI": "roi", "Wrong": "wrong"}.get(l, "direct")
        return Arm(l, "D", (side // 28) ** 2, side, geometry=geo)
    if l in M3 + EXTEND:
        return Arm(l, l[:2], 252 if l.endswith("252") else 192)
    if l in ("Rand", "FastV"):
        return Arm(l, l, 192, depth=2 if l == "FastV" else 0)
    if l in ORACLE:
        return Arm(l, l[0], 192, depth=int(l[0] == "C"), grid=9, swap=l[1:])
    if l in ("Qneg", "Qcompact", "Qshuffle"):
        return Arm(
            l,
            "Q",
            192,
            text={"Qneg": "negative", "Qshuffle": "shuffle"}.get(l, "positive"),
            compact=l == "Qcompact",
        )
    if l in M4:
        return Arm(l, l[0], 192, depth=1, grid=9, seed=int(l[1:]) if l[0] == "R" else 42)
    if l not in MAIN + M2 + PRESSURE + ["B128g9", "C128g9"]:
        raise KeyError(l)
    k = 64 if l.endswith("64") else 128 if "128" in l else 192
    depth = int(l[0] in "ABCL")
    g = (5 if k == 64 else 8 if k == 128 and not l.endswith("g9") else 9) if depth else 0
    return Arm(l, l[0], k, depth=depth, grid=g)


def load(p):
    with open(p, encoding="utf-8") as fp:
        return json.load(fp)


def digest(p):
    h = hashlib.sha256()
    with open(p, "rb") as fp:
        for b in iter(lambda: fp.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


def atomic(p, row):
    p = Path(p)
    tmp = p.with_name(p.name + f".{os.getpid()}.partial")
    tmp.write_text(
        json.dumps(row, allow_nan=False, ensure_ascii=False, sort_keys=True, indent=1) + "\n"
    )
    tmp.replace(p)


def manifest(d):
    return R / ("inputs" if d in IND else "public") / (d + ".json")


def groupkey(s):
    return s["group_id"] if s["source"] in PUBLIC else s["id"]


def field(s):
    return s["gold"] if s["source"] in IND else s.get("answer", s.get("answers"))


def shash(s):
    return hashlib.sha256(s.encode()).hexdigest()


def select_dev(rows):
    return [s for s in rows if s.get("pilot", s.get("dev", False))]


def aligned(data, expected):
    byid = {r["id"]: r for r in data}
    wanted = [s["id"] for s in expected]
    assert len(data) == len(byid) == len(wanted) == len(set(wanted)) and byid.keys() == set(wanted)
    for s in expected:
        item = byid[s["id"]]
        assert (
            item["gold"] == field(s)
            and item["group_id"] == s["group_id"]
            and item["image"] == s["sha256"]
        )
    return [byid[k] for k in wanted]
