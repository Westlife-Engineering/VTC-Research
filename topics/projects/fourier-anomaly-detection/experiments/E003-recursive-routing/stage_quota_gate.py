"""Register G90/S90/I90 after resolving support ties and undefined transfers."""
from itertools import combinations

from designs import M, P, paired, write
import quota_gate as q
from stage_b01 import impact


def contrasts(arms):
    # F(B) -> Fpin varies first, h_base -> h_pin second.
    faces = {"score_quota_mid": [q.MID[i] for i in (0, 2, 1, 3)]}
    hi = [a+"_hi" if a+"_hi" in arms else a for a in faces["score_quota_mid"]]
    if hi != faces["score_quota_mid"]:
        faces["score_quota_mid_hi"] = hi
    if set(q.REL) <= set(arms):
        faces["score_quota_rel"] = [q.BASE, q.REL[1], q.REL[0], q.PIN]
    pairs = [(a, ref) for a in arms for ref in (P, M, "ag", "A192", "b6_p_bin", *q.ANCHORS)]
    pairs.extend((b, a) for a, b in combinations(arms, 2))
    # Face edges and the baseline contrast retain the same sign across endpoint conventions.
    for bb, pb, bp, pp in faces.values():
        pairs.extend([(pb, bb), (pp, bp), (bp, bb), (pp, pb), (pp, bb)])
    return list(dict.fromkeys(pairs)), faces


def main():
    cfg = q.config()
    pairs, facts = contrasts(cfg["arms"])
    write("G90", cfg)
    paired("S90", ["R01", "G06", "G64", "G84", "G90"], cfg["decision"], pairs, facts,
           amount=3_000_000_000)
    impact("S90", risk=True)


if __name__ == "__main__":
    main()
