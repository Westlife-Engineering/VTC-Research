"""G84/S84/I84. Register comparisons for two fixed nominees on two base fields."""
from designs import M, P, paired, write
from stage_b01 import impact
import pin_gate as pg


def contrasts():
    pairs = []
    for a in [pg.FULL, *pg.BASE.values(), *(v for v in pg.ARMS if v != pg.BASE["a"])]:
        pairs.extend((a, ref) for ref in (P, M, "ag", "A192", "b6_p_bin", pg.FULL) if a != ref)
    for key, base in pg.BASE.items():
        pin, shift, upper = (pg.arm(key, m) for m in pg.CHANGES)
        pairs.extend((a, base) for a in (pg.FULL, pin, shift, upper))
        pairs.extend([(pin, shift), (pin, upper), (upper, shift)])
    for mode in ("base", *pg.CHANGES):
        pairs.append((pg.arm("a", mode), pg.arm("b", mode)))
    # (B_pin - B_control) - (A_pin - A_control).
    facts = {"group_pin_vs_"+m: [pg.arm("a", m), pg.arm("a", "pin"),
                                 pg.arm("b", m), pg.arm("b", "pin")]
             for m in ("shift", "upper")}
    return pairs, facts


def main():
    cfg = pg.config()
    write("G84", cfg)
    pairs, facts = contrasts()
    paired("S84", ["R01", "G06", "G64", "G84"], cfg["decision"], pairs, facts, amount=3_000_000_000)
    impact("S84", risk=True)


if __name__ == "__main__":
    main()
