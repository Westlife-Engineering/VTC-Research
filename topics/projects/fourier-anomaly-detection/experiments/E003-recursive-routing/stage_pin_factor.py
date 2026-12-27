"""Register all six faces and matched pairs of the G87 retrieval cube."""
from designs import P, M, paired, write
from stage_b01 import impact
import pin_factor as pf


def contrasts():
    name = pf.arm
    facts = {}
    # First factor varies fastest. Reference levels are f, f, full.
    for mode in pf.MODES:
        facts["base_x_16_at_"+mode] = [name(b+s, mode) for s in "ft" for b in "ft"]
    for k in "ft":
        facts["base_x_pin_at_16_"+k] = [name(b+k, mode) for mode in pf.MODES for b in "ft"]
        facts["16_x_pin_at_base_"+k] = [name(k+s, mode) for mode in pf.MODES for s in "ft"]
    pairs = pf.comparisons()
    for a, (group, _) in pf.SPECS.items():
        refs = [P, M, "ag", "A192", "b6_p_bin", name("ff", "full"), name("ff", "pin"),
                name(group, "full"), name(group, "base")]
        pairs.extend((a, ref) for ref in refs if a != ref)
    return list(dict.fromkeys(pairs)), facts


def main():
    cfg = pf.config()
    write("G87", cfg)
    pairs, facts = contrasts()
    paired("S87", ["R01", "G06", "G64", "G66", "G84", "G87"],
           cfg["decision"], pairs, facts, amount=3_000_000_000)
    impact("S87", risk=True)


if __name__ == "__main__":
    main()
