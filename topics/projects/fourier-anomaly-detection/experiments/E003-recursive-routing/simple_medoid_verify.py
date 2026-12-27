"""Independent D22/G66 accounting and per-image R19/R39/G66 checks for R69."""
import math

from arm_checks import same, EVIDENCE, eq_or_fail
from control import R, get, sha, digest
from medoid_verify import KEY, price as typical_price
from online_equivalence import audit_physical
from simple_medoid import ARMS, GATES
from study import path_for


BASE = "r39_typical_pkb"
FULL = "c18_p_j"
EXPECTED = ["r66_typical_uen_mad", "r66_typical_uen_pair"]
SOURCE = {"G66": EXPECTED, "R39": [BASE], "R19": [FULL]}


def price(n):
    p = typical_price(n)
    return dict(p, statistic_bytes=8, resident_bytes=p["bank_bytes"] + 8)


def metadata(products):
    desc = get(path_for("D22", "out/summary.json"))["products"]
    path = path_for("G66", "out/fits.json")
    stats = get(path)
    fingerprint = sha(path)
    assert set(stats) == set(desc) and len(stats) == 27
    out = {}
    for p in sorted(products):
        bank = get(R/"bank"/p/"verified.json")
        src = desc[p]
        fit = stats[p]["typical"]
        n = len(bank["refs"])
        assert n == src["n"] == fit["n"] and src["ids"] == digest([r["id"] for r in bank["refs"]])
        assert src["bank"] == bank["files"]["bank.safetensors"]["sha"]
        assert src["normal"] == sha(R/"bank"/p/"normal.npy") and len(bytes.fromhex(fit["normal"])) == 32
        assert sha(path_for("D22", "out/"+p+".npy")) == src["sha256"]
        layers = [src["fields"][l]["methods"]["typical"] for l in ("layer8", "layer16", "layer24")]
        key = digest(dict(source=src["bank"], normal=src["normal"], ids=src["ids"],
                          local=src["local_sha"], typical=layers))
        meta = price(n)
        assert all(x["count"] == meta["middle_rows"] and 3*x["bytes"] == meta["middle_bytes"]
                   for x in layers)
        assert meta["merger_bytes"] == bank["fields"]["merger"]["bytes"]
        assert src["storage"] == 3*3*n*576
        cold = dict(merger=meta["merger_bytes"], mapped_middle=4*meta["middle_bytes"],
                    gathered_middle=meta["middle_bytes"], local_indices=src["storage"],
                    normal=n*4*576*4, dist=n*4, fits_json=path.stat().st_size)
        signatures, cuts = {}, {}
        for rule, gate in zip(("mad", "pair"), EXPECTED, strict=True):
            item = fit["rules"]["uen"][rule]
            assert 0 <= item["high"] <= n and math.isfinite(item["spread"]) and item["spread"] > 0
            assert math.isfinite(item["cut"]) and item["cut"] == item["median"] + 1.255*1.4826*item["spread"]
            cuts[gate] = item["cut"]
            signatures[gate] = digest(dict(file=fingerprint, product=p, normal=fit["normal"],
                                           gate=gate, threshold=item["cut"]/8.))
        out[p] = dict(price=meta, bank_signature=key, fits=signatures, cuts=cuts,
                      fits_sha=fingerprint, normal=fit["normal"], cold=cold)
    return out


def check(group, basis, desc):
    totals = {}
    first = group[ARMS[0]]
    physical, full = basis[BASE], basis[FULL]
    for a, gate in zip(ARMS, EXPECTED, strict=True):
        row = group[a]
        truth = basis[gate]
        same(row, truth, KEY)
        same(row, physical, ("maps_sha", "merger_sha", "gram_sha", "bank_signature",
                             "references", "bank_bytes", "pair_count", "middle_bytes", "merger_bytes"))
        same(row, full, ("merger_sha", "gram_sha"))
        same(row, first, ("maps_sha", "merger_sha", "gram_sha", "cold"))
        assert row["gate_arm"] == gate == GATES[ARMS.index(a)]
        assert row["fit_sha"] == desc["fits"][gate] and row["fits_sha"] == desc["fits_sha"]
        assert row["bank_signature"] == desc["bank_signature"]
        for key, value in desc["price"].items():
            assert row[key] == value
        cold = row["cold"]
        assert type(cold["legacy_stats"]) is int and cold["legacy_stats"] > 0
        # Record the generic Product constructor's actual side payload once per product.
        desc["cold"].setdefault("legacy_stats", cold["legacy_stats"])
        assert cold == desc["cold"]
        signal = row["signals"]
        assert signal["pool"] == first["signals"]["pool"] and math.isfinite(signal["pool"])
        assert signal["cut"] == desc["cuts"][gate]
        low = signal["pool"] < signal["cut"]
        assert row["branch"] == ("L" if low else "H")
        assert row["action"] == ("X_RO_2_FO" if low else "X_OO_8_FO")
        assert row["k"] == row["steps"] == 192 and row["x"] is None and row["tracks"] == {row["action"]: 192}
        assert row["residual_used"] is low and not row["local_used"] and not row["dual"]
        for other in (physical, full, first):
            eq_or_fail(row, other)
            if row["action"] == other["action"]:
                same(row, other, EVIDENCE)
        if row["readout_arm"] != a:
            assert row["readout_arm"] == first["readout_arm"] == ARMS[0]
            same(row, first, ("selected", "position_hash", "score", "yes", "no"))
        totals[a] = dict(row_pairs=row["pair_count"], full_middle=4*row["middle_bytes"],
                         full_transferred=row["merger_bytes"]+4*row["middle_bytes"],
                         switched_from_r39=int(physical["branch"] != row["branch"]),
                         switched_from_mad=int(first["branch"] != row["branch"]),
                         equal_cut=int(signal["pool"] == signal["cut"]))
    return totals


def audit(root, f):
    assert set(f["cpu"]) == {"D22", "G66"}
    assert ARMS == ["r69_mad", "r69_pair"] and GATES == EXPECTED
    path = path_for("G66", "out/fits.json")
    assert f["assets"][str(path)] == sha(path)
    return audit_physical(root, f, "simple_medoid", ARMS, SOURCE, metadata, check)
