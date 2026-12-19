"""All joins and hashes here are outside timed regions. Compare raw FP32 LPs as Python doubles."""
import gzip
import math
import struct
import numpy as np
from common_eff import U, load, hashfile, digest, require, json
import signals as sg


def checked(name):
    source = load(U/"replay.json")["files"][name]
    require(hashfile(source["path"]) == source["sha256"], name)
    return source["path"]


def read_oracle():
    with gzip.open(checked("oracle.json.gz"), "rb") as src:
        return json.load(src)


def same_float(left, right, key):
    require(math.isfinite(left) and math.isfinite(right)
            and struct.pack(">d", left) == struct.pack(">d", right), key)


def inspect_order(data, expected):
    actual = data["trace"]
    keys = ("selected", "position_hash", "layer_lengths", "kv_shape", "kv_bytes")
    for k in keys:
        require(actual[k] == expected[k], "trace " + k)
    if "order" in data:
        order = list(map(int, data["order"]))
        require(order == actual["selection_order"] == expected["selection_order"], "selection order")
        require(sorted(set(order)) == expected["selected"] and len(order) == 192, "selection set")


def exact(data, gold, method, fixed, cut, eos, trace):
    route, spec = data["route"], gold["methods"][method]
    expected, decision = spec["endpoint"], spec["route"]
    for key in ("branch", "action", "steps", "x"):
        require(route[key] == decision[key], f"{method} {key}")
    expected_steps = {} if method == "D" else {decision["action"]:192}
    if decision["x"] is not None:
        other = sg.FR if decision["action"] == sg.FO else sg.FO
        expected_steps[other] = sg.WIDTH[method]
        if trace:
            require(route["prefixes"] == decision["prefixes"], "independent prefix trajectories")
    require(route["tracks"] == expected_steps, "unexpected branch execution")
    if method != "D":
        sig = route["signals"]
        required = set()
        if method == sg.P24:
            required = {*sg.MEAN4, "mean4"}
        if method == sg.P53:
            required = {"TM0190", "CP31"}
        if method in sg.WIDTH:
            required = {"PKB0131"}
            if route["branch"] != "L":
                required.add("CP31")
            elif method == sg.LONG:
                required.add("MS0297")
        require(set(sig) == required, "branch signal scope")
        for key in required:
            same_float(sig[key], gold["signals"][key], f"{method} {key}")
        require(data["order"].tolist() == expected["selection_order"], "stored full trajectory")
    else:
        require("order" not in data and not route["signals"] and route["bank_bytes"] == 0, "non-dense D")
    if trace:
        require(data["mapping"] == gold["mapping"], "input & visual fingerprint")
        if method != "D":
            require(route["maps_sha"] == gold["maps_sha"], "retrieval maps")
        inspect_order(data, expected)
    for k in ("yes", "no", "s"):
        same_float(data[k], expected[k], "original " + k)
    same_float(data["s"], data["yes"]-data["no"], "Python LP difference")
    same_float(data["s"], decision["s"], "selected endpoint")
    require((data["s"] > cut) == decision["alarm"], "calibrated alarm")
    ids = data["generated_ids"]
    require(ids[0] == data["first_id"] == expected["first_id"] and len(ids) == data["nt"], "first ID/length")
    common = min(len(ids), len(expected["generated_ids"]))
    require(ids[:common] == expected["generated_ids"][:common], "greedy prefix")
    if fixed:
        require(len(ids) == fixed and data["stop"] == "fixed", "fixed length")
    else:
        require(all(data[k] == expected[k] for k in ("generated_ids", "stop", "raw", "nt")), "natural answer")
        require(not (set(ids[:-1]) & eos) and ((ids[-1] in eos and data["stop"] == "eos")
                or (ids[-1] not in eos and len(ids) == 32 and data["stop"] == "limit")), "EOS")
    return decision["alarm"]


def proof(data, sample, method, fixed, cut):
    """Minimal acceptance fingerprint for use after a production-path trial."""
    route = data["route"]
    bound = {k:route[k] for k in ("branch", "action", "steps", "tracks", "x", "signals")}
    if "order" in data:
        bound["order"] = data["order"].tolist()
    result = {k:data[k] for k in ("generated_ids","nt","first_id","stop","raw","yes","no","s","prompt_kv","final_kv")}
    assert data["s"] == data["yes"] - data["no"] and all(math.isfinite(data[k]) for k in ("yes","no","s"))
    return digest(dict(route=bound, id=sample["id"], sha=sample["sha256"], method=method,
                       fixed=fixed, cut=cut, alarm=data["s"]>cut, output=result))


def corrupt_tests(row, gold, method):
    from copy import deepcopy
    defects = []
    for kind in ("position", "selection"):
        changed = deepcopy(row)
        entry = changed["trace"]
        if kind == "position":
            entry["position_hash"] = row["swapped_position_hash"]
        else:
            selected = entry["selected"]
            selected[0] = min(set(range(576))-set(selected))
            selected.sort()
        try:
            inspect_order(changed, gold["methods"][method]["endpoint"])
        except ValueError as exc:
            defects.append(dict(changed=kind, rejected=str(exc)))
        else:
            raise AssertionError("missed intentional " + kind)
    return defects
