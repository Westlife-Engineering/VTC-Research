"""Check the fixed-pair timing records, their exclusive card use and summarize the profile."""

import argparse
import json
from pathlib import Path
from statistics import mean, median, quantiles, stdev

from common import ARMS, DEFAULT_OUTPUT

CASES = {("continuous", 1), ("clean", 1), ("clean", 16), ("clean", 64)}
LENGTHS = (1, 16, 64)
BUDGET = dict(vanilla=576, **dict.fromkeys(ARMS[1:], 144))
OWNER = "zengzx"


def stats(values):
    q1, _, q3 = quantiles(values, n=4)
    return dict(n=len(values), mean=mean(values), median=median(values), sd=stdev(values),
                q1=q1, q3=q3, max=max(values))


def check(arm, done, repeats):
    profile = json.loads((Path(done["path"]) / "profile.json").read_text())
    problems = []
    if done["state"] != "passed" or done["arm"] != arm:
        problems.append(f"{arm}: unaccepted record")
    if f"--repeats {repeats}" not in " ".join(done["command"]):
        problems.append(f"{arm}: command did not request {repeats} repeats")
    expected = dict(question_id=56438, dtype="torch.float16", llm_attention="sdpa", verified_kv=True,
                    budget=BUDGET[arm], prefill_length=61 + BUDGET[arm])
    problems += [f"{arm}: {key} is {profile.get(key)}, expected {value}"
                 for key, value in expected.items() if profile.get(key) != value]
    rows = profile["records"]
    groups = {}
    for row in rows:
        groups.setdefault((row["mode"], row["new_tokens"]), []).append(row)
    if set(groups) != CASES or {len(g) for g in groups.values()} != {repeats}:
        problems.append(f"{arm}: expected {repeats} records for each of {sorted(CASES)}")
    outputs = {n: sorted({tuple(row["tokens"]) for row in groups.get(("clean", n), [])}) for n in LENGTHS}
    if any(len(x) != 1 for x in outputs.values()):
        problems.append(f"{arm}: repeated greedy outputs are not identical")
    greedy = {n: x[0] for n, x in outputs.items() if len(x) == 1}
    if len(greedy) == 3 and not (greedy[1] == greedy[16][:1] and greedy[16] == greedy[64][:16]):
        problems.append(f"{arm}: fixed-length generation changed the greedy prefix")
    return profile, problems


def occupancy(path, uuids, began, ended):
    """Processes seen on the profile pair while an arm was loading or timing."""
    seen = {}
    samples = 0
    with path.open() as stream:
        for line in stream:
            row = json.loads(line)
            if "apps" not in row or not began <= row["t"] <= ended:
                continue
            samples += 1
            for uuid, pid, _, user in row["apps"]:
                if uuid in uuids:
                    seen[(pid, user)] = seen.get((pid, user), 0) + 1
    return dict(samples=samples, processes=[dict(pid=pid, user=user, observations=n)
                                             for (pid, user), n in sorted(seen.items())])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=DEFAULT_OUTPUT / "formal-profile")
    parser.add_argument("--telemetry", type=Path, default=DEFAULT_OUTPUT / "telemetry.jsonl")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--repeats", type=int, default=100)
    opts = parser.parse_args()
    arms, problems, reference = {}, [], None
    for arm in ARMS:
        done = json.loads((opts.root / arm / "profile/done.json").read_text())
        profile, issues = check(arm, done, opts.repeats)
        problems += issues
        pin = dict(uuids=profile["uuids"], prompt=profile["prompt"], pixels=profile["pixels"])
        if reference is None:
            reference = pin
        elif pin != reference:
            problems.append(f"{arm}: card pair or page inputs differ from the first arm")
        rows = profile["records"]
        generated = lambda n: [r for r in rows if r["mode"] == "clean" and r["new_tokens"] == n]
        clean = lambda n: [r["clean_ms"] for r in generated(n)]
        arms[arm] = dict(
            path=done["path"], cards=done["cards"], uuids=profile["uuids"], started=done["started"],
            ended=done["ended"], prefill_length=profile["prefill_length"], budget=profile["budget"],
            continuous_prefill_ms=stats([r["continuous_ms"] for r in rows if r["mode"] == "continuous"]),
            end_to_end_ms={n: stats(clean(n)) for n in LENGTHS},
            greedy_tokens={n: generated(n)[0]["tokens"] for n in LENGTHS},
            resident_mib={f"cuda{d}": rows[0][f"cuda{d}_allocated"] / 2**20 for d in (0, 1)},
            peak_allocated_mib={f"cuda{d}": max(r[f"cuda{d}_peak_allocated"] for r in rows) / 2**20
                                for d in (0, 1)},
            peak_reserved_mib={f"cuda{d}": max(r[f"cuda{d}_peak_reserved"] for r in rows) / 2**20
                               for d in (0, 1)})
    if not opts.telemetry.is_file():
        problems.append("no telemetry for the card-pair occupancy check")
    else:
        for arm, row in arms.items():
            row["occupancy"] = occupancy(opts.telemetry, row["uuids"], row["started"], row["ended"])
            strangers = [p for p in row["occupancy"]["processes"] if p["user"] != OWNER]
            own = {p["pid"] for p in row["occupancy"]["processes"] if p["user"] == OWNER}
            if strangers:
                problems.append(f"{arm}: other users' processes on the timing pair: {strangers}")
            if len(own) != 1:
                problems.append(f"{arm}: expected one timing process on the pair, saw {sorted(own)}")
    base = arms["vanilla"]
    for arm, row in arms.items():
        row["speedup_vs_vanilla"] = dict(
            continuous_prefill=base["continuous_prefill_ms"]["mean"] / row["continuous_prefill_ms"]["mean"],
            **{f"end_to_end_{n}": base["end_to_end_ms"][n]["mean"] / row["end_to_end_ms"][n]["mean"]
               for n in LENGTHS})

    opts.out.mkdir(parents=True, exist_ok=True)
    (opts.out / "profile.json").write_text(json.dumps(dict(arms=arms, warmups=20, repeats=opts.repeats),
                                                      indent=2) + "\n")
    print(f"pair={base['uuids']} cards={base['cards']} repeats={opts.repeats} warmups=20")
    for arm, row in arms.items():
        speed = {k: round(v, 2) for k, v in row["speedup_vs_vanilla"].items()}
        seen = [(p["pid"], p["user"], p["observations"]) for p in row.get("occupancy", {}).get("processes", [])]
        print(f"  {arm:11s} prefill={row['continuous_prefill_ms']['mean']:.1f}ms "
              + " ".join(f"e2e_{n}={row['end_to_end_ms'][n]['mean']:.1f}ms" for n in LENGTHS)
              + f" peak_MiB={row['peak_allocated_mib']['cuda0']:.0f}/{row['peak_allocated_mib']['cuda1']:.0f}"
              + f" speedup={speed} occupancy={seen}")
    if problems:
        raise SystemExit("FAILED: " + "; ".join(problems))
    print("PROFILE ACCEPTANCE PASSED")


if __name__ == "__main__":
    main()
