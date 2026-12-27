"""CB01 terminal accounting, outside study.py, after registration.

Use the registered score tag (SCB01 or SCB01r), or a failed GPU tag. To give up
an unfinished review, pass --incomplete REASON. A completed score takes priority.
This command neither admits work nor loads samples, predictions, cases or scores.
"""
from __future__ import annotations

import argparse
import time

import confirmation_gate as gate


def _score(seal, name, index):
    assert name in gate.SCORES and index["status"] in ("passed", "failed", "incomplete")
    root = gate.R/"runs"/index["run_id"]
    state = gate.get(root/"study.json")
    cfg = state["config"]
    assert state["name"] == cfg["name"] == name
    gate.member(seal, cfg)
    assert state["run_id"] == root.name and state["environment"] == seal["environment"]
    assert cfg["entry"] == seal["entry"]
    key = gate.digest([cfg, state["samples"], state["code"], state["receipts"]])
    assert key == state["config_hash"]
    reg = gate.registered(root, name, index["status"], key, "study.json", "receipt.json")
    receipt = gate.get(root/"receipt.json")
    assert receipt["run_id"] == root.name and receipt["config_hash"] == key
    assert receipt["status"] == index["status"]
    assert index["receipt"] == gate.sha(root/"receipt.json") == reg["acceptance"]["receipt"]
    result = dict(phase=name, run_id=root.name, receipt=index["receipt"], registered=index["status"],
                  registration=gate.sha(root/"register.json"))
    if index["status"] != "passed":
        return dict(**result, status="incomplete", reason="score job did not pass acceptance")
    assert receipt["rc"] == 0 and receipt["error"] is None
    assert reg["acceptance"]["summary"] == receipt["outputs"]["out/summary.json"]
    for file in ("out/decision.json", "out/audit.json", "out/summary.json"):
        assert receipt["outputs"][file]["sha256"] == gate.sha(root/file)
    decision = gate.get(root/"out/decision.json")
    audit = gate.get(root/"out/audit.json")
    assert audit["opened"] == gate.sha(gate.MARK) and audit["freeze"] == gate.sha(gate.FREEZE)
    assert audit["parents"] == state["parents"] and audit["receipts"] == state["receipts"]
    assert audit["samples"] == state["samples"] and audit["code"] == state["code"]
    assert audit["split"] == decision["split"] == "B" and decision["candidate"] == seal["candidate"]
    assert audit["outputs"] == {file: receipt["outputs"]["out/"+file]["sha256"]
                                for file in cfg["outputs"] if file != "audit.json"}
    assert decision["status"] in ("confirmed", "failed", "unconfirmed")
    assert decision["confirmed"] is (decision["status"] == "confirmed")
    return dict(**result, status=decision["status"], decision=audit["outputs"]["decision.json"])


def _gpu(seal, name):
    root, state = gate.gpu_record(seal, name)
    assert state["status"] in ("failed", "incomplete")
    if name == "CB01t" and gate.retryable(root, state):
        raise RuntimeError("first timing OOM: retry once within the window or explicitly close as incomplete")
    return dict(phase=name, run_id=root.name, registered=state["status"], status="incomplete",
                receipt=gate.sha(root/"state.json"), registration=gate.sha(root/"register.json"),
                reason="GPU job did not pass acceptance")


def _terminal(seal, tag, incomplete):
    # Never replace an accepted decision with a user-supplied status or reason.
    scores = {name: gate.get(gate.R/"analyses"/(name+".json")) for name in gate.SCORES
              if (gate.R/"analyses"/(name+".json")).is_file()}
    assert len(scores) <= 1
    if scores:
        name, index = next(iter(scores.items()))
        assert tag is None or tag == name
        if index["status"] == "running":
            raise RuntimeError("resolve the unfinished score registration before closure")
        return _score(seal, name, index)
    if tag in gate.GPU:
        return _gpu(seal, tag)
    if not incomplete:
        raise RuntimeError("no registered score to seal")
    # Explicit abandonment is irreversible, including an unused OOM retry.
    stages = {}
    for name in gate.GPU:
        path = gate.R/"queue"/(name+".json")
        if not path.exists():
            continue
        frozen = gate.get(path)
        assert frozen["config"]["name"] == name
        gate.member(seal, frozen["config"])
        root = gate.R/"runs"/frozen["run_id"]
        state = gate.get(root/"state.json")
        assert state["status"] != "running" and state["run_id"] == root.name
        stages[name] = dict(run_id=root.name, state=state["status"], sha256=gate.sha(root/"state.json"))
    cause = ("stop" if (gate.R/"state/stop").exists() else
             "deadline" if time.time() >= gate.window.EPOCH else "withdrawn")
    return dict(phase=None, status="incomplete", reason=incomplete, cause=cause, stages=stages,
                receipt=gate.digest(stages))


def close(tag=None, *, incomplete=None):
    """Close exactly once. An identical close request after a restart is read-only."""
    if not ((tag in gate.ROLES and incomplete is None) or
            (tag is None and type(incomplete) is str and incomplete.strip())):
        raise ValueError("supply one registered phase or --incomplete REASON")
    # Exclusive timing lease conflicts with every study and every GPU dispatch.
    # Do not use window.admit: recording a completed or stopped job is not a new job.
    with gate.lock("timing"), gate.lock("registration", wait=True):
        seal = gate.bundle()
        opening = dict(opened=gate.sha(gate.MARK), freeze=gate.sha(gate.FREEZE),
                       candidate=seal["candidate"], key=seal["key"])
        if gate.END.exists():
            result = gate.get(gate.END)
            assert all(result[k] == value for k, value in opening.items())
            assert tag is None or tag == result["phase"]
            return result
        if gate.occupied("workers") or gate.occupied("scheduler"):
            raise RuntimeError("an execution lease is still active")
        evidence = _terminal(seal, tag, incomplete)
        result = dict(utc=gate.now(), **opening, **evidence)
        gate.put(gate.END, result, new=True)
        gate.sync_directory(gate.END.parent)
        assert result == gate.get(gate.END)
        return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tag", choices=gate.ROLES, nargs="?")
    parser.add_argument("--incomplete", metavar="REASON")
    args = parser.parse_args()
    outcome = close(args.tag, incomplete=args.incomplete)
    print(outcome["phase"], outcome["status"], gate.sha(gate.END))
