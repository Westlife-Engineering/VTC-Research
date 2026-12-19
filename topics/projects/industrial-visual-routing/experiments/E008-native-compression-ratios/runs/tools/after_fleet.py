"""After the fleet has finished on its own: hold the cards with real load, then run the analysis
chain, without waiting for the conversation (the user's instruction of 2026-12-19 16:25: wrap up as
soon as the experiments are over, then the GPUs go into the hold state).

The chain writes results/, runs/ and configs/ only. It does not delete the run tree and it does not
write the reading of the results: both stay with the assistant at closeout. A file in the run tree
says how far it got: CLOSEOUT_FAILED (with the step) or CLOSEOUT_AUTO_DONE.
"""
import csv
import json
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path("/home/zengzx/VTC-Research-routing-E007")
EXP = ROOT / "topics/projects/industrial-visual-routing/experiments/E008-native-compression-ratios"
R = ROOT / ".tmp/e008"
PY = "/home/zengzx/vtc-envs/block-local-official/s2prune/bin/python"
PACKAGES = ROOT.parent / "VTC-Research-routing-E006/.tmp/e006/expert/isolated"  # matplotlib, read-only
HOLD = ROOT / "topics/projects/industrial-visual-routing/experiments/E007-native-resolution-routing/tools/hold/hold.sh"
HOLD_MINUTES = 480
STEPS = (("collect", ["-m", "e008.collect"]), ("intervals", ["-m", "e008.intervals"]), ("figures", ["-m", "e008.figures"]),
         ("records", ["-m", "e008.closeout", "records"]), ("report", ["-m", "e008.report", "--verify"]),
         ("checks", ["-m", "e008.closeout", "checks"]))


def say(*a):
    print(time.strftime("%F %T"), *a, flush=True)


def pids(pattern):
    return subprocess.run(["pgrep", "-f", pattern], capture_output=True, text=True).stdout.split()


def fleet_finished():
    """The scheduler's last word once nothing of the fleet is running."""
    if pids(r"e008[.]fleet run") or pids(r"e008[.]worker --gpu") or list((R / "queue/active").glob("*.json")):
        return None
    last = {}
    for line in (R / "fleet/events.jsonl").read_text().splitlines():
        try:
            r = json.loads(line)
        except ValueError:
            continue
        if r.get("event") in ("stopped", "drained", "holding_without_gate"):
            last = r
    return last if last.get("event") in ("stopped", "drained") else None


def note(text):
    with (EXP / "runs/PROGRESS.md").open("a", encoding="utf-8") as fp:  # the timeline is the last section
        fp.write(f"- {time.strftime('%H:%M')} {text}\n")


def main():
    say("waiting for the fleet to finish on its own")
    began = time.time()
    while (end := fleet_finished()) is None:
        if time.time() - began > 16 * 3600:
            say("gave up waiting")
            (R / "CLOSEOUT_FAILED").write_text("waiting for the fleet\n")
            return 1
        time.sleep(20)
    say("fleet finished:", json.dumps(end))
    for name in ("CLOSEOUT_FAILED", "CLOSEOUT_AUTO_DONE"):
        (R / name).unlink(missing_ok=True)
    time.sleep(30)  # the last workers' contexts leave the cards
    given = (R / "EXCLUDE").read_text().split() if (R / "EXCLUDE").exists() else []  # cards set free for the user
    cards = " ".join(str(g) for g in range(8) if str(g) not in given)
    held = subprocess.run(["bash", str(HOLD), "start", str(HOLD_MINUTES), cards], cwd="/tmp", stdout=subprocess.DEVNULL,
                          stderr=subprocess.DEVNULL)
    started = [line for line in Path("/tmp/vtc-hold-native-resolution/hold.log").read_text().splitlines()
               if line[:19] >= time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(time.time() - 120)) and "启动" in line]
    say("hold:", held.returncode, started[-1] if started else "no start line in hold.log")
    (R / "hold_after.json").write_text(json.dumps(dict(
        time=time.time(), started=time.strftime("%F %T"), minutes=HOLD_MINUTES, cards=cards.split(), set_free=given,
        started_line=started[-1] if started else "",
        until=time.strftime("%F %T", time.localtime(time.time() + HOLD_MINUTES * 60)), returncode=held.returncode,
        load="LLaVA-1.5-7B inference loops, E007 tools/hold/hold.sh; no result is written",
        reason="the user asked on 2026-12-19 16:25 that the GPUs go into the hold state once the experiments are over"
               + (f"; cards {given} were set free for the user during the run and stay free" if given else "")),
        ensure_ascii=False, indent=1) + "\n")
    note(f"实验全部结束（调度器报告 {end.get('event')}）。显卡 {cards} 已进入占位状态（真实负载，时限 {HOLD_MINUTES} 分钟，"
         f"到 {time.strftime('%H:%M', time.localtime(time.time() + HOLD_MINUTES * 60))}）"
         + (f"；让给用户的卡 {' '.join(given)} 不占。" if given else "") + "自动收尾链开始跑。")
    env = dict(__import__("os").environ, PYTHONPATH=f"{PACKAGES}:{EXP}", PYTHONDONTWRITEBYTECODE="1",
               MPLCONFIGDIR="/tmp/e008-mpl", MPLBACKEND="Agg")
    for name, args in STEPS:
        (R / "CLOSEOUT_RUNNING").write_text(name + "\n")
        with (R / "logs" / f"closeout-{name}.log").open("wb") as fp:
            code = subprocess.call([PY, "-B", *args], cwd=EXP, stdout=fp, stderr=subprocess.STDOUT, env=env)
        say(name, "rc", code)
        if code:
            (R / "CLOSEOUT_FAILED").write_text(name + "\n")
            note(f"自动收尾链在 {name} 这一步出错，见 `.tmp/e008/logs/closeout-{name}.log`。")
            return 1
    (R / "CLOSEOUT_RUNNING").unlink(missing_ok=True)
    with (EXP / "runs/checks.csv").open(newline="", encoding="utf-8") as fp:
        rows = list(csv.DictReader(fp))
    failed = [r["check"] for r in rows if r["result"] == "FAIL"]
    (R / "CLOSEOUT_AUTO_DONE").write_text(json.dumps(dict(time=time.time(), failed=failed), ensure_ascii=False, indent=1) + "\n")
    note(f"自动收尾链跑完：出表、配对区间、图、记录、报告、检查（{len(rows) - len(failed)} 项通过，{len(failed)} 项未过）。"
         + ("全部检查通过。" if not failed else f"未过的检查：{'；'.join(failed[:5])}。")
         + "还剩：写梳理、登记运行记录、删除运行目录。")
    say("done; checks failed:", failed)
    return 0


if __name__ == "__main__":
    sys.exit(main())
