"""Queue the later waves as soon as the calibration gate has released the test shards.

Shards run in key order (1, 2 core; 3 the five baselines at 1/2, 1/3, 1/4, 1/5, 1/8, 1/12; 5 the
fraction 1/16 with the core selections and the baselines), so planning them together is the same as
planning them one after another. Measured pace on 2026-12-19 says these two end near 23:10; the
fraction 1/6 was dropped from the plan for that reason.
"""
import json, os, subprocess, sys, time
from pathlib import Path
R = Path("/home/zengzx/VTC-Research-routing-E007/.tmp/e008")
EXP = Path("/home/zengzx/VTC-Research-routing-E007/topics/projects/industrial-visual-routing/experiments/E008-native-compression-ratios")
PY = "/home/zengzx/vtc-envs/block-local-official/s2prune/bin/python"
WAVES = (["--wave", "baselines", "--ratios", "2,3,4,5,8,12", "--cal", "200", "--test", "120"],
         ["--wave", "sixteen", "--ratios", "16", "--cal", "120", "--test", "90"])
def say(*a): print(time.strftime("%H:%M:%S"), *a, flush=True)
record = R / "queue/gate.json"
while not (record.exists() and json.loads(record.read_text()).get("released")):
    time.sleep(10)
say("gate released at", time.strftime("%H:%M:%S", time.localtime(json.loads(record.read_text())["time"])))
time.sleep(20)
failed = 0
for args in WAVES:
    out = subprocess.run([PY, "-B", "-u", "-m", "e008.fleet", "plan", *args], cwd=EXP, capture_output=True, text=True,
                         env=dict(os.environ, PYTHONPATH=str(EXP), PYTHONDONTWRITEBYTECODE="1"))
    text = (out.stdout + out.stderr).strip()
    say(args[1], "rc", out.returncode, (text.splitlines()[-1] if text else "no output")[:300])
    failed += out.returncode != 0
(R / "queue/after-gate.done").write_text(json.dumps(dict(time=time.time(), failed=failed)) + "\n")
sys.exit(1 if failed else 0)
