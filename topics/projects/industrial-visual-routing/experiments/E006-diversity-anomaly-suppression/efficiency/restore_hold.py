"""Explicit post-experiment hand-back. Only start the three verified empty cards once."""
from time import sleep
import argparse
import re
from common_eff import *
from matrix import CARDS,HOLD,EXCLUDE,attempts
from dispatch_eff import identify,snapshot,nv,now


def main():
    assert platform.node()=="gpu41" and load(U/"cost.json")["run_id"]==U.name
    assert (U/"matrix.json").is_file()
    assert all((p/"exit.json").is_file() for p in attempts(U))
    assert {int(t) for t in EXCLUDE.read_text().split()} >= set(CARDS)
    assert set(CARDS)=={2,3,7} and not os.environ["CUDA_VISIBLE_DEVICES"]
    env={k:os.environ[k] for k in ("PATH","HOME","USER","LANG","LOGNAME","TERM") if k in os.environ}
    nv.nvmlInit()
    parser=argparse.ArgumentParser()
    parser.add_argument("--verify-existing",action="store_true",help="Only verify the recorded hand-back. Do not start anything.")
    verify=parser.parse_args().verify_existing
    directory=U/"restore"
    if not verify:
        directory.mkdir(exist_ok=False)
    logs={i:Path(f"/tmp/vtc-hold-native-resolution/gpu{i}.log") for i in CARDS}
    offsets={i:log.stat().st_size for i,log in logs.items()}
    proof={}
    for group in U.glob("groups/*/handoff.json"):
        hand=load(group)
        assert hand["hold"]==ref(HOLD)
        proof.update(hand["checks"])
    assert set(proof)=={str(i) for i in CARDS}
    cmd=["bash",str(HOLD),"start","240","2 3 7"]
    if verify:
        original=load(directory/"before.json")
        launcher=load(directory/"launch.json")
        assert launcher["exit"]==0 and cmd==original["command"] and original["original"]==proof
        assert original["hold"]==ref(HOLD)
        start=original["started"]
        states={int(k):v for k,v in original["state"].items()}
        offsets={int(k):v for k,v in original["offsets"].items()}
        assert time()<start+14400 and not (directory/"verified.json").exists()
    else:
        start=time()
        states={i:snapshot(i) for i in CARDS}
        for i,v in states.items():
            assert not v["pids"] and v["memory"]<512*1024**2, v
            assert v["uuid"]==proof[str(i)]["state"]["uuid"]
        put(directory/"before.json",dict(command=cmd,started=start,utc=now(),state=states,offsets=offsets,
            original=proof,exclude=ref(EXCLUDE),hold=ref(HOLD)),pretty=True)
        # The shell may leave a background waiter with inherited stdout. A pipe could wait four hours for EOF.
        message=directory/"foreground.log"
        with message.open("xb") as output:
            action=subprocess.run(cmd,env=env,stdout=output,stderr=subprocess.STDOUT)
        put(directory/"launch.json",dict(exit=action.returncode,stdout=message.read_text(),command=cmd,utc=now()))
        print(message.read_text(),flush=True)
        action.check_returncode()
    checked={}
    deadline=time()+180
    while time()<deadline:
        for i,log in logs.items():
            if i in checked:continue
            with log.open("rb") as f:
                f.seek(offsets[i])
                text=f.read().decode(errors="replace")
            beats=[v for v in text.splitlines() if re.search(r" iter=\d+ it/s=",v)]
            if not beats:continue
            item=identify(i)
            assert item["minutes"]=="239" and item["pid"]!=proof[str(i)]["pid"]
            assert item["state"]["uuid"]==states[i]["uuid"]==proof[str(i)]["state"]["uuid"]
            if verify and "verified" in launcher:
                assert item["pid"]==launcher["verified"][str(i)]["pid"]
            checked[i]=dict(**item,beat=beats[-1])
            print(i,item["pid"],beats[-1],flush=True)
        if len(checked)==3:
            break
        sleep(2)
    assert len(checked)==3
    assert all(identify(i)["pid"]==checked[i]["pid"] for i in CARDS)
    status=command("bash",str(HOLD),"status")
    print(status,flush=True)
    put(directory/"verified.json",dict(status="running",minutes=240,started=start,utc=now(),by_gpu=checked,
        command=cmd,outer_deadline_estimate=start+14400,launch=ref(directory/"launch.json"),
        status_text=status,before=ref(directory/"before.json"),verifier=[sys.executable,"-B",*sys.argv]),pretty=True)


if __name__=="__main__":
    main()
