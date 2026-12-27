"""Trusted Q6 input broker and recorder. Never imports an evaluator or opens the label escrow."""
from contextlib import ExitStack
import os
from pathlib import Path
import sys
from common import OUT,expired,save
from roles.data import load_rgb
from scorecard import parents,read
from blind.guard import check_panel,require,parent,fetch,digest,dump,SIZES
from blind.launcher import PROGRAM,launch,answer


def run_batch(batch,routes,modes,reverse):
    split = sum(SIZES)
    support,requests = batch["items"][:split],batch["items"][split:]
    if reverse:
        requests.reverse()
    responses = []
    with ExitStack() as context:
        workers = {m:context.enter_context(launch(m)) for m in modes}
        def send(t):
            expired()
            raw = load_rgb(routes[t]).tobytes()
            require(len(raw)==3145728,"wire length")
            for worker in workers.values():
                require(worker.stdin.write(raw)==len(raw),"short write")
                worker.stdin.flush()
        for item in support:
            send(item)
        calibration = [answer(w) for w in workers.values()]
        require(all(v==calibration[0] for v in calibration),"anchor disagreement")
        for item in requests:
            send(item)
            preds = {m:answer(w) for m,w in workers.items()}
            responses.append(dict(ticket=item,**preds))
    return dict(batch=batch["batch"],anchors=calibration[0],predictions=responses)


def main():
    order, = sys.argv[1:]
    require(order in ("forward","reverse"),"request order")
    source,detail,tests = parents()[:3]
    chain = parent(source,"Q6a-screen")
    require(read(detail)["source"]==source and read(detail)["full_3"]==0,"screen not ready")
    worker = digest(PROGRAM.read_bytes())
    require(worker==read(tests)["worker"],"worker changed")
    panel = fetch(chain,"panel.json")
    require(Path(os.environ["IED_MANIFEST"]).resolve()==(chain[0]/"panel.json").resolve(),"panel path")
    check_panel(panel)
    routes = fetch(chain,"private/routes.json")
    require(set(routes)=={k for r in panel for k in r["items"]},"routing coverage")
    for t,r in routes.items():
        require(set(r)=={"id","path","width","height","file_sha256","rgb_sha256","rgb_schema"}
                and r["id"]==t,"unexpected routing fields")
    modes = ("fixed","adaptive")
    reverse = order=="reverse"
    previous = None
    if reverse:
        modes += ("oracle",)
        prior = parent(parents()[3],"Q6b-online")
        previous = prior[1]["sealed.json"]["sha256"]
        require(read(parents()[3])["source"]==source,"unrelated online panel")
    output = []
    for b in panel[::-1] if reverse else panel:
        output.append(run_batch(b,routes,modes,reverse))
        print("complete",len(output),flush=True)
    meta = dict(order=order,source=source,worker=worker,panel=chain[1]["panel.json"]["sha256"],previous=previous)
    receipt = dump(OUT/"sealed.json",dict(**meta,results=output))
    save("summary.json",dict(**meta,seal=receipt,items=sum(len(r["predictions"]) for r in output),
         modes=modes,workers=len(panel)*len(modes),simulation=True))


if __name__=="__main__":
    main()
