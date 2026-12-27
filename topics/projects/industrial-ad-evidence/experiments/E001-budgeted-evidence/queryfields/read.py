"""OK01. B1 MQT-LLaVA query-width comparisons on the frozen OF00 panel."""
from mqtqa.engine import Model, digest, ENV
from mqtqa.read import inputs, plain
import json
import time
import torch
from amend.design import external, LETTERS
from amend.panel import SETS
from common import OUT, expired, parent_file, read_jsonl, save, sha
from multitask.panel import rgb
from otherfamily.assets import options
from queryfields.design import ARMS, CAP, six, KEYS
from scorecard import parents, read


def query_rows(uid):
    p = parent_file(uid, "queries.jsonl")
    assert sha(p.read_bytes()) == read(uid)["queries"]
    rows = read_jsonl(p)
    assert len(rows) == len({r["ticket"] for r in rows}) == len({r["sha256"] for r in rows}) == 72
    return rows


def decode(e, x):
    path = []
    state = e.lm(inputs_embeds=x, use_cache=True)
    for j in range(CAP):
        logits = e.head(state.last_hidden_state[0,-1]).float()
        assert torch.isfinite(logits).all()
        if j == 0:
            first = logits
        t = int(logits.argmax())
        path.append(t)
        if t == 2 or j+1 == CAP:
            break
        state = e.lm(input_ids=torch.tensor([[t]], device=e.device),
                     past_key_values=state.past_key_values, use_cache=True)
    eos = path[-1] == 2
    return dict(tokens=path, raw=e.tok.decode(path[:-1] if eos else path, skip_special_tokens=False),
                stop="eos" if eos else "cap", scores=first[e.letters].tolist(), peak=float(first.max())), first


def native(e, pix, k, ix, x, first, ans):
    e.k = k
    m = e.model
    mask = torch.ones_like(ix)
    _,_,a,_,z,_ = m.prepare_inputs_labels_for_multimodal(ix,None,mask,None,None,pix)
    assert torch.equal(z,x) and a.all()
    y = m(input_ids=ix, images=pix, attention_mask=mask, use_cache=False).logits[0,-1].float()
    diff = float((y-first).abs().max())
    assert diff <= .2
    gen = m.generate(inputs=ix, images=pix, attention_mask=mask, do_sample=False,
                     max_new_tokens=CAP, pad_token_id=0, eos_token_id=2, use_cache=True)
    return dict(diff=diff, k=k, ids=gen[0].tolist(), match=gen[0].tolist()==ans["tokens"],
                first=int(y.argmax())==ans["tokens"][0])


def templates(e):
    prompts, text = {}, {}
    for c in SETS:
        prompts[c] = {}
        text[c] = {}
        for key,t in six(c).items():
            p = options(e.tok, dict(prompt=t, answers=LETTERS))
            assert p["suffix"] == [[i] for i in e.letters]
            prompts[c][key] = p
        for j in range(-1,4):
            form = {}
            for key,t in six(c).items():
                p = plain(e, ("" if j < 0 else external(c,j)) + t)
                for i,a in enumerate(LETTERS):
                    assert e.tok(p["text"]+" "+a).input_ids == p["ids"]+[e.letters[i]]
                form[key] = decode(e,inputs(e,p,None)[1])[0]
            text[c][str(j)] = form
    save("templates.json", prompts)
    save("text.json", text)
    return prompts


@torch.inference_mode()
def main():
    ids = parents()
    rows = query_rows(ids[0])
    prior = read(ids[2])
    assert prior["inputs"][0] == ids[1]
    e = Model(ids[1])
    e.letters = [read(prior["inputs"][3])["tokens"][a] for a in LETTERS]
    assert e.letters == [319,350,315,360]
    ps = templates(e)
    start = time.monotonic()
    checks = []
    with (OUT/"read.jsonl").open("x") as f:
        for j,r in enumerate(rows):
            expired()
            c = r["category"]
            pix,vis,z = e.image(rgb(r))
            a,b = z[64],z[256]
            d = (a.float()-b[:64].float()).abs()
            record = dict(ticket=r["ticket"], category=c, image=r["sha256"], clip=digest(vis),
                          pix=digest(pix), diff=float(d.max()), mean=float(d.mean()), arms={})
            for arm,v in dict(q64=a,q256=b,reverse64=a.flip(0),repeat256=a.repeat_interleave(4,0),
                              slice64=b[:64],tail64=b[-64:]).items():
                assert len(v)==ARMS[arm]
                answers = {}
                for k in KEYS:
                    ix,x = inputs(e,ps[c][k],v)
                    answers[k],s = decode(e,x)
                    if j==0 and arm in ("q64","q256"):
                        checks.append(dict(task=k, **native(e,pix,len(v),ix,x,s,answers[k])))
                record["arms"][arm] = dict(k=len(v), rep=digest(v), answers=answers)
            print(json.dumps(record,allow_nan=False,separators=(",",":")),file=f,flush=True)
            print(j+1,len(rows),round(time.monotonic()-start,2),flush=True)
    save("summary.json",dict(inputs=ids, arms=ARMS, n=len(rows), env=ENV, vocab=e.letters, cap=CAP,
        questions={c:six(c) for c in SETS}, audit=e.audit, checks=checks, visual_qa=len(rows)*len(ARMS)*6,
        text_qa=6*5*6, peak=[torch.cuda.max_memory_allocated(i) for i in range(2)]))


if __name__=="__main__":
    main()
