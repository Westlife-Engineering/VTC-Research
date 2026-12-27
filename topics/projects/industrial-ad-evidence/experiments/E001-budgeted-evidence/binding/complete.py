"""MB03. Fixed M-RoPE continuation for every generated position, through EOS or a short cap."""
from collections import Counter, defaultdict
import json
import sys
import torch
from PIL import Image

from binding.panel import CS, base, centers, edit, layouts, questions, rows, target
from binding.reader import Reader, arms
from binding.words import categorize
from common import OUT, expired, parent_file, read_jsonl, save, sha
from engine import Engine
from scorecard import parents, read, table


def complete(reader, v, ix, prior, check, length=16):
    e = reader.e
    logits = reader.batch(v,ix)
    assert logits.argmax(-1).tolist() == prior["top"]
    assert logits.gather(1,reader.tok).tolist() == prior["pair"]
    emb,pos,mask = reader.pack[len(v)]
    b = len(reader.qs)
    k = len(v)
    end = mask.sum(-1)-1
    seq = torch.arange(b,device=e.device)
    last = pos[:,seq,end]
    assert last.shape == (3,b) and torch.equal(last,last[:1].expand_as(last))
    output = e.lm(inputs_embeds=emb,position_ids=pos,attention_mask=mask,use_cache=True)
    z = e.model.lm_head(output.last_hidden_state[seq,end]).float()
    assert torch.equal(z,logits)
    stops = {int(e.tokenizer.eos_token_id), *e.model.generation_config.eos_token_id}
    paths = [[] for _ in reader.qs]
    finished = set()
    audit = []
    for step in range(length):
        assert torch.isfinite(z).all()
        nxt = z.argmax(-1)
        if check and step in (1,2,4,6):
            # Compare the actual cache continuation with an unpadded, uncached B1
            # recomputation using the generated prefix of the first binding query.
            i = 8
            if i not in finished:
                data = e.assemble(reader.ps[i],v,ix)
                extra = e.model.get_input_embeddings()(torch.tensor([paths[i]],device=e.device))
                posnew = last[:,i,None,None] + torch.arange(1,step+1,device=e.device)
                y = e.lm(inputs_embeds=torch.cat([data["inputs_embeds"],extra],1),
                         position_ids=torch.cat([data["position_ids"],posnew],2),use_cache=False)
                fresh = e.model.lm_head(y.last_hidden_state[:,-1]).float()[0]
                audit.append(dict(step=step, match=bool(fresh.argmax()==nxt[i]),
                                  vocab_error=float((fresh-z[i]).abs().max())))
        for i,t in enumerate(nxt.tolist()):
            if i in finished:
                continue
            if t in stops:
                finished.add(i)
            else:
                paths[i].append(t)
        if len(finished)==b or step+1==length:
            break
        mask = torch.cat([mask,mask.new_ones((b,1))],1)
        output = e.lm(input_ids=nxt[:,None],attention_mask=mask,position_ids=last[:,:,None]+step+1,
                      past_key_values=output.past_key_values,use_cache=True)
        z = e.model.lm_head(output.last_hidden_state[:,-1]).float()
    return [dict(answer=e.tokenizer.decode(ids),tokens=ids,eos=i in finished)
            for i,ids in enumerate(paths)],audit


@torch.inference_mode()
def main():
    run = parents()[0]
    h = read(run)
    assert h["model"]=="3B" and h["qs"]==questions()
    records = iter(read_jsonl(parent_file(run,"predictions.jsonl")))
    e = Engine()
    reader = Reader(e,h["qs"])
    counts = defaultdict(Counter)
    checks = {}
    total = 0
    selected = sys.argv[1].split(",")
    with (OUT/"text.jsonl").open("x") as f:
        for r in rows(h["names"],h["start"],h["stop"]):
            rgb = base(r)
            xy = centers(r)
            lay = {k:torch.as_tensor(a,device=e.device) for k,a in layouts(xy).items()}
            clean = reader.prepare(Image.fromarray(rgb))["visual"]
            for size in h["sizes"]:
                for c,s in CS:
                    expired()
                    item = next(records)
                    assert (r["id"],size,c,s)==(item["id"],item["size"],item["c"],item["s"])
                    image = edit(rgb,xy,size,c,s)
                    assert sha(image.tobytes())==item["rgb"]
                    p = reader.prepare(image)
                    for name,v,ix in arms(lay,p["visual"],clean):
                        if name not in selected:
                            continue
                        prior = item["arms"][name]
                        outputs,audit = complete(reader,v,ix,prior,name not in checks)
                        if name not in checks:
                            checks[name] = audit
                        for i,(u,q) in enumerate(zip(outputs,h["qs"],strict=True)):
                            y = int(target(q,c,s)<0)
                            gold,other = q["answers"][y],q["answers"][1-y]
                            pair = prior["pair"][i]
                            cls = categorize(u["answer"],gold,other)
                            first = h["tokens"][i][y]==prior["top"][i]
                            right = pair[y]>pair[1-y]
                            counts[size,name,q["task"]].update({
                                "n":1,"eos":int(u["eos"]),"first":int(first),
                                "standalone":int(u["answer"].strip().lower()==gold.lower()),
                                "strict":int(right),cls:1,"lose":int(right and cls!="hit"),
                                "gain":int(not right and cls=="hit")})
                        print(json.dumps(dict(id=r["id"],size=size,c=c,s=s,arm=name,outputs=outputs)),
                              file=f,flush=True)
                        total += 1
                print(r["product"],size,total)
    assert next(records,None) is None and total == h["count"]*len(selected)
    cols = ("n","first","strict","standalone","hit","miss","both","none","eos","gain","lose")
    table("short.csv",[dict(arm=a,size=s,task=t,**{k:m[k] for k in cols}) for (s,a,t),m in counts.items()])
    save("summary.json",dict(inputs=parents(),source=run,cap=16,calls=total,checks=checks,first_match=True,
                             peak=torch.cuda.max_memory_allocated()))


if __name__=="__main__":
    main()
