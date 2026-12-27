"""Quality only. Qwen2.5-VL, 12 prompts sharing one post-merger sequence."""
import json
import sys
import time
import torch
from PIL import Image

from binding.panel import SIDE, CS, base, centers, edit, layouts, questions, rows
from common import OUT, expired, save, sha
from contrast.language import Sharded
from engine import Engine, tensor_hash
from scorecard import parents, read


def arms(lay, v, clean):
    for key in ("full", "grid", "both", "left", "right", "neither"):
        i = lay[key]
        yield key, v[i], i
    means = v.float().reshape(7, 2, 7, 2, -1).mean((1, 3)).half().reshape(49, -1)
    yield "mean", means, lay["grid"]
    i, j, mask = lay["both"], lay["swap"], lay["marks"][:, None]
    yield "swap_xy", v[i], j
    yield "swap_content", v[j], i
    yield "swap_order", v[j], j
    yield "only_local", torch.where(mask, v[i], clean[i]), i
    yield "only_outside", torch.where(mask, clean[i], v[i]), i


class Reader:
    def __init__(self, e, qs):
        self.e = e
        self.qs = qs
        self.pack = {}
        self.checks = []
        self.calls = 0
        self.first = None

    def init(self, p, image):
        e = self.e
        self.ps = []
        self.prefix = pre = p["prefix"]
        self.tokens = []
        for q in self.qs:
            t = e.inputs(image, SIDE, q["prompt"])
            assert t["prefix"] == pre and t["n"] == 196
            assert torch.equal(p["pixels"], t["pixels"]) and torch.equal(t["grid"], p["grid"])
            raw = e.tokenizer.encode(t["prompt_text"], add_special_tokens=False)
            ids = []
            for word in q["answers"]:
                j, = e.tokenizer.encode(word, add_special_tokens=False)
                assert e.tokenizer.encode(t["prompt_text"]+word, add_special_tokens=False) == raw+[j]
                ids.append(j)
            self.tokens.append(ids)
            pos = e.model.get_rope_index(t["ids"], t["grid"], attention_mask=t["mask"])[0]
            emb = e.model.get_input_embeddings()(t["ids"])
            t.update(pos=pos, before=emb[:, :pre].clone(), after=emb[:, pre+196:].clone())
            self.ps.append(t)
        self.first = self.ps[0]
        self.text = [t["text"] for t in self.ps]
        self.tok = torch.tensor(self.tokens, device=e.model.lm_head.weight.device)
        assert torch.equal(p["ids"], self.first["ids"])

    def prepare(self, image):
        p = self.e.prepare(image, SIDE, prompt=self.qs[0]["prompt"])
        if self.first is None:
            self.init(p, image)
        assert torch.equal(p["ids"], self.first["ids"]) and torch.equal(p["pos"], self.first["pos"])
        assert torch.isfinite(p["visual"]).all()
        return p

    def batch(self, v, ix):
        e = self.e
        k = len(v)
        b = len(self.qs)
        j = slice(self.prefix, self.prefix+k)
        if k not in self.pack:
            length = max(self.text)+k
            emb = v.new_zeros(b, length, e.width)
            pos = self.first["pos"].new_zeros(3, b, length)
            mask = self.first["mask"].new_zeros(b, length)
            for a, t in enumerate(self.ps):
                full = e.assemble(t, v, ix)
                u = self.text[a]+k
                emb[a, :u] = full["inputs_embeds"][0]
                pos[:, a, :u] = full["position_ids"][:, 0]
                mask[a, :u] = full["attention_mask"][0]
                assert torch.equal(t["pos"][:, :, self.prefix:self.prefix+196],
                                   self.first["pos"][:, :, self.prefix:self.prefix+196])
            self.pack[k] = (emb, pos, mask)
        emb, pos, mask = self.pack[k]
        emb[:, j] = v
        pos[:, :, j] = self.first["pos"][:, :, self.prefix:self.prefix+196].index_select(2, ix)
        z = e.lm(inputs_embeds=emb, position_ids=pos, attention_mask=mask, use_cache=False).last_hidden_state
        end = torch.as_tensor(self.text, device=z.device)+k-1
        last = z[torch.arange(b, device=z.device), end]
        logits = e.model.lm_head(last.to(e.model.lm_head.weight.device)).float()
        assert torch.isfinite(logits).all()
        return logits

    def answer(self, name, v, ix, p):
        assert v.shape == (len(ix), self.e.width) and len(ix) == (196 if name == "full" else 49)
        logits = self.batch(v, ix)
        if self.calls == 0 or (self.calls < 12 and name in ("both", "swap_xy")):
            self.verify(name, p, v, ix, logits)
        self.calls += 1
        pairs = logits.gather(1, self.tok)
        return dict(k=len(ix), pair=pairs.tolist(), top=logits.argmax(-1).tolist(),
                    mass=logits.softmax(-1).gather(1, self.tok).sum(-1).tolist(),
                    coords=tensor_hash(ix), content=tensor_hash(v))

    def verify(self, name, p, v, ix, logits):
        e = self.e
        emb, pos, mask = self.pack[len(ix)]
        for a in (0, min(6, len(self.ps)-1), len(self.ps)-1):
            u = self.text[a]+len(v)
            t = self.ps[a]
            data = e.assemble(t, v, ix)
            assert torch.equal(emb[a:a+1, :u], data["inputs_embeds"])
            assert torch.equal(pos[:, a:a+1, :u], data["position_ids"])
            assert mask[a, :u].all() and not mask[a, u:].any()
            full = e.model(**data).logits[0, -1].float()
            if name == "full":
                raw = e.model(input_ids=t["ids"], attention_mask=t["mask"], pixel_values=p["pixels"],
                              image_grid_thw=t["grid"], use_cache=False).logits[0, -1].float()
                assert torch.equal(raw, full)
            delta = (logits[a] - full.to(logits.device)).abs()
            self.checks.append(dict(name=name, q=a, native=name == "full", b1=tensor_hash(full),
                                    max=float(delta.max()), pair_error=float(delta[self.tok[a]].max()),
                                    top_match=bool(int(full.argmax()) == int(logits[a].argmax()))))


@torch.inference_mode()
def main():
    model, prods, start, stop, sizes = sys.argv[1:]
    names = list(map(int, prods))
    assert model in {"3B", "7B"}
    e = Engine() if model == "3B" else Sharded(read(parents()[0])["source"])
    reader = Reader(e, questions())
    begin = time.monotonic()
    count = 0
    with (OUT/"predictions.jsonl").open("x") as f:
        for r in rows(names, int(start), int(stop)):
            rgb = base(r)
            xy = centers(r)
            layout = layouts(xy)
            lay = {k: torch.as_tensor(a, device=e.device) for k, a in layout.items()}
            clean = reader.prepare(Image.fromarray(rgb))["visual"]
            for size in sizes.split(","):
                for c, s in CS:
                    expired()
                    image = edit(rgb, xy, size, c, s)
                    p = reader.prepare(image)
                    answers = {name: reader.answer(name, v, ix, p)
                               for name, v, ix in arms(lay, p["visual"], clean)}
                    data = dict(id=r["id"], product=r["product"], group=r["group"], xy=xy, c=c, s=s,
                                size=size, rgb=sha(image.tobytes()), clean=tensor_hash(clean), arms=answers)
                    print(json.dumps(data, allow_nan=False, separators=(",", ":")), file=f, flush=True)
                    count += 1
                print(model, r["product"], count, size, reader.calls, round(time.monotonic()-begin, 2))
    save("summary.json", dict(model=model, input=parents(), lock=e.lock, qs=reader.qs, tokens=reader.tokens,
                              text=reader.text, checks=reader.checks, count=count, calls=reader.calls, side=SIDE,
                              names=names, start=int(start), stop=int(stop), sizes=sizes.split(","),
                              peak=[int(torch.cuda.max_memory_allocated(i)) for i in range(torch.cuda.device_count())]))


if __name__ == "__main__":
    main()
