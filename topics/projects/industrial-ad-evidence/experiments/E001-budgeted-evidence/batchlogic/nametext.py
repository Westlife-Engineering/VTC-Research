"""PB00t. Perfect count records followed by the same three-name list as in the image condition."""
import torch
from batchlogic.names import MAPS, MODES, inventory
from batchlogic.design import RECORDS, text, parse
from common import save
from fruitqa.read import setup, templates
from scorecard import parents, read
from temporalqa.design import WORDS, CAP


@torch.inference_mode()
def main():
    ids = parents()
    cfg = read(ids[0])
    assert cfg["text"] == {r: text(r) for r in RECORDS} and cfg["prompts"] == inventory()
    e, rd = setup("7B", ids, WORDS)
    out = {r: {s: {m: [] for m in MODES} for s in MAPS} for r in RECORDS}
    lengths, checks = {}, []
    for s in MAPS:
        for m in MODES:
            for i, q in enumerate(cfg["prompts"][s][m]):
                inputs = templates(e, None, None, [text(r) + q for r in RECORDS], False, WORDS, True)
                z = inputs[0]
                assert all(t["text"] == lengths.setdefault(m, z["text"]) for t in inputs)
                answers = rd.run(None, inputs, z["bare"][0, :0], z["ids"][0, :0], "text", cap=CAP)
                if s == MAPS[0]:
                    y = e.model.generate(input_ids=z["ids"], attention_mask=z["mask"], do_sample=False,
                                         repetition_penalty=1., max_new_tokens=CAP, use_cache=True)
                    checks.append(y[0, z["text"]:].tolist() == answers[0]["tokens"])
                for r, a in zip(RECORDS, answers, strict=True):
                    out[r][s][m].append(a)
    save("outputs.json", out)
    save("summary.json", dict(inputs=ids, lengths=lengths, checks=checks, calls=rd.calls, cap=CAP,
         correct={m: [sum(parse(out[r][s][m][i], True) == r[i] for r in RECORDS for s in MAPS)
                      for i in range(3)] for m in MODES}))


if __name__ == "__main__":
    main()
