"""OY01. Query the same six rules over perfectly specified ordered counts."""
import torch

from batchlogic.design import RULES, RECORDS, text, prompts, truth, parse
from fruitqa.read import setup, templates
from common import save
from scorecard import parents, read
from temporalqa.design import WORDS, CAP


@torch.inference_mode()
def main():
    ids = parents()
    s = read(ids[0])
    assert s["prompts"] == prompts() and s["records"] == {r: text(r) for r in RECORDS}
    e, rd = setup("7B", ids, WORDS)
    answers, checks, lengths = {r: {} for r in RECORDS}, {}, {}
    for k in RULES:
        ts = templates(e, None, None, [text(r) + prompts()[k] for r in RECORDS], False, WORDS, True)
        z = ts[0]
        ans = rd.run(None, ts, z["bare"][0, :0], z["ids"][0, :0], "text", cap=CAP)
        native = e.model.generate(input_ids=z["ids"], attention_mask=z["mask"], do_sample=False,
                                  repetition_penalty=1., max_new_tokens=CAP, use_cache=True)
        checks[k] = native[0, z["text"]:].tolist() == ans[0]["tokens"]
        lengths[k] = [t["text"] for t in ts]
        for r, a in zip(RECORDS, ans, strict=True):
            answers[r][k] = a
    save("answers.json", answers)
    save("summary.json", dict(inputs=ids, n=48, checks=checks, lengths=lengths, calls=rd.calls, cap=CAP,
         counts={k: sum(parse(answers[r][k]) == truth(r)[k] for r in RECORDS) for k in RULES},
         peak=[torch.cuda.max_memory_allocated(i) for i in range(2)]))


if __name__ == "__main__":
    main()
