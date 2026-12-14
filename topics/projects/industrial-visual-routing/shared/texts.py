"""Freeze actual question-only salience inputs, independently of model output."""

from shared.specs import *
from transformers import AutoTokenizer
from shared.jobs import controls, prepared


def main():
    for scale, root in MODELS.items():
        tok = AutoTokenizer.from_pretrained(root, local_files_only=True)
        texts = {}
        for d in PUBLIC + IND:
            a = load(manifest(d))
            if d in ("POPE", "TextVQA"):
                controls([s for s in a if s["dev"]])
            rows = []
            for r in a:
                q = r["question"].replace("<image>", "").strip()
                assert q
                query = tok.encode(q, add_special_tokens=False)
                assert query and 151655 not in query
                item = dict(id=r["id"], text=q, ids=query, prompt=r["prompt"])
                if "shuffled_id" in r:
                    item.update(
                        shuffled_id=r["shuffled_id"],
                        shuffled_ids=tok.encode(
                            r["shuffled_question"].strip(), add_special_tokens=False
                        ),
                    )
                rows.append(item)
            texts[d] = rows
        p = R / f"inputs/{scale}-texts.json"
        atomic(
            p,
            dict(
                model=REV[scale],
                yes=tok.encode("Yes", add_special_tokens=False),
                no=tok.encode("No", add_special_tokens=False),
                texts=texts,
            ),
        )
        print(p, digest(p), flush=True)


if __name__ == "__main__":
    main()
