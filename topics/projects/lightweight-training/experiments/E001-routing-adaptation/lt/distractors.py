"""A2-Q2 offline counterfactual menus. Requires ground truth; never use for routing."""
import argparse
from collections import Counter
from hashlib import sha256
import json
import os
from pathlib import Path

from .score_io import NAMES, NONE, STEMS_V1, check, validate_question

VERSION = "lt-distractors-v1"
VERSIONS = ("original", "concrete", "all_wrong", "swap")
FIELDS = ("type", "loc")
LOCKS = {
    "dev1": "688bb78b027d5c9e7b74ff832893d28f587949f1520cf456bf5bf69e3cac8fdc",
    "dev2": "b4ca7277a0595e98c3504deba7f00918db7f052e039119e5734786614c652eb6",
}


def key(*parts):
    message = json.dumps([VERSION, 42, *parts], ensure_ascii=False, separators=(",", ":"))
    return sha256(message.encode()).hexdigest()


def orders(q):
    """Rejection-sample a deterministic derangement of the wrong concrete choices."""
    parent = q["question_id"]
    original = [q["option_ids"][letter] for letter in q["letters"]]
    t, n = q["target"], original.index(NONE)
    wrong = [i for i in range(len(original)) if i not in (t, n)]
    check(len(wrong)>=3, "expected at least three wrong concrete choices")
    for attempt in range(256):
        sources = sorted(wrong, key=lambda i: key("perm", parent, attempt, i))
        if all(i!=j for i,j in zip(wrong,sources,strict=True)):
            break
    else:
        raise ValueError("failed to derange")
    concrete = original.copy()
    for dest,src in zip(wrong,sources,strict=True):
        concrete[dest] = original[src]
    all_wrong = concrete.copy()
    if t!=n:
        # Nest the treatment: add exactly one exchange of the negative option.
        i = min(wrong,key=lambda j:key("none",parent,j))
        all_wrong[n], all_wrong[i] = all_wrong[i], all_wrong[n]
    swap = original.copy()
    i = min(wrong,key=lambda j:key("truth",parent,j))
    swap[t], swap[i] = swap[i], swap[t]
    return original, concrete, all_wrong, swap


def render(q, field, version, order):
    letters = q["letters"].copy()
    ids = dict(zip(letters,order,strict=True))
    names = {l:NAMES[field][v] for l,v in ids.items()}
    lines = [STEMS_V1["design"][field], *(f"{l}. {names[l]}" for l in letters),
             "Answer with one option letter only."]
    prompt = "\n".join(lines)
    t = order.index(q["semantic_answer"])
    parent = q["question_id"]
    return dict(question_id=key("qid",parent,field,version,prompt), parent_question_id=parent,
                variant=version, prompt=prompt, letters=letters, answer=letters[t], target=t,
                semantic_answer=q["semantic_answer"], options=names, option_ids=ids)


def variants(row):
    """Return eight (version, field, question) triples from a locked dev1 or dev2 row.

    No I/O. The caller verifies the full panel digest before passing individual rows.
    """
    check(row["version"]=="lt-real-v1" and row["role"]=="design" and row["support_role"]=="bank"
          and row["seed"]==42 and row["scope"]=="per-camera", "unexpected Q2 source")
    by_field = {}
    for f in FIELDS:
        q = row["questions"][f]
        validate_question(row,f,q)
        expected = sha256(f"42/v1/{row['view_id']}/{f}".encode()).hexdigest()
        check(q["question_id"]==expected and q["semantic_answer"]==row["code" if f=="type" else "loc"],
              "question identity or label drift")
        by_field[f] = [render(q,f,v,order) for v,order in zip(VERSIONS,orders(q),strict=True)]
        first = by_field[f][0]
        check(all(q.get(k)==v for k,v in first.items() if k not in
                  ("question_id","variant","parent_question_id")), "original prompt drift")
    return [(v,f,by_field[f][i]) for i,v in enumerate(VERSIONS) for f in FIELDS]


def audit(root):
    """Check the two locked panels on CPU, including actual tokenization without model weights."""
    from .host import AutoProcessor, MODEL, template

    proc = AutoProcessor.from_pretrained(MODEL,local_files_only=True,use_fast=False)
    ids, groups, panels = set(), set(), {}
    for panel,h in LOCKS.items():
        raw=(root/"manifests"/(panel+".jsonl")).read_bytes()
        check(sha256(raw).hexdigest()==h, "unexpected panel")
        rows=list(map(json.loads,raw.splitlines()))
        check(len(rows)==192,"wrong size")
        evidence=sha256()
        stats={}
        for row in rows:
            check(row["group_id"] not in groups,"reused object")
            groups.add(row["group_id"])
            refs={}
            for version,field,q in variants(row):
                validate_question(row,field,q)
                qid=q["question_id"]
                check(qid not in ids and qid!=q["parent_question_id"],"duplicate Q2 ID")
                ids.add(qid)
                evidence.update((qid+"\n").encode())
                text=template(proc,q["prompt"],1)
                tokens=proc.tokenizer.encode(text,add_special_tokens=False)
                check(tokens.count(151655)==2,"unexpected image count")
                opts=[]
                for letter in q["letters"]:
                    seq=proc.tokenizer.encode(text+letter,add_special_tokens=False)
                    check(seq[:-1]==tokens,"answer tokenization")
                    opts.append(seq[-1])
                signature=(Counter(tokens),opts)
                check(refs.setdefault(field,signature)==signature and len(set(opts))==len(opts),
                      "text tokens or answer vocabulary changed")
                old=row["questions"][field]["option_ids"]
                new=q["option_ids"]
                none=next(l for l in q["letters"] if new[l]==NONE)
                for group in (row["visibility"],"all"):
                    counts=stats.setdefault(f"{group}/{field}/{version}",
                        {name:Counter() for name in ("answer","none","moved","bare_length")})
                    counts["answer"][q["answer"]]+=1
                    counts["none"][none]+=1
                    counts["moved"][sum(old[l]!=new[l] for l in q["letters"])]+=1
                    counts["bare_length"][len(tokens)]+=1
        panels[panel]=dict(input=h,rows=len(rows),qid_sha256=evidence.hexdigest(),stats=stats)
        print(panel,evidence.hexdigest(),flush=True)
    return dict(source=sha256(Path(__file__).read_bytes()).hexdigest(),questions=len(ids),panels=panels)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",required=True,type=Path)
    args=parser.parse_args()
    check(os.environ.get("CUDA_VISIBLE_DEVICES")=="","CPU audit only")
    result=audit(Path(os.environ["LT_ROOT"]))
    with args.out.open("x") as f:
        print(json.dumps(result,indent=2,sort_keys=True),file=f)
    print(args.out,sha256(args.out.read_bytes()).hexdigest())
