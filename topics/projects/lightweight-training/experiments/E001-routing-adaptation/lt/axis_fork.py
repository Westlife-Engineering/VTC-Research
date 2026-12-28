"""DScale7. Matched DScale3 replay inputs with three reworded or spatial questions."""
from hashlib import sha256

from . import axis_questions as aq, view_diversity as vd, view_fork as vf
from .axis_questions import ARMS
from .data_build import key
from .score_io import check
from .view_fork import END, FORK, N, PANEL, SAVES, fit, sf, sl, st

LOCKS = {
    "coarse_first": "401a1016d13298f61058d80d212227f7511383feb104e3b1b9589960bb98d3ad",
    "coarse_last": "911f199dba0d58fb641d37ddd3a402306a8d8d755ebd2e58e754709c60001d42",
    "factored": "0e1e6a515aa837e1d8d7492d340dd65eb43d3d808ee2af1c2693a5fdc10f61f9",
    "reword": "3dde258fdd2de6dc16d5cc977e6fd358f804f8230874529e6a02243a15e387d6",
}
LAYOUT = "782f7103d975536ab294860081e03fa6d7544da037fe5a4803e7f00a16bbd349"
# Tokenizer preflight over every distinct new menu. Includes 64+16 visual tokens.
PACKED = {"vis":136, "loc":162, "axis":159}
CHANGED = {"coarse_first": ("vis",), "coarse_last": ("loc",),
           "factored": ("vis","loc"), "reword": ("vis","loc")}


def settings(arm):
    check(arm in ARMS, "unknown axis arm")
    return vd.settings("replay")


def presentation(row, i, arm):
    check(arm in ARMS, "unknown axis arm")
    return vd.presentation(row,i,"replay")


def precheck(c):
    return vf._precheck(c, "DScale7", "axis", ARMS, settings)


def prepare(c, rows):
    state,order,meta,suffix = vf._prepare(c, rows, precheck(c), c["axis_arm"], aq.transform,
                                          LOCKS, settings, presentation)
    check(vd.rows_hash(aq.design(len(rows))) == LAYOUT, "axis design lock")
    meta["identity"].update(layout=LAYOUT, version=aq.VERSION)
    return state,order,meta,suffix


def candidate_record(item,row,ids):
    """Keep the actual semantic task distinct from its position in the three-question batch."""
    rec = sf.candidate_record(item,row,ids)
    for slot,qid,entry in zip(vd.FIELDS,item["qids"],rec["candidates"],strict=True):
        q = row["questions"][slot]
        check(qid == q["question_id"] and q["letters"][q["target"]] == q["answer"] and
              entry["options"][q["target"]] == q["semantic_answer"], "axis qid, target or answer")
        entry.update(slot=slot, semantic_field=q.get("semantic_field",slot), question_id=qid,
                     semantic_answer=q["semantic_answer"], answer=q["answer"])
    return rec


def compare_views(arm,event,prior):
    view = event["view_id"]
    check(view == prior["view_id"] and event["route"] == prior["route"] == vd.ROUTES[event["i"]%3]
          and event["supports"] == prior["supports"] and event["slots"] == prior["slots"],
          "replay visual input drift")
    for i,slot in enumerate(vd.FIELDS):
        check(prior["qids"][i] == key("v1",view,slot) and
              (event["qids"][i] != prior["qids"][i]) == (slot in CHANGED[arm]),
              "replay qid mismatch")
        length = prior["lengths"][i]
        if slot in CHANGED[arm]:
            length = PACKED[slot if arm == "reword" else "axis"]
        check(event["lengths"][i] == length, "replay question length")
    return dict(changed_queries=0,changed_refs=0,changed_routes=0,changed_global_queries=0)


def targets(changes,arm,source,record):
    labels = aq.answers(source)
    axes = set()
    for f,q in zip(vd.FIELDS,record["candidates"],strict=True):
        orig = source["questions"][f]
        kind = q["semantic_field"]
        changed = f in CHANGED[arm]
        spatial = changed and arm != "reword"
        check((q["prompt_sha256"] != sha256(orig["prompt"].encode()).hexdigest()) == changed and
              q["question_id"] == (key(aq.VERSION,source["view_id"],kind) if changed else orig["question_id"]),
              "changed prompt or id")
        if spatial:
            check(kind in aq.AXES and kind not in axes and set(q["options"]) == aq.OPTIONS[kind].keys()
                  and len(q["options"]) == 3 and q["semantic_answer"] == labels[kind], "axis label")
            axes.add(kind)
        else:
            check(kind == f and q["semantic_answer"] == orig["semantic_answer"] and
                  q["target"] == orig["target"] and q["options"] ==
                  [orig["option_ids"][a] for a in orig["letters"]], "preserved question")
        changes["changed_prompts"] += int(changed)
        changes["changed_semantics"] += int(spatial)
        changes["changed_"+f] += int(q["target"] != orig["target"])
        changes["asked_"+kind] += 1


class Exposure(sl.Exposure):
    def observe(self,row,item):
        view = item["view_id"]
        # SL1 adds each original field. Preserve any prior exposure of the same image,
        # then replace only newly inserted positional fields with their true tasks.
        previous = self.keys["semantic"]
        added = {(view,f) for f in vd.FIELDS if (view,f) not in previous}
        super().observe(row,item)
        previous.difference_update(added)
        for f in vd.FIELDS:
            q = row["questions"][f]
            previous.add((view,q.get("semantic_field",f)))
            self.keys["image_prompts"].add((view,q["prompt"]))
            self.keys["stems"].add(q["prompt"].splitlines()[0])


def complete(arm,rows,changes,book,own):
    n = len(rows)
    prompts = n*len(CHANGED[arm])
    semantics = 0 if arm == "reword" else prompts
    refs = dict(refs=vf.REF_VIEWS,ref_objects=vf.REF_OBJECTS,ref_files=vf.REF_VIEWS)
    fit.expect(own.summary(), events=n, questions=3*n, qids=3*n, image_prompts=3*n,
               semantic=3*n, query_tokens=3*64*n, ref_tokens=3*16*n, **refs)
    fit.expect(book.summary(), images=FORK*N, qids=3*FORK*N+prompts,
               image_prompts=3*FORK*N+prompts, semantic=3*FORK*N+semantics, **refs)
    fit.expect(changes,changed_prompts=prompts,changed_semantics=semantics,changed_type=0,
               changed_queries=0,changed_refs=0,changed_routes=0,asked_type=n)
    for axis in aq.AXES:
        check(changes["asked_"+axis] == semantics//2, "axis coverage")


def _axis():
    return vf.Replay("axis",precheck,prepare,presentation,candidate_record,compare_views,
                     targets,Exposure,complete,("lt/axis_fork.py","lt/axis_questions.py"))


def train(host, rows, c, out, start):
    return vf._train(_axis(),host,rows,c,out,start)


def exposure(*args, **kwargs):
    return vf._exposure(_axis(),*args,**kwargs)


def audit(job):
    return vf._audit(_axis(),job)
