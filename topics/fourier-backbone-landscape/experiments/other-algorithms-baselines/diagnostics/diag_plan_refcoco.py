"""Per-document plan for one RefCOCO position intervention.

Combines the frozen sample (diagnostics/records/refcoco-sample.json) with the archived inputs of the
same arm, so the run can assert per expression that every input equals the accepted run's.
"""

import json
import sys
from pathlib import Path

import diag_common as common

# Where the sparse numbering and RPME were read (2026-12-06)
NUWA_REPOSITORY = (
    "Man-PaperRejected/Nuwa@175b7d57a7890b9818dd26d82f2d91d9868b0d80 "
    "transformers/src/transformers/models/llama/modeling_llama.py L478-L485: the repository's own method numbers "
    "the text after the image and the decode steps as LayerPos does; it has no RPME or VisionZip implementation "
    "(branch master only, no tags)")

MODES = {
    "sparse": dict(
        name="原稀疏位置 (PESP)",
        source="LayerPos arXiv:2609.23715v1 §3.2 and YahongWang1/LayerPos@d6a5bccfad1c6a8b548fd4cd699678c8b7571c2e "
               "vlmeval/vlm/llava/llava_pkg/model/llava_arch.py L762-L793",
        visual="position of retained patch = 35 + original index in the 576 grid; sequence order unchanged",
        text="tokens after the image keep the Vanilla numbering 35 + 576 + t; decode continues from there"),
    "rpme": dict(
        name="RPME (Nüwa ICLR 2026, appendix B.4, Algorithm 3) with the conventions listed here",
        source="https://proceedings.iclr.cc/paper_files/paper/2026/file/"
               "a46156bd3579c3b268108ea6aca71d13-Paper-Conference.pdf p.20 (sha256 a95e1cd076fb411cf67dcc60b97951b9dcb025dca6fb04ba8ab9a319e92ac13b)",
        visual="each token maps its own original index i in the 577-token CLIP sequence (CLS=0, patches 1-576): "
               "CLS -> s; others -> ceil(i * (e - s) / max(i)) + s with s = 35 and e = 35 + 575; "
               "the 24 contextual tokens use the original index of their target token",
        text="tokens after the image keep the Vanilla numbering 35 + 576 + t; decode continues from there "
             "(the same convention as the Nüwa repository's own method and LayerPos)",
        conventions=dict(
            index_base="577-token CLIP sequence of the pinned VisionZip code (its all_indices), not patch-only numbering",
            cls="index 0, anchored to s as the first element of Algorithm 3",
            contextual="the 24 merged tokens take the original index of their target token",
            reference="max over all 144 indices (equals I[k-1] only when the sequence is sorted; VisionZip's is not)",
            range="visual range [35, 610] inclusive, so the largest retained index lands on the last Vanilla visual position",
            order="feature order [120 dominant (spatial order), 24 contextual] is unchanged, so positions are not "
                  "monotone across the dominant/contextual boundary",
            ceiling="exact integer ceiling of the paper's formula",
            not_from_source="the paper and the public repository give no rule for CLS, merged tokens or the "
                            "follow-on text of VisionZip; these are local conventions, not Nüwa's implementation")),
}


def main(arm, mode):
    sample = json.loads((common.RECORDS / "refcoco-sample.json").read_text())
    keys = sorted({e["chunk"] for e in sample["expressions"]})
    archived = common.archive(arm, keys)
    docs = {}
    for e in sample["expressions"]:
        trace = archived[e["chunk"], e["doc_id"]]["trace"]
        if (trace["size"] != [e["width"], e["height"]] or trace["selector_text"] != (
                None if arm != "cdpruner" else trace["selector_text"])):
            raise ValueError(f"Archived size disagrees with the dataset for {e['chunk']}/{e['doc_id']}")
        shapes = (trace["tower_tokens"], trace["projected_tokens"], trace["clip_sequence"])
        if shapes != ((144, 144, 577) if arm == "visionzip" else (576, 576, 577)):
            raise ValueError(f"Archived shape {shapes} is not the accepted path for {e['chunk']}/{e['doc_id']}")
        docs[str(e["subset_id"])] = dict(
            chunk=e["chunk"], source_doc=e["doc_id"], replay=bool(e["replay"]),
            expect=dict(pixels=trace["pixels"], prompt=trace["prompt"], mask=trace["mask"],
                        source_rgb=trace["source_rgb"], size=trace["size"], max_new_tokens=trace["max_new_tokens"],
                        selector_text=trace["selector_text"]))
    plan = dict(task=sample["files"]["task"], arm=arm, mode=mode, generation=common.GENERATION, positions=MODES[mode],
                chunks=keys, docs=docs)
    path = common.INPUTS / "refcoco" / f"plan-{arm}.json"
    path.write_text(json.dumps(plan, ensure_ascii=False, indent=1) + "\n")
    print(json.dumps(dict(plan=str(path), sha256=common.digest(path), arm=arm, mode=mode, documents=len(docs),
                          replay=sum(d["replay"] for d in docs.values()), chunks=len(keys)), indent=1))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
