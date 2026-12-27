"""ME00. Resolve local LLaVA and CLIP, verifying the E002 lock and native environment."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

from common import OUT, save, sha

FAMILY = "liuhaotian/llava-v1.5-7b"
VISION = "openai/clip-vit-large-patch14-336"
SHA = "c121f0432da27facab705978f83c4ada465e46fd"
LOCAL = Path.home()/"vtc-envs/fourier-llava"
SRC = LOCAL/"src/LLaVA"
LOCK = (Path(os.environ["IED_EXP"]).parents[2] /
        "fourier-backbone-landscape/experiments/E002-llava-fourier-budget-sweep/weights.lock.json")
LOCK_SHA = "d0287eeffc8cb26da92c22bd19b282466cab0aac2f23af71191de7de162664c5"


def legacy():
    """Resolve the upstream release in its own environment before importing torch."""
    assert "transformers" not in sys.modules and "torch" not in sys.modules
    overlay = str(Path.home()/"vtc-envs/e008-train/site")
    assert overlay in sys.path
    sys.path.remove(overlay)
    os.environ["PYTHONPATH"] = os.pathsep.join(x for x in os.environ["PYTHONPATH"].split(os.pathsep) if x != overlay)
    import transformers
    import torch
    import accelerate
    import llava
    assert Path(llava.__file__).resolve().is_relative_to(SRC)
    assert transformers.__version__ == "4.40.2" and Path(transformers.__file__).resolve().is_relative_to(LOCAL)
    assert torch.__version__ == "2.5.1+cu118" and accelerate.__version__ == "0.30.1"
    return dict(torch=torch.__version__, transformers=transformers.__version__, accelerate=accelerate.__version__,
                file=llava.__file__, search=sys.path)


def pinned(full, expected=None):
    assert sha(LOCK.read_bytes()) == LOCK_SHA
    def git(*args):
        return subprocess.check_output(["git","-C",str(SRC),*args],text=True).strip()
    assert git("rev-parse","HEAD") == SHA and git("status","--porcelain","--","llava") == ""
    source = {str(f.relative_to(SRC)): sha(f.read_bytes()) for f in sorted((SRC/"llava").rglob("*.py"))}
    lock = json.loads(LOCK.read_bytes())
    receipts = {}
    for name in (FAMILY, VISION):
        obj = lock[name]
        revision = obj["revision"]
        folder = Path.home()/"vtc-assets/models-by-rev"/(name+"@"+revision[:12])
        assert folder.resolve(strict=True).name == revision
        for k, v in obj["files"].items():
            p = folder/k
            assert p.stat().st_size == v["bytes"]
            digest = v.get("sha256", v.get("git_blob"))
            assert p.resolve().name == digest
            if full:
                if "sha256" in v:
                    h = hashlib.sha256()
                    with p.open("rb") as f:
                        for piece in iter(lambda:f.read(4<<20),b""):
                            h.update(piece)
                else:
                    h = hashlib.sha1(b"blob %d\0" % v["bytes"] + p.read_bytes())
                assert h.hexdigest() == digest
            receipts[str(p)] = dict(digest=digest, size=v["bytes"], time=p.stat().st_mtime_ns)
        # Prevent a second model serialization from taking precedence.
        if name == FAMILY:
            assert {p.name for p in folder.iterdir()} == set(obj["files"])
        else:
            assert not any(folder.glob("*.safetensors")) and not any(folder.glob("*.index.json"))
        print(name,revision,flush=True)
    out = dict(files=receipts,source=source,commit=SHA,lock=LOCK_SHA)
    if not full:
        assert expected == out
    return out


def location(name):
    rev = json.loads(LOCK.read_text())[name]["revision"]
    return str(Path.home()/"vtc-assets/models-by-rev"/(name+"@"+rev[:12]))


def prompt(q):
    from llava.conversation import conv_templates
    c = conv_templates["llava_v1"].copy()
    c.append_message(c.roles[0], "<image>\n"+q["prompt"])
    c.append_message(c.roles[1], None)
    return c.get_prompt()


def options(tok, q):
    from llava.mm_utils import tokenizer_image_token
    s = prompt(q)
    ids = tokenizer_image_token(s, tok)
    assert ids.count(-200)==1 and ids[0]==1
    suffix = []
    for w in q["answers"]:
        seq = tokenizer_image_token(s+" "+w,tok)
        assert seq[:len(ids)] == ids
        suffix.append(seq[len(ids):])
    return dict(ids=ids, suffix=suffix, text=s)


def main():
    env = legacy()
    from transformers import AutoTokenizer
    from binding.panel import questions
    from llava.model.language_model.llava_llama import LlavaLlamaForCausalLM
    path = OUT/"pip-freeze-effective.txt"
    path.write_bytes(subprocess.check_output([sys.executable, "-m", "pip", "freeze"]))
    tok = AutoTokenizer.from_pretrained(location(FAMILY), use_fast=False, local_files_only=True)
    choices = [options(tok, q) for q in questions()]
    print([x["suffix"] for x in choices],flush=True)
    receipts = pinned(True)
    save("summary.json",dict(env=env, freeze=sha(path.read_bytes()), choices=choices, assets=receipts,
                             cls=LlavaLlamaForCausalLM.__name__))


if __name__=="__main__":
    main()
