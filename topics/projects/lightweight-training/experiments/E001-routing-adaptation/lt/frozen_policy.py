"""C5. Apply the frozen B5 image policy on one view before the question is read."""
from functools import lru_cache
import json
from pathlib import Path

from .locks import ROOT, digest

BASE = "20261227T235458Z-gpu41-9f0f51b9e538457290d6d2257e8deca9"
MODEL = "e8306574b71f2e03e58a96829a0b8c84b74630d815a039ef8aca8de6d304e753"
TRAIN = "0d34b6ea2ae1b87f2a7548a88be6148354255776f19f73f456517dc433c0e43a"


@lru_cache(maxsize=1)
def read_policy(sha):
    d = ROOT/"runs"/BASE
    f = d/"score/model.json"
    if sha != MODEL or digest(f) != sha or json.loads((d/"evidence.json").read_bytes())["score/model.json"]["sha256"]!=sha:
        raise ValueError("unverified action head")
    model = json.loads(f.read_bytes())
    if model["identity"]["adapter"]!="m512" or model["train_sha256"]!=TRAIN:
        raise ValueError("B5 training split or adapter mismatch")
    return model


def apply(routes, k, c):
    from .action_score import choose_one, PAIR
    from .host import make_slots
    from .routes_action import action_features
    if BASE not in c["parents"] or k!=70 or c["ref_k"]!=[16] or c["slots"]!=[0]:
        raise ValueError("expected fixed B5 parent, one normal and 70 inspection tokens")
    model = read_policy(c["action_sha256"])
    selection = choose_one(model, action_features(routes))
    assert selection in PAIR
    slots = make_slots(routes, selection, k, c["ref_k"])
    slots[-1]["meta"].update(policy="policy_image", action_sha256=MODEL)
    return slots
