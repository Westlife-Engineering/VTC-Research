"""Training-only type supervision for the locked E003 768-workpiece prefix."""
import random

import torch
from torch.nn import functional as F

from lt import score_io
from lt.worker import SINGLES

MODES = ("full_type", "specific_type", "pool_all", "pool_random", "pool_positive")
CODES = {code: i for i, code in enumerate(score_io.CODES)}
_POOL_MODES = MODES[2:]
_PANEL_SIZE = 3072
_PREFIX_SIZE = 768
_WIDTH = 3584
_CELLS = 256
_TYPE_SLOT = SINGLES.index("type")
_ROW_KEYS = ("group_id", "role", "visibility", "mask_sha256", "mask_pixels", "code")


def _identity(row):
    return (*(row[key] for key in _ROW_KEYS), row["questions"]["type"])


class TypeLoss:
    """Apply one auxiliary loss to the same three-question training forward."""

    def __init__(self, mode, rows, seed, device):
        import engine as e

        e.check(mode in MODES, "unknown type supervision mode")
        e.check(len(rows) == _PANEL_SIZE and all(row["role"] == "train" for row in rows),
                "type supervision requires the full locked training panel")
        path = e.MAN / (e.TRAIN + ".jsonl")
        e.check(e.digest(path) == e.LOCK[e.TRAIN], "type supervision training panel digest")
        self._rows = {}
        for index, (row, frozen) in enumerate(zip(rows, e.lines(path), strict=True)):
            view = row["view_id"]
            identity = _identity(frozen)
            e.check(view not in self._rows and view == frozen["view_id"] and _identity(row) == identity,
                    "type supervision training panel identity or order")
            self._rows[view] = (index, identity)

        self.mode = mode
        self._seed = seed
        self.classifier = None
        self._masks = {}
        if mode in _POOL_MODES:
            from r3_train import _ordered_masks

            ordered = _ordered_masks(rows, e.MAN / (e.TRAIN + "-masks.jsonl"))
            self._masks = {row["view_id"]: mask for row, mask in ordered
                           if self._rows[row["view_id"]][0] < _PREFIX_SIZE}
            # Allocate the zero-initialized head without drawing from any training RNG.
            self.classifier = torch.nn.Linear(_WIDTH, len(CODES), bias=True, device="meta",
                                              dtype=torch.float32).to_empty(device=device)
            with torch.no_grad():
                self.classifier.weight.zero_()
                self.classifier.bias.zero_()

    def extra(self, row, indices, adapted, logits, examples, ce):
        from gpu_guard import check

        info = dict(active=False, loss=0.0, positive=None, pool=None)
        view = row["view_id"]
        check(row["role"] == "train" and view in self._rows, "type supervision requires a locked training row")
        index, identity = self._rows[view]
        check(_identity(row) == identity, "type supervision training row identity")
        if index >= _PREFIX_SIZE or row["visibility"] != "visible":
            return ce.new_zeros(()), info

        check(len(examples) == len(SINGLES) and ce.shape == (len(SINGLES),),
              "type supervision expected the three original question losses")
        packed, question = examples[_TYPE_SLOT]
        check(question == row["questions"]["type"], "type supervision question mismatch")
        score_io.validate_question(row, "type", question)
        code = question["semantic_answer"]
        check(code in CODES and code == row["code"], "type supervision target mismatch")

        if self.classifier is not None:
            loss = self._pool_loss(row, indices, adapted, CODES[code], info)
            if loss is None:
                return ce.new_zeros(()), info
        elif self.mode == "full_type":
            loss = ce[_TYPE_SLOT]
        else:
            options = packed[2]
            letters = question["letters"]
            check(len(options) == len(letters) and len(set(options)) == len(options),
                  "type supervision packed option mismatch")
            kept = [i for i, letter in enumerate(letters)
                    if question["option_ids"][letter] != score_io.NONE]
            restricted = logits[_TYPE_SLOT][[options[i] for i in kept]]
            loss = -restricted.log_softmax(-1)[kept.index(question["target"])]
        info.update(active=True, loss=float(loss.detach()))
        return loss, info

    def _pool_loss(self, row, indices, adapted, target, info):
        from gpu_guard import check
        from panels import training_mask_grid

        check(indices.ndim == 1 and indices.dtype == torch.long and
              adapted.shape == (len(indices), _WIDTH) and len(indices) > 0,
              "type supervision routed index/vector shape")
        cells = indices.detach().tolist()
        check(len(set(cells)) == len(cells) and all(0 <= cell < _CELLS for cell in cells),
              "type supervision routed indices")
        mask = self._masks[row["view_id"]]
        grid = training_mask_grid(mask).reshape(-1)
        positive = [i for i, cell in enumerate(cells) if grid[cell]]
        info.update(positive=len(positive), mask_sha256=mask["mask_sha256"])
        if not positive:
            return None
        if self.mode == "pool_all":
            chosen = list(range(len(cells)))
        elif self.mode == "pool_random":
            rng = random.Random(f"{self._seed}/{row['group_id']}")
            chosen = sorted(rng.sample(range(len(cells)), len(positive)))
        else:
            chosen = positive
        info["pool"] = [cells[i] for i in chosen]

        with torch.autocast(device_type=adapted.device.type, enabled=False):
            pooled = F.layer_norm(adapted[chosen].float().mean(dim=0), (_WIDTH,))
            label = torch.tensor([target], device=adapted.device, dtype=torch.long)
            return F.cross_entropy(self.classifier(pooled.unsqueeze(0)), label)
