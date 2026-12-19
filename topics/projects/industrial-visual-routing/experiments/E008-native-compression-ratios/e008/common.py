"""E008 paths and frozen settings.

Everything that produces a reading is E007's code, imported unchanged: the same engine, product
libraries, features, selectors and signals. E008 only keeps several fractions of the visual rows
per image instead of one, and adds baseline selections.
"""
from __future__ import annotations

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
EXP = HERE.parent
TOPIC = EXP.parents[1]
ROOT = TOPIC.parents[2]
E007 = TOPIC / "experiments/E007-native-resolution-routing"
E007_RESULTS = E007 / "results"
R = ROOT / ".tmp/e008"

sys.path.insert(0, str(E007))
import e007.common as base  # noqa: E402

# e007's modules take the run tree from e007.common when they are imported.
base.R = R

import e007.data  # noqa: E402
import e007.replay  # noqa: E402
import e007.select  # noqa: E402

assert e007.data.R == e007.replay.R == e007.select.R == R, "run tree patch came too late"
from e007.common import (ANSWER, ARMS, D1_NEIGHBORS, DATASETS, ENDPOINTS, MODEL, PROMPT, PY, REV,  # noqa: E402
                         ROUTE_NAMES,  # noqa: E402
                         SRC, TAPS, digest, git_head, load, log, put, sha256_bytes, sha256_file)
from e007.data import budget, check_image  # noqa: E402
from e007.features import normalize, residual_profile  # noqa: E402
from e007.replay import ROUTES, SIGNALS, carried  # noqa: E402
from e007.select import divergence, image_scores, select_all, stable_top, trajectory  # noqa: E402

SETS = "SETS"  # SETS-VLM: AnoPrune v1 appendix A.2 static-image port, as E006's SETS_VLM
ARMS8 = (*ENDPOINTS, SETS)  # measured at every fraction in the core wave
RATIOS = (2, 4, 5, 8, 12)  # kept fraction 1/d of the N visual rows; 1/3 is E007's
EXTRA_RATIOS = (6, 16)  # second wave, same arms
REFERENCE = 3  # E007's fraction, read from its committed scores
PREFIX = (41, 178, 180)  # the 192-step positions the routes read
# Files whose bytes decide a reading of the core wave. Later waves add their own module, which is
# hashed into every worker's identity but does not have to exist when the core wave is planned.
CORE8 = ("common.py", "sweep.py", "worker.py")


def core_hashes():
    """E007's runtime files and E008's core files."""
    out = {f"e007/{k}": v for k, v in base.code_hashes().items()}
    out.update({f"e008/{name}": sha256_file(HERE / name) for name in CORE8})
    return out


def code_hashes():
    """Every E008 module present next to this file."""
    return {f"e008/{p.name}": sha256_file(p) for p in sorted(HERE.glob("*.py"))}
