"""Resolve the local CLIP snapshot while retaining its Hub ID in the export."""
import os
import runpy
from pathlib import Path

from llava_compat import patch_llava_local_vision_tower


if __name__ == "__main__":
    patch_llava_local_vision_tower(os.environ["CLIP_DIR"])
    runpy.run_path(str(Path(os.environ["LLAVA_SRC"]) / "scripts/merge_lora_weights.py"),
                   run_name="__main__")
