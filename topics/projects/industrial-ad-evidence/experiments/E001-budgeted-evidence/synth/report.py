"""Reprint compact counts from one AD01 analysis summary."""

import json
from pathlib import Path
import sys


def show(path):
    data = json.loads(path.read_text())
    for p, splits in data.items():
        for split, result in splits.items():
            print(p, split)
            print("arm wins up down base+ d+ n+ d n j SE_win NW_win win_ci")
            for arm, d in result["arms"].items():
                print(
                    arm,
                    *[int(d[k] * 32) for k in ["win"]],
                    d["win_up"],
                    d["win_down"],
                    *[int(d[k] * 32) for k in ["base_pos", "tp", "fp"]],
                    *[round(d[k], 3) for k in ["d", "n", "j"]],
                    *[int(result[side]["arms"][arm]["win"] * 16) for side in ["se", "nw"]],
                    [round(32 * x, 2) for x in result["win_ci"][arm]]
                )
            for action in ("swap", "full"):
                print(action, "wins j shuffled_win shuffled_j up down n_actions")
                for name, d in result[action].items():
                    print(
                        name,
                        *[round(d[k], 3) for k in ["win", "j", "shuffled_win", "shuffled_j"]],
                        d["rescue"],
                        d["loss"],
                        d["n_actions"]
                    )


if __name__ == "__main__":
    show(Path(sys.argv[1]))
