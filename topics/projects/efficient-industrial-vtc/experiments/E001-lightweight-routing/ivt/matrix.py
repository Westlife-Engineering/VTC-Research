"""Prediction-independent timing schedules. Execution is explicit and separate."""
from .quality import COLUMNS
from .spec import RUNS, put, read, sha
from .timing import FREE_COMPARE, HIST_COMPARE


def matrix():
    result = {}
    for group in ("primary", "historical"):
        projection = "last" if group == "primary" else "all"
        tasks = {}
        for block in range(4):
            for arm in FREE_COMPARE:
                tag = f"public.{projection}.{arm.name}.{block}"
                tasks[tag] = ["timing", f"public-{block}", arm.name, projection, "wall", "0"]
        result[group] = tasks
    for stage in ("cal", "legacy", "segments"):
        tasks = {}
        for projection in COLUMNS:
            for arm in HIST_COMPARE:
                if stage == "cal":
                    flags = ["cal", "wall", "8"]
                elif stage == "legacy":
                    flags = ["legacy", "wall", "1", "8"]
                    if arm.method != "prefix":
                        flags.append("0")
                else:
                    flags = ["legacy", "segments", "1" if arm.method == "prefix" else "0"]
                tag = f"{stage}.{projection}.{arm.name}"
                tasks[tag] = ["timing", flags[0], arm.name, projection, *flags[1:]]
        result[stage] = tasks
    tasks = {}
    for proj in COLUMNS:
        for d in (3, 8):
            for suite in ("wall", "segments"):
                args = ["timing", "high", f"prefix-{d}", proj, suite, "1", "8"]
                tasks[f"high.{suite}.{proj}.prefix-{d}"] = args
    result["high"] = tasks
    for name, requests in result.items():
        path = RUNS / "matrix" / (name + ".json")
        if not path.exists():
            put(path, requests)
        assert read(path) == requests
        print(name, len(requests), sha(path))


if __name__ == "__main__":
    matrix()
