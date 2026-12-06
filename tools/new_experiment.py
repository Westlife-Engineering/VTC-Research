"""Register a scientific question in a Topic and assign it an Experiment ID."""

import argparse
from repository import repository_lock
from pathlib import Path

from build_index import INDEX_END, INDEX_START, build
from repository import ROOT, SLUG, experiments, markdown, topics, write_new


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--topic", required=True)
    parser.add_argument("--name", required=True, help="Lowercase slug that names the scientific question")
    parser.add_argument("--title", help="Title for the experiment index")
    args = parser.parse_args()
    root = args.root.resolve()
    try:
        with repository_lock(root):
            if not SLUG.fullmatch(args.name) or (args.title is not None and not args.title.strip()):
                raise ValueError("Specify a lowercase Experiment slug and a nonempty title")
            records = topics(root)
            if args.topic not in records:
                raise ValueError(f"Unknown Topic: {args.topic}")
            topic, info = records[args.topic]
            if info["category"] != "project":
                raise ValueError(f"Topic {args.topic} needs an approved promotion before adding an Experiment")
            existing = experiments(topic)
            for folder, _ in existing.values():
                if folder.name.partition("-")[2] == args.name:
                    raise ValueError(f"Experiment already registered at {folder.relative_to(root).as_posix()}")
            identifier = f"E{max((int(key[1:]) for key in existing), default=0) + 1:03d}"
            index = topic / "experiments" / "README.md"
            folder = index.parent / f"{identifier}-{args.name}"
            template = ROOT / "templates" / "experiment"
            title = args.title or args.name.replace("-", " ")
            readme = (template / "README.md").read_text(encoding="utf-8").replace("{title}", title)
            plan = (template / "PLAN.md").read_text(encoding="utf-8").replace("{title}", title)
            folder.mkdir(parents=True)
            if not index.exists():
                write_new(index, f"# 实验索引\n\n{INDEX_START}\n{INDEX_END}\n")
            write_new(folder / "README.md", markdown({"experiment_id": identifier, "topic_id": args.topic,
                                                   "title": title, "stage": "已立项", "finding": "",
                                                   "next_step": "锁定对照协议"}, readme))
            write_new(folder / "PLAN.md", plan)
            build(root)
    except (OSError, ValueError) as error:
        parser.exit(1, f"{error}\n")
    print(folder.relative_to(root).as_posix())


if __name__ == "__main__":
    main()
