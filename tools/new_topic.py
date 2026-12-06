"""Create a Topic from its minimal template and regenerate the portfolio."""

import argparse
from repository import repository_lock
from datetime import date
from pathlib import Path

from build_index import build
from repository import CATEGORIES, ROOT, SLUG, STATUSES, markdown, topics, write_new


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--topic", required=True)
    parser.add_argument("--title", required=True)
    parser.add_argument("--category", choices=CATEGORIES, default="candidate")
    parser.add_argument("--status", choices=STATUSES)
    args = parser.parse_args()
    root = args.root.resolve()
    try:
        with repository_lock(root):
            if not SLUG.fullmatch(args.topic) or not args.title.strip():
                raise ValueError("Specify a lowercase Topic slug and a nonempty title")
            if args.topic in topics(root):
                raise ValueError(f"Topic ID already exists: {args.topic}")
            folder = root / "topics" / CATEGORIES[args.category][0] / args.topic
            template = ROOT / "templates" / "topic"
            readme = (template / "README.md").read_text(encoding="utf-8")
            readme += "\n" + (template / f"{args.category}.md").read_text(encoding="utf-8")
            status_body = (template / "STATUS.md").read_text(encoding="utf-8")
            today = date.today().isoformat()
            metadata = {"topic_id": args.topic, "title": args.title,
                        "category": args.category, "status": args.status or {
                            "survey": "completed", "archive": "archived"
                        }.get(args.category, "active"),
                        "execution_milestone": "not-run", "started": today, "updated": today}
            folder.mkdir(parents=True)
            write_new(folder / "README.md", readme.replace("{title}", args.title))
            write_new(folder / "STATUS.md", markdown(metadata, status_body))
            build(root)
    except (OSError, ValueError) as error:
        parser.exit(1, f"{error}\n")
    print(folder.relative_to(root).as_posix())


if __name__ == "__main__":
    main()
