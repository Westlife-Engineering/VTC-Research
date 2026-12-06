"""Check repository links, record provenance and generated result consistency."""

import argparse
from collections import Counter
from functools import cache
from pathlib import Path
import posixpath
import re
import subprocess
import unicodedata
from urllib.parse import unquote, urlsplit

from markdown_it import MarkdownIt

from build_index import build
from repository import ROOT


MARKDOWN = MarkdownIt().enable("table")
MARKDOWN.validateLink = lambda target: True  # Inspect file: and relative targets as well.


def markdown_files(root):
    paths = subprocess.check_output(
        ["git", "ls-files", "-z", "--cached", "--others", "--exclude-standard"], cwd=root
    ).decode("utf-8").split("\0")
    return {path for path in paths if path and (root / path).is_file()}


def tokens(path):
    return MARKDOWN.parse(path.read_text(encoding="utf-8-sig"))


def text_tokens(token):
    return "".join(text_tokens(child) for child in token.children) if token.children else (
        token.content if token.type in {"text", "code_inline", "image"} else ""
    )


def github_slug(name):
    return "".join(
        character.replace(" ", "-")
        for character in name.lower()
        if character in " -_" or unicodedata.category(character)[0] in "LMN"
    )


def anchors(path):
    ids = set(re.findall(r"""<(?:a|span)\s+[^>]*?(?:id|name)=["']([^"']+)["']""",
                         path.read_text(encoding="utf-8-sig")))
    counts = Counter()
    contents = tokens(path)
    for index, token in enumerate(contents):
        if token.type != "heading_open":
            continue
        name = github_slug(text_tokens(contents[index + 1]))
        counter = counts[name]
        slug = name
        while slug in ids:
            counter += 1
            slug = f"{name}-{counter}"
        counts[name] = counter
        ids.add(slug)
    return ids


def link_targets(path):
    for token in tokens(path):
        for child in token.children or ():
            if child.type == "link_open":
                yield child.attrGet("href")
            if child.type == "image":
                yield child.attrGet("src")


def link_problems(root):
    files = markdown_files(root)
    folders = {"."} | {parent.as_posix() for file in files for parent in Path(file).parents}
    problems = []
    sibling_references = 0
    read_anchors = cache(anchors)
    for file in sorted(files):
        if not file.lower().endswith(".md"):
            continue
        for href in set(link_targets(root / file)):
            try:
                url = urlsplit(href)
            except ValueError:
                problems.append(f"{file}: malformed link {href}")
                continue
            target_path = unquote(url.path)
            fragment = unquote(url.fragment)
            if url.scheme == "file":
                if "MLLM" in target_path.split("/"):
                    sibling_references += 1
                else:
                    problems.append(f"{file}: use a repository-relative link instead of {href}")
                continue
            if url.scheme or url.netloc:
                continue
            normalized = posixpath.normpath(posixpath.join(posixpath.dirname(file), target_path))
            if target_path.startswith("/"):
                normalized = posixpath.normpath(target_path.lstrip("/"))
            if not target_path:
                normalized = file
            if re.fullmatch(r"(?:\.\./)+MLLM(?:/.*)?", normalized):
                sibling_references += 1
                continue
            if normalized not in files and normalized not in folders:
                problems.append(f"{file}: missing link target {href}")
                continue
            if fragment and normalized.lower().endswith(".md"):
                path = root / normalized
                lines = re.fullmatch(r"L([0-9]+)(?:-L([0-9]+))?", fragment)
                if lines:
                    first, last = int(lines[1]), int(lines[2] or lines[1])
                    if 1 <= first <= last <= len(path.read_text(encoding="utf-8").splitlines()):
                        continue
                elif fragment in read_anchors(path):
                    continue
                problems.append(f"{file}: missing anchor {href}")
    return sorted(set(problems)), sibling_references


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--links-only", action="store_true", help="Check links during migration")
    args = parser.parse_args()
    root = args.root.resolve()
    try:
        errors, sibling = link_problems(root)
        if not args.links_only:
            errors.extend(f"{path}: generated content differs from its records"
                          for path in build(root, check=True))
    except (OSError, ValueError, subprocess.CalledProcessError) as error:
        parser.exit(1, f"{error}\n")
    for error in errors:
        print(error)
    if sibling:
        print(f"External read-only MLLM references (outside this checkout): {sibling}")
    if not errors:
        print("Repository checks passed.")
    return int(bool(errors))


if __name__ == "__main__":
    raise SystemExit(main())
