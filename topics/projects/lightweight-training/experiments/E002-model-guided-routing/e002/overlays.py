"""Representative-sample overlays for direction 8: support, query with its mask, a zoom, and two selections.

Each figure is one binary question: the normal support, the query with its defect mask, a zoom around the
defect (or around the reference's first cell for a normal item), the reference selection and one arm's
selection on the 24x24 grid. Colours are the first three categorical slots of the reference palette in a
fixed role order, and each category also has its own mark, so identity never depends on colour alone:
aqua plain = selected by both, blue with a dot = reference only, orange with a diagonal = arm only.
"""
from __future__ import annotations

from collections import defaultdict
import json
from pathlib import Path

from PIL import Image, ImageColor, ImageDraw, ImageFilter, ImageFont

from .cohort import Sample
from .scoring import binary_reading

EDGE = 672
CELL = EDGE // 24
GAP = 10
BLUE, ORANGE, AQUA, RED, INK, GREY = "#257de0", "#f47230", "#00b894", "#ec4647", "#191919", "#666666"
REFERENCE = "q16-global"
ARMS = ("div", "q8", "q24", "q32", "q-merger", "ad8", "ad16", "ad24", "ad32", "ad-merger", "ad-compare",
        "q-attn", "ad-attn")
LEGEND = "aqua = selected by both   blue with a dot = reference only   orange with a diagonal = arm only   red = defect mask"


def font(size: int):
    for name in ("DejaVuSans.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    return ImageFont.load_default()


def read(record: dict, reading="first-token") -> str:
    return binary_reading(record["answer"], reading) or f"invalid ({record['answer']['text'][:14]})"


def cases(records: list[dict], reading="first-token") -> dict:
    """Per arm against the reference: binary questions whose correctness differs, and counts of unchanged ones."""
    base = {row["question_id"]: row for row in records if row["variant"] == "base" and row["arm"] == REFERENCE}
    out = defaultdict(lambda: dict(rescued=[], lost=[], both_correct=0, both_wrong=0))
    for row in records:
        other = base.get(row["question_id"])
        if (row["variant"] != "base" or other is None or row["kind"] != "binary" or row["arm"] not in ARMS
                or not (row.get("selection") or {}).get("query_cells")):
            continue
        entry = dict(question_id=row["question_id"], product=row["product"], camera=row["camera"], role=row["role"],
                     defect_code=row["defect_code"], area_bin=row["area_bin"], truth=row["truth_letter"],
                     reference_answer=read(other, reading), arm_answer=read(row, reading))
        correct = entry["arm_answer"] == entry["truth"]
        if correct == (entry["reference_answer"] == entry["truth"]):
            out[row["arm"]]["both_correct" if correct else "both_wrong"] += 1
        else:
            out[row["arm"]]["rescued" if correct else "lost"].append(entry)
    return dict(out)


def _square(path: Path, box=None) -> Image.Image:
    with Image.open(path) as source:
        image = source.convert("RGB")
    return image.resize((EDGE, EDGE), Image.Resampling.BICUBIC) if box is None else image.crop(box).resize(
        (EDGE, EDGE), Image.Resampling.LANCZOS)


def _truth(sample: Sample, view: str) -> Image.Image | None:
    mask = sample.items[view]["mask"]
    if not mask:
        return None
    with Image.open(sample.data / mask) as source:
        return source.convert("L").resize((EDGE, EDGE), Image.Resampling.NEAREST).point(lambda v: 255 if v else 0)


def layers(reference: set[int], arm: set[int]) -> list[tuple[int, str, str | None]]:
    return ([(c, AQUA, None) for c in sorted(reference & arm)] + [(c, BLUE, "dot") for c in sorted(reference - arm)]
            + [(c, ORANGE, "diagonal") for c in sorted(arm - reference)])


def draw_cells(draw: ImageDraw.ImageDraw, marks: list[tuple[int, str, str | None]], origin=(0, 0), cell: int = CELL) -> None:
    """Cells at `cell` pixels each; `origin` is the top-left of cell (0, 0) in panel coordinates."""
    for c, colour, mark in marks:
        x, y = origin[0] + (c % 24) * cell, origin[1] + (c // 24) * cell
        draw.rectangle((x, y, x + cell - 1, y + cell - 1), fill=ImageColor.getcolor(colour, "RGBA")[:3] + (130,),
                       outline=(255, 255, 255, 235), width=2)
        middle = x + cell // 2
        if mark == "dot":
            draw.ellipse((middle - 4, y + cell // 2 - 4, middle + 4, y + cell // 2 + 4), fill=(255, 255, 255, 255))
        elif mark == "diagonal":
            draw.line((x + 5, y + cell - 6, x + cell - 6, y + 5), fill=(255, 255, 255, 255), width=3)


def draw_grid(draw: ImageDraw.ImageDraw, origin=(0, 0), cell: int = CELL) -> None:
    for k in range(25):
        draw.line((origin[0] + k * cell, origin[1], origin[0] + k * cell, origin[1] + 24 * cell), fill=(255, 255, 255, 80))
        draw.line((origin[0], origin[1] + k * cell, origin[0] + 24 * cell, origin[1] + k * cell), fill=(255, 255, 255, 80))


def panel(sample: Sample, view: str, truth: Image.Image | None, title: str, marks=None, box=None) -> Image.Image:
    image = _square(sample.data / sample.items[view]["image"]).convert("RGBA")
    grid = Image.new("RGBA", image.size)
    draw_grid(ImageDraw.Draw(grid))
    image = Image.alpha_composite(image, grid)
    if truth is not None:
        tint = Image.new("RGBA", image.size, ImageColor.getcolor(RED, "RGBA")[:3] + (68,))
        image = Image.composite(Image.alpha_composite(image, tint), image, truth)
    if marks:
        layer = Image.new("RGBA", image.size)
        draw_cells(ImageDraw.Draw(layer), marks)
        image = Image.alpha_composite(image, layer)
    if truth is not None:
        edge = truth.filter(ImageFilter.MaxFilter(7)).filter(ImageFilter.FIND_EDGES)
        image = Image.composite(Image.new("RGBA", image.size, RED), image, edge)
    if box:
        image = image.crop(box).resize((EDGE, EDGE), Image.Resampling.LANCZOS)
    draw = ImageDraw.Draw(image)
    draw.text((8, 6), title, fill=INK, font=font(18), stroke_width=3, stroke_fill=(255, 255, 255))
    return image.convert("RGB")


def figure(sample: Sample, entry: dict, reference: dict, arm: str, chosen: dict, path: Path) -> None:
    view = entry["question_id"].split("::")[0]
    pair = next(p for p in sample.pairs if p["pair_id"] == sample.items[view]["pair_id"])
    item = sample.items[view]
    support = _square(sample.support_image(pair["support"]["R1"]))
    truth = _truth(sample, view)
    if truth is not None and truth.getbbox():
        x0, y0, x1, y1 = truth.getbbox()
        cx, cy = (x0 + x1) // 2 // CELL, (y0 + y1) // 2 // CELL
        half = max(4, (max(x1 - x0, y1 - y0) // CELL) // 2 + 3)
    else:
        cy, cx = divmod(reference["order"][0], 24)
        half = 4
    half = min(half, 12)
    left, top = max(0, min(24 - 2 * half, cx - half)) * CELL, max(0, min(24 - 2 * half, cy - half)) * CELL
    box = (left, top, left + 2 * half * CELL, top + 2 * half * CELL)
    both = layers(set(reference["query_cells"]), set(chosen["query_cells"]))
    panels = [support, panel(sample, view, truth, "query + mask"),
              panel(sample, view, truth, f"zoom {2 * half}x{2 * half} cells, both selections", both, box),
              panel(sample, view, truth, f"{REFERENCE} ({len(reference['query_cells'])} cells)", layers(set(reference["query_cells"]), set())),
              panel(sample, view, truth, f"{arm} ({len(chosen['query_cells'])} cells)", layers(set(), set(chosen["query_cells"])))]
    sheet = Image.new("RGB", (len(panels) * (EDGE + GAP) - GAP, EDGE + 60), "white")
    for index, image in enumerate(panels):
        sheet.paste(image, (index * (EDGE + GAP), 60))
    text = ImageDraw.Draw(sheet)
    text.text((8, 6), f"{item['product']} {item['camera']}   {item['role']}   {item['defect_code']}   {item['area_bin']}", fill=INK, font=font(22))
    text.text((8, 32), f"binary truth {entry['truth']}:   {REFERENCE} -> {entry['reference_answer']}    {arm} -> {entry['arm_answer']}"
              f"    |    {LEGEND}", fill=GREY, font=font(16))
    path.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(path)


def main(limit: int = 2) -> int:
    from .summarize import load
    sample = Sample()
    reading = json.loads((sample.run / "acceptance" / "parse-rule.json").read_text())["primary"]
    records, _ = load(sample, reading)
    out = sample.run / "summary"
    found = cases(records, reading)
    (out / "cases.json").write_text(json.dumps(found, indent=1, ensure_ascii=False) + "\n")
    chosen = {(row["arm"], row["question_id"]): row["selection"] for row in records
              if row["variant"] == "base" and row["kind"] == "binary" and (row.get("selection") or {}).get("query_cells")}
    reference = {qid: selection for (arm, qid), selection in chosen.items() if arm == REFERENCE}
    drawn = 0
    for arm in sorted(found):
        for kind in ("rescued", "lost"):
            for entry in found[arm][kind][:limit]:
                view = entry["question_id"].split("::")[0]
                name = sample.items[view]["group_id"].replace("/", "_")
                figure(sample, entry, reference[entry["question_id"]], arm, chosen[arm, entry["question_id"]],
                       out / "overlays" / f"{arm}-{kind}-{name}.png")
                drawn += 1
    return drawn


if __name__ == "__main__":
    count = main()
    print(f"overlays: {count} figures")
