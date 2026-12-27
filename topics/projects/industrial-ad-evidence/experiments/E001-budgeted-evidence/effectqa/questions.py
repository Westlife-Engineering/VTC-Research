"""PQ01. Blind to model outputs. Same two choices in both directions."""
from effectqa.panel import FIELDS,TASK

# Manual sensitivity flags on PQ00 (zero-based pair indices). Keep every pair.
FLAGS = {"related_types": (10,24,29,47,49),
         "non_effect": (13,14,17,23,28,35),
         "related_effects": (26,33,52,55,57,60)}
STEM = {"type":"Which type of defect is present?",
        "appearance":"Which description matches the appearance of the defect?",
        "effect":"Which effect is more likely to be associated with the defect?"}


def questions(d,side):
    rows = d["answers"]
    category = d["category"].replace("_"," ").rstrip("1234")
    category = {"pcb":"printed circuit board","chewinggum":"chewing gum",
                "drink can":"drink container"}.get(category,category)
    lead = f"Product category: {category}. A defect is present.\n"
    texts = []
    for task in FIELDS:
        hint,target = "",task
        if task not in TASK:
            field = task.removeprefix("given_")
            hint = f"Defect {field}: {rows[side][field]}\n"
            target = "effect"
        q = lead+hint+STEM[target]+"\n"
        for j in (0,1):
            texts.append(q+f"A. {rows[j][target]}\nB. {rows[1-j][target]}\nReply with the option letter only.")
    return texts
