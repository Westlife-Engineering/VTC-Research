"""PJ. No direction options. Reorder only the list of requested lines."""
from amend.panel import SETS

A = ("Appearance: This report describes one visible defect on the inspected item.\n"
     "Review: Check the affected region carefully.\n")
B = ("Appearance: The inspected item shows a visible defect that is documented here for review. "
     "The observation concerns the surface in the supplied photograph.\n"
     "Review: The inspector should examine this item again and check the affected region carefully before deciding "
     "whether the item meets the required standard for this product.\n")
STEM = "Position: The defect lies in the"
WORDS = (" left"," right"," upper"," lower")
FREE_CAP = 112
CAP = 16

def prompt(category, first=False):
    axis,obj = SETS[category][:2]
    dim = dict(x="horizontal",y="vertical")[axis]
    lines = ["Appearance: Describe what the defect looks like in one sentence.",
             "Review: Suggest how to inspect it more closely in one sentence.",
             f"Position: Give the {dim} position of the defect relative to the center of the image in one sentence."]
    if first:
        lines = lines[-1:]+lines[:2]
    return (f"This {obj} has one annotated defect. Write an English inspection report in exactly three lines. "
            "Follow this order and keep the line labels.\n"+"\n".join(lines))

# Allow reading throughout the question. Bounds below are local, half-open
# on assistant inputs. Prediction of the first direction uses the final stem row.
CONDITIONS = {
    "now":("",0,"all"),"short":(A,0,"all"),"long":(B,0,"all"),
    "gap":("",54,"all"),"early":(B,0,"early"),"late":(B,0,"late"),
    "off":(B,0,"off"),"review":(B,0,"review"),"now_off":("",0,"off"),
    "stem":(B,0,"stem"),"prefix":(B,0,"prefix"),
}
def bounds(mode,n):
    if mode=="all": return 0,10**6
    if mode=="off": return 0,0
    assert n==61
    return dict(early=(0,7),review=(27,34),late=(54,61),
                stem=(54,10**6),prefix=(0,54))[mode]
