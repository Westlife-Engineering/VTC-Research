"""OJ00. Pre-output dictionary. Evidence of words, not a diagnosis or a synonym learned from the outputs."""
import re
from amend.panel import SETS

# Phrases matching the dataset's type (specific) and generic appearance-level families (broad).
TERMS = {
 "bottle": ((r"chip(?:s|ped|ping)?|break(?:age|s)?|broken|notch(?:es|ed)?|missing (?:piece|part|chunk|fragment)",
             r"crack(?:s|ed)?|fractur(?:e|ed|es)|nick(?:s|ed)?|jagged"),
            (r"contaminat(?:ed|ion|ions|ing)|foreign (?:object|material|matter|particle|substance)|debris|dirt(?:y)?|residue|impurit(?:y|ies)",
             r"stain(?:s|ed)?|spot(?:s|ted)?|speck(?:s)?|dust|smudg(?:e|ed|es)")),
 "metal_nut": ((r"bent|bend(?:s|ing)?|warp(?:ed|ing)?|deform(?:ed|ation|ity)|distort(?:ed|ion)|misshapen",
                r"dent(?:s|ed)?|irregular (?:shape|contour)|crooked|asymmetr(?:y|ic|ical)"),
               (r"discolo(?:u)?r(?:ed|ation|ing)|colo(?:u)?r (?:change|anomaly|variation|difference)|stain(?:s|ed)?",
                r"red|blue|paint(?:ed)?|smudg(?:e|ed|es)|spots?|marks?|patch(?:es)?")),
 "tile": ((r"glue|adhesive|tape",r"translucent|haze|hazy|shiny|glossy|transparent"),
          (r"gr[ae]y(?:ish)? (?:line|stroke|mark|streak|scratch|stripe|smear)s?",
           r"gr[ae]y(?:ish)?|stroke|dark (?:line|streak|scratch|mark)s?")),
 "capsule": ((r"crack(?:s|ed|ing)?|fractur(?:e|es|ed)|split(?:s|ting)?|fissures?",r"broken|lines?|slit|scratch(?:es|ed)?"),
             (r"squeez(?:e|ed|ing)|crush(?:ed|ing)?|dent(?:s|ed)?|deform(?:ed|ation|ity)|flatten(?:ed|ing)|compress(?:ed|ion)|misshapen",
              r"wrinkl(?:ed|e|es)|pinch(?:ed)?|irregular (?:shape|contour)|bent|collapsed|distort(?:ed|ion)")),
 "carpet": ((r"holes?|punctur(?:e|es|ed)|perforation|missing (?:fibers|threads|material)",r"tear|torn|gaps?|rips?|frayed"),
            (r"discolo(?:u)?r(?:ed|ation|ing)|colo(?:u)?r (?:change|anomaly|variation|difference)|stain(?:s|ed)?",
             r"spots?|smudg(?:e|ed|es)|patch(?:es)?|marks?|darker|lighter")),
 "leather": ((r"cuts?|slit(?:s)?|slic(?:e|ed)|slash(?:es|ed)?|gash(?:es)?|incision",r"tear|torn|scrat(?:ch|ches|ched)|crack(?:s|ed)?|split|seam"),
             (r"fold(?:s|ed|ing)?|creas(?:e|ed|es)|wrinkl(?:e|ed|es)|crumpled",r"ridge|ripple|raised|bulge|buckling"))
}
SIDE = {"x":(r"left|leftmost|lefthand",r"right|rightmost|righthand"),
        "y":(r"upper|top|above|topmost|uppermost",r"lower|bottom|below|bottommost|lowermost")}
NEG = r"no|not|none|without|cannot|can't|isn't|unable|unclear|neither|unidentifiable|indistinguishable"


def match(pattern,s):
    return bool(re.search(r"\b(?:"+pattern+r")\b",s.lower()))


def classify(c,field,raw,stop="eos",broad=False):
    """Codes 0/1 = single family, -1 absent, -2 both sides, -3 uncertainty/negation, -4 capped."""
    axis = SETS[c][0]
    if stop!="eos":
        return -4
    patterns = SIDE[axis] if field=="where" else tuple("|".join(g) if broad else g[0] for g in TERMS[c])
    flags = [match(p,raw) for p in patterns]
    if match(NEG,raw):
        return -3
    if sum(flags)==2:
        return -2
    return flags.index(True) if any(flags) else -1


def questions(c):
    axis,obj,_,_ = SETS[c]
    coordinate = {"x":"horizontal","y":"vertical"}[axis]
    pre = f"This {obj} has one annotated defect."
    k = " Describe what the defect looks like in one short phrase."
    w = f" Give the {coordinate} position of the defect within the image in one short phrase."
    return dict(kind=pre+k,where=pre+w,KW=pre+k+w,WK=pre+w+k)
