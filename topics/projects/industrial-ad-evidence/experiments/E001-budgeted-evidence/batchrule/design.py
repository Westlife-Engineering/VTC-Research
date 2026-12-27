"""OU. Shift an unknown, batch-wide inspection rule by changing only one labeled example."""
from itertools import product

from slotqa.design import STATES

COLORS = ("Y","W","R")
PRESENT = ("FE","ET")
FACTORS = tuple(product(range(2),repeat=4))  # site, occupied-code, occupancy at the diagnostic example, order
KINDS = ("triad","pivot","base","known")
LETTERS = ("A","B")
CAP = 6
INTRO = ("Each bottle has two sticker sites: upper (near the middle) and lower (near the base). "
         "A sticker of either type counts as present. The code depends only on whether one site has a sticker. "
         "That site is fixed for this batch. Present and absent at that site have different codes, A and B.\n")
FOOT = "Reply with the letter only."
SITES = ("upper","lower")


def code(s,r,j):
    assert s in STATES and r in (0,1) and j in (0,1)
    return LETTERS[j^int(s[r]=="E")]


def evidence(r,j,t,o,kind="triad"):
    """For fixed j,t,o, changing r changes only the two unequal-site photos, never their labels."""
    assert kind in KINDS and (r,j,t,o) in FACTORS
    cue = PRESENT[r^(1-t)]
    seq = [("both","FT"),("empty","EE"),("pivot",cue)]
    use = dict(triad=seq,pivot=seq[2:],base=seq[:2],known=[])[kind]
    if o:
        use = use[::-1]
    return [(k,s,code(s,r,j)) for k,s in use]


def bits(s):
    assert s in STATES
    a,b = ["yes" if w!="E" else "no" for w in s]
    return f"Upper sticker present: {a}. Lower sticker present: {b}."


def dialog(r,j,t,o,kind="triad",mode="code",flip=0,q=None,demos_text=False,query_first=False):
    """Images are references to semantic roles. Only state-based controls serialize any occupancy."""
    assert mode in ("code","rule") and flip in (0,1)
    assert mode=="code" or q is None
    pieces = []
    def add(s):
        if pieces and pieces[-1][0]=="text":
            pieces[-1] = ("text",pieces[-1][1]+s)
        else:
            pieces.append(("text",s))
    add(INTRO)
    if query_first:
        assert mode=="code" and q is None and kind=="triad" and not demos_text
        add("Test bottle: ")
        pieces.append(("image","query"))
        add("\n")
    if kind=="known":
        add(f"The relevant site is {SITES[r]}. Its code is {LETTERS[j]} for present and {LETTERS[1-j]} for absent.\n")
    for i,(key,state,y) in enumerate(evidence(r,j,t,o,kind)):
        add(f"Example {i+1}: ")
        if demos_text:
            add(bits(state))
        else:
            pieces.append(("image",key))
        add(" Code "+y+".\n")
    if query_first:
        add("What is the code for the test bottle? "+FOOT)
    elif mode=="code":
        add("Test bottle: ")
        if q is None:
            pieces.append(("image","query"))
        else:
            add(bits(q))
        add("\nWhat is the code for the test bottle? "+FOOT)
    else:
        add(f"Which sticker site determines the code? A. {SITES[flip]} B. {SITES[1-flip]}. "+FOOT)
    return pieces


def predicted(kind,r,j,t,o,mode,flip,q):
    if mode=="rule":
        return LETTERS[r^flip]
    return code(q,r,j)


def controls():
    seen = {}
    for kind in KINDS:
        for r,j,t,o in FACTORS:
            for w in (*PRESENT,"FT","EE"):
                pieces = dialog(r,j,t,o,kind,q=w,demos_text=True)
                assert len(pieces)==1 and pieces[0][0]=="text"
                yield dict(arm=kind,site=r,polarity=j,pivot=t,order=o,task="code",flip=0,
                           query=w,body=pieces[0][1],answer=code(w,r,j))
            for f in (0,1):
                pieces = dialog(r,j,t,o,kind,"rule",flip=f,demos_text=True)
                assert len(pieces)==1 and pieces[0][0]=="text"
                yield dict(arm=kind,site=r,polarity=j,pivot=t,order=o,task="rule",flip=f,
                           query="none",body=pieces[0][1],answer=LETTERS[r^f])
