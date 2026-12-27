"""OA01. A transfer from the nut-rich bag and the same number of washers back."""
from itertools import permutations
import re
from common import parent_file,read_jsonl,sha
from locofields.data import SAFE
from scorecard import read

NUTS=(0,1,3,4)
PAIRS=tuple(permutations(range(4),2))
NUMBERS=tuple(permutations(NUTS,2))
ARMS=("full","mean")
WORDS=("Yes","No","First","Second")+tuple("0123456789")
SINGLE=("How many hexagonal nuts are in this bag? Answer with one digit only, using 0 if none.",
        "How many round split washers are in this bag? Answer with one digit only, using 0 if none.")
RULE=("Each bag contains four loose rings in total: hexagonal nuts and round split washers. "
      "Ignore the screws. Both bags must end up with exactly 2 nuts and 2 washers each. "
      "You may only swap nuts from one bag for the same number of washers from the other. ")
PAIR=(RULE+"Can both bags meet that target? Reply only Yes or No.",
      RULE+"If this cannot be done, reply only No. Otherwise give the bag that sends nuts "
           "and the number of nuts to send. Reply only First or Second followed by a space and the number.",
      "Which bag contains more hexagonal nuts? Ignore screws and washers. Reply only First or Second.")


def note(a,b):
    return (f"First bag contains {a} nuts and {4-a} washers. "
            f"Second bag contains {b} nuts and {4-b} washers.\n")


def load(panel):
    h=read(panel)
    audit=h["inputs"][1]
    def rows(run,key,field):
        path=parent_file(run,key+".jsonl")
        assert sha(path.read_bytes())==read(run)[field]
        return read_jsonl(path)
    allrows=rows(audit,"inputs","digest")
    assert all(set(r)==set(SAFE) for r in allrows)
    cases={r["ticket"]:r for r in allrows}
    groups=rows(panel,"groups","groups")
    assert sorted(t for g in groups for t in g["tickets"])==sorted(cases) and len(cases)==24
    assert len(groups)==6 and all(g["group"]==i and len(g["tickets"])==4 for i,g in enumerate(groups))
    return [[cases[t] for t in g["tickets"]] for g in groups]


def parse(value,kind):
    s=value.strip().removesuffix(".").strip().lower()
    fmt={"count":"[0-9]","can":"yes|no","plan":r"no|(?:first|second)\s+[0-9]","more":"first|second"}[kind]
    return " ".join(s.split()) if re.fullmatch(fmt,s) else ""


def job(a,b):
    assert a in NUTS and b in NUTS
    return ("first" if a>2 else "second")+" "+str(abs(a-2)) if a+b==4 else "no"


def works(a,b,plan):
    """Return true only for an actual legal exchange restoring both inventories."""
    if not plan or plan=="no":
        return False
    donor,n=plan.split()
    n=int(n)
    left,right=(a,b) if donor=="first" else (b,a)
    return 0<n<=min(left,4-right) and left-n==2 and right+n==2
