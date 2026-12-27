"""R42. Same fitted queries for the three matching rules and two support budgets."""
import donor_match as dm
from control import get,E
from designs import write,paired,P,M
from stage_b01 import impact


def design():
    parent=dm.PARENT
    named={key:a for a,key in dm.SPECS.items()}
    named["full","independent"]=parent
    pairs=[(a,b) for a in dm.ARMS for b in (parent,P,M,"ag","A192","b6_m_bin")]
    pairs.extend((named["eight",m],named["full",m]) for m in dm.MODES)
    pairs.extend((named["eight","independent"],f"r09_r8_{fit}") for fit in ("loo","out"))
    facts={}
    for ref,alt in (("independent","joint"),("independent","shuffled"),("shuffled","joint")):
        facts[ref+"_to_"+alt]=[named[size,m] for size in ("full","eight") for m in (ref,alt)]
        pairs.extend((named[s,alt],named[s,ref]) for s in ("full","eight"))
    return pairs,facts


def main():
    d="records/R42.md"
    g=get(E/"configs/G09.json")
    code=g["code"]+["stage_donor_match.py","test_donor_match.py","tables.py","donor_cell.py",
                   "test_donor_cell.py","DONOR_CELL.md","reference_gate.py"]
    write("G42",dict(g,name="G42",arms=dm.ARMS,decision=d,program="donor_match.py",parents=dm.PARENTS,code=code,
                  reserve_bytes=1200000000,outputs=["fits.json","cells.csv","gates.csv","predictions.jsonl",
                                                    "summary.json","audit.json"]))
    paired("S42",["R01","G06","G09","G42"],d,*design(),amount=2400000000)
    impact("S42",risk=True)


if __name__=="__main__":main()
