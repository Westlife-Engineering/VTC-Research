"""R122. Independent support-only and query stages. This file only materializes configs."""
import argparse

from configure import setup
from runio import grouped, rows
import resolution_assets as lib


def bank(name,level,prev=None,retry=None):
    assert (prev is None)==(level=="trial")
    products=lib.sets(grouped(rows(lib.SAMPLES)),level)
    setup(name,["R00a1","V00"]+([prev] if prev else []),["bank616"],stage=lib.BANK,samples=lib.SAMPLES,
          size=lib.EDGE,k=0,decision=lib.DOC,round_id="R122",extra=lib.CODES,audit=True,scheme="typical_MAD_22",
          amount=500_000_000 if level=="trial" else 7_000_000_000,workers=min(8,len(products)),
          level=level,bank_products=products,probe=prev,**({"retry_parent":retry} if retry else {}))


def query(name,level,prev=None,retry=None,trial="B122s",rest="B122"):
    from budget_verify import locked_parent
    from resolution_verify import SPECS, LEVELS, CODES
    assert (level=="smoke")==(prev is None)
    src=locked_parent()
    setup(name,["R01","R69","V00",trial,rest]+([prev] if prev else []),list(SPECS),stage="resolution",
          k=0,decision=lib.DOC,round_id="R122",size=lib.EDGE,samples=LEVELS[level],level=level,
          audit=level!="complete",workers=6 if level=="smoke" else 8,repeat_parent=prev,
          library=lib.origins(trial,rest),library_parents=[trial,rest],extra=src["code"]+lib.CODES+CODES,
          assets=src["assets"],cpu_parents=src["cpu_parents"],amount=1_500_000_000 if level=="complete" else 100_000_000,
          **({"retry_parent":retry} if retry else {}))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("name")
    p.add_argument("level",choices=["trial","rest","smoke","regression","complete"])
    p.add_argument("--prev")
    p.add_argument("--retry")
    p.add_argument("--trial",default="B122s")
    p.add_argument("--rest",default="B122")
    args=p.parse_args()
    if args.level in ("trial","rest"):
        bank(args.name,args.level,args.prev,args.retry)
    else:
        query(args.name,args.level,args.prev,args.retry,args.trial,args.rest)
