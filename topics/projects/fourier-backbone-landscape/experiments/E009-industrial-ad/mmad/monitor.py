"""Progress from fully written blocks only, without opening model answers."""
import json
from pathlib import Path
from datetime import datetime
import time

from run import CFG, CHUNK, GROUPS, lines


def progress(root):
    rows=lines(root/'manifest.jsonl')
    counts=[sum(len(x['questions']) for x in rows[i:i+CHUNK]) for i in range(0,len(rows),CHUNK)]
    folder=root/'blocks'
    receipts=list(folder.glob('*.command.json'))
    if not receipts:
        return 'not started'
    sec=time.time()-min(p.stat().st_mtime for p in receipts)
    done=[{int(f.stem.split('-')[-1])//CHUNK for f in folder.glob(g+'-*.jsonl')} for g in GROUPS]
    n=[sum(counts[i] for i in group) for group in done]
    total=3*n[0]+8*n[1]
    paired=sum(counts[i] for i in set.intersection(*done))
    pr=total/(11*sum(counts))
    return dict(timestamp=datetime.now().astimezone().isoformat(timespec='seconds'),seconds=round(sec),
                group_questions=dict(zip(GROUPS,n)),fully_paired_questions=paired,requests=total,
                fraction=round(pr,4),remaining_seconds=round((1-pr)*sec/pr) if pr else None)


if __name__=='__main__':
    print(progress(Path(json.loads(CFG.read_bytes())['root'])))
