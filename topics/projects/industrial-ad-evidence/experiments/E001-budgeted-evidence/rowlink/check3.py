"""MB05c. Verify 3B before joining 7B. Keep preliminary output in the run."""
from rowlink.mask_score import result,parents,save

if __name__=='__main__':
    runs=parents()[:2]
    _,ctrl,_,paired=result(*runs)
    assert all(r['model']=='3B' and r['units']==12 for r in ctrl)
    save('summary.json',dict(runs=runs,counts=ctrl,paired=paired))
