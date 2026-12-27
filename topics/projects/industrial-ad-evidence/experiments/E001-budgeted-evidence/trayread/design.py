"""NY01. One fixed question, NN independent of occupancy and of target location."""
import torch

PROMPT=('How many yellow pushpins are in each compartment? Read the 15 compartments of the tray '
        'in order (3 rows of 5, left to right, top to bottom). '
        'Give exactly 15 single digits separated by spaces. No other text.')
CAP=64
TOWERS=('board','isolated')
MODES=('raster','grouped','gaps','spaces','marked','reverse')
SIZES=(240,60)

def plan(mode,size,device):
    """Return (source cell and anchor, destination image row)."""
    assert mode in MODES and size in SIZES
    step=1 if size==240 else 2
    cell=torch.arange(15,device=device).repeat_interleave(size//15)
    local=torch.arange(16,device=device).view(4,4)[::step,::step].reshape(-1).repeat(15)
    if mode in ('raster','grouped'):
        ix=(cell//5*4+local//4)*20+cell%5*4+local%4
    else:
        ix=16*cell+local
    if mode=='reverse':cell=14-cell
    order=ix.argsort() if mode=='raster' else torch.arange(size,device=device)
    return cell[order],local[order],ix[order]

def format_rows(v,mode,size):
    assert v.ndim==3 and v.shape[:2]==(15,16)
    cell,local,ix=plan(mode,size,v.device)
    if size==240:
        y=v[cell,local]
    else:
        pooled=v.float().reshape(15,2,2,2,2,-1).mean((2,4)).reshape(15,4,-1).to(v.dtype)
        y=pooled[cell,2*(local//8)+(local%4)//2]
    return y,ix
