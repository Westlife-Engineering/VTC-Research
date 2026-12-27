"""ON00. Four actual bottles per color. The prompts never mention the answer balance."""
from itertools import product
import numpy as np
from PIL import Image
from common import sha

COLORS=('Y','W','R')
STATES=('FT','ET','FE','EE')
SLOTS=('upper','lower')
TASKS=(*SLOTS,'count')
WORDS=('Yes','No','0','1','2')
ARMS=('paired','split','space','tied','images','blur')
WIDTH=dict(paired=392,split=784,space=392,tied=392,images=784,blur=392)
CAP=6

def questions(i=None):
    if i is None:prefix='For this bottle, '
    else:
        assert i in range(4)
        prefix=f'Four bottles are shown in sequence. For bottle number {i+1}, '
    return [prefix+'is there a fruit picture sticker near the middle? Answer Yes or No only.',
            prefix+'is there a text sticker near the base? Answer Yes or No only.',
            prefix+'how many stickers are there? Answer with one digit only.']

def answer(s):
    assert s in STATES
    return [int(s[0]=='F'),int(s[1]=='T'),2-s.count('E')]

def orders():
    for inner,outer,within in product(range(2),repeat=3):
        # inner indicates the field that differs inside both frame pairs.
        a=('FT','ET','FE','EE') if inner==0 else ('FT','FE','ET','EE')
        seq=[a[i^(2*outer+within)] for i in range(4)]
        yield dict(inner=inner,outer=outer,within=within,states=seq)

def mean_frames(frames):
    assert len(frames)==4
    out=[]
    for a,b in (frames[:2],frames[2:]):
        v=(np.asarray(a,dtype=np.uint16)+np.asarray(b,dtype=np.uint16)+1)//2
        out.extend([Image.fromarray(v.astype('uint8'))]*2)
    return out

def pixel_digest(frames):
    return sha(b''.join(x.tobytes() for x in frames))
