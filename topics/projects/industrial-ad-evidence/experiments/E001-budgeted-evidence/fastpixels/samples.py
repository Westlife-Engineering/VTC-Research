"""Deterministic boundary, half-period, slope and irregular RGB stimuli."""
import numpy as np
from PIL import Image
from fastpixels.coeff import SRC


def fixtures():
    i,j=np.indices((SRC,SRC))
    def rgb(a,b,c):
        return Image.fromarray(np.stack([a,b,c],axis=-1).astype(np.uint8))
    yield "checker",rgb(i%2*255,j%2*255,(i+j)%2*255)
    yield "slope",rgb(i,j,(i+127*j))
    yield "edges",rgb(255*((i==0)|(j==1023)),255*((j==0)|(i==1023)),255*((i==j)|(i+j==1023)))
    yield "bars",rgb((i<512)*255,(j<512)*255,((j//7+i//11)%2)*255)
    yield "noise",Image.fromarray(np.random.default_rng(1701).integers(0,256,(SRC,SRC,3),dtype=np.uint8))
