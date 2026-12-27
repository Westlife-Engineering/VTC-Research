"""OK02. Rigid clockwise quarter turn, standard in-frame candidate lists."""
from PIL import Image
from amend.design import HALVES
from amend.panel import SETS
from queryfields.design import six

NATIVE = ("q64","q256","reverse64")


def clockwise(image):
    return image.transpose(Image.Transpose.ROTATE_270)


def axis(c):
    return {"x":"y","y":"x"}[SETS[c][0]]


def bit(c):
    # Clockwise: (x,y) -> (1-y,x). Old top becomes new right.
    return int(SETS[c][0]=="y")


def change_words(c,s):
    for old,new in zip(HALVES[SETS[c][0]],HALVES[axis(c)],strict=True):
        s = s.replace(old,new)
    return s


def prompts(c):
    return {k:change_words(c,v) for k,v in six(c).items()}
