"""PT00. Exact translations by one pooled cell and a center-preserving reflection."""
from PIL import Image

VIEWS = ("pad", "flip", "shift", "opposite")
ARMS = ("mean", "full")


def offset(i, view):
    if view in ("pad", "flip"):
        return 56, 56
    assert view in ("shift", "opposite")
    j = (i + 2 * (view == "opposite")) % 4
    return 112 * int(j in (1, 2)), 112 * int(j in (2, 3))


def frames(im, i):
    obj = im.resize((280, 280), Image.Resampling.BICUBIC)
    for view in VIEWS:
        frame = Image.new("RGB", (392, 392), (128,) * 3)
        frame.paste(obj, offset(i, view))
        if view == "flip":
            frame = frame.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
        yield view, frame


def inverse(box, i, view):
    if box is None or view == "original":
        return box
    x, y = offset(i, view)
    a, b, c, d = (round(v * 392) for v in box)
    if view == "flip":
        a, c = 392 - c, 392 - a
    return (a-x)/280, (b-y)/280, (c-x)/280, (d-y)/280
