from math import isclose, sqrt
from PIL import Image
from framecheck.frames import frames, inverse, offset, VIEWS
from framecheck.risk import BAD, CENTER, hit, quarter, risk, within
from pointqa.boxrules import center


def test_pixels():
    base = Image.new("RGB", (280,280), (75,4,0))
    base.putpixel((20,30), (0,3,255))
    for i in range(4):
        pics = dict(frames(base, i))
        assert pics["flip"].tobytes() == pics["pad"].transpose(Image.Transpose.FLIP_LEFT_RIGHT).tobytes()
        for v in VIEWS:
            x, y = offset(i, v)
            a, b, c, d = x+20, y+30, x+40, y+80
            assert pics[v].getpixel((391-a if v=="flip" else a, b)) == (0,3,255)
            if v == "flip":
                a, c = 392-c, 392-a
            box = inverse(tuple(k/392 for k in (a,b,c,d)), i,v)
            assert box == (20/280,30/280,40/280,80/280)
        assert all(x+y==112 for x,y in zip(offset(i,"shift"),offset(i,"opposite")))


def test_center():
    fixed = tuple(v/392 for v in (180,180,212,212))
    for v in VIEWS:
        p = center(inverse(fixed, 2, v))
        assert isclose(risk(CENTER,[p]), 0 if v in ("pad","flip") else sqrt(2)*.2)
    assert risk(None,[]) == risk(CENTER,[None,CENTER]) == BAD
    assert hit(CENTER,[(0,0,.5,1)]) == hit(None,[(0,0,1,1)]) == 0
    assert hit(CENTER,[(.5,0,1,1)]) == 1
    assert hit((-.1,.3),[(0,0,1,1)]) == 0


def test_route():
    assert quarter(range(8), [1,1,2,1,1,1,1,1]) == [2,0]
    assert within([dict(source=s) for s in "aabb"], [0,1,4,4], [0,1,1,0]) == .75




def test_motion():
    from framecheck.controls import motion
    for canvas, projection in ((True,0),(False,1)):
        groups = []
        for i in range(4):
            row = {"center":0}
            for view in ("shift","opposite"):
                p = center(inverse(tuple(v/392 for v in (180,180,212,212)),i,view)) if canvas else CENTER
                for arm in ("mean","full"):
                    row[arm,view] = dict(point=p,hit=0)
            groups.append(row)
        for a in motion(groups):
            assert isclose(a["mean_projection"], projection, abs_tol=1e-12)
            assert a["n"] == 4 and a["both"] == 0
            assert a["near_center"] == (0 if canvas else 4)


if __name__ == "__main__":
    test_pixels()
    test_center()
    test_route()
    test_motion()
