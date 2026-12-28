import unittest
import numpy as np

from lt import fit_choice as fc, rate_probe as rp, schedule_choice as sc


class ScheduleGrid(unittest.TestCase):
    def test_cells(self):
        self.assertEqual(len(sc.candidates()),30)
        self.assertEqual(len([k for k in sc.candidates() if k[1]!="historic"]),22)
        for k in sc.candidates():
            if k[1]!="historic":
                self.assertEqual(rp.plan("select",*k)["panels"],["a6_select",rp.ANCHOR])
        self.assertEqual(sc.resolve("t320","tail_cosine",288),("t320","historic",288))
        self.assertEqual(sc.resolve("m512","constant",336),("m512","constant",336))
        with self.assertRaises(ValueError):
            sc.resolve("t320","warm_constant",336)

    def test_early_tie(self):
        w = fc.product_matrix([i//2 for i in range(48)],draws=40)
        data = {k:{"ce":np.full(48,.5 if k[2]!=336 else .01)} for k in sc.candidates()}
        points,decisions = sc.choose(data,w)
        cells = sc.endpoints(decisions)
        self.assertEqual(len(points),64)
        self.assertEqual(len(cells),18)
        for a in sc.NETS:
            self.assertEqual(cells[a,"winner","chosen"],(a,"historic",96))
        with self.assertRaises(ValueError):
            sc.endpoints(decisions[1:])
        data["t320","warm_cosine",192]["ce"][:] = .2
        data["t320","tail_cosine",384]["ce"][:] = .2
        _,decisions = sc.choose(data,w)
        self.assertEqual(sc.endpoints(decisions)["t320","winner","chosen"],("t320","warm_cosine",192))

    def test_product_and_interaction(self):
        w = fc.product_matrix([i//4 for i in range(96)],draws=48)
        def mock(k):
            a,m,t = k
            z = .1 if m=="tail_cosine" and a=="m512" else 0
            obs = {f:np.full(96,.6-z) for f in ("vis_ce","ce","loc_ce","type_ce","hit","brier")}
            obs.update({f:np.full(96,int(z>0)) for f in ("vis_alarm","singles","joint_strict","loc_hit","type_hit")})
            return obs
        rows = [dict(visibility=("visible","normal","invisible","visible")[i%4]) for i in range(96)]
        data = {k:mock(k) for k in sc.candidates()}
        _,decisions = sc.choose(data,w)
        out = sc.paired(data,rows,decisions,w)
        def get(a,f):
            return next(r for r in out if r["arch"]==a and r["policy"]=="end"
                        and r["contrast"]=="tail_cosine_minus_constant" and r["metric"]==f)
        for field in ("delta","lo","hi"):
            self.assertAlmostEqual(get("interaction","ce")[field],.1)
            self.assertAlmostEqual(get("m512","ce")[field],-.1)
        self.assertEqual(get("m512","joint_strict")["up"],48)

