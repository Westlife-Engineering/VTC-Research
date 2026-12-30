import unittest

from e002 import inc_bypass_stats as z


class LocalBlockTest(unittest.TestCase):
    def test_inputs(self):
        rows=[]
        pairs={"p":{"visible":{"view_id":"v"},"normal":{"view_id":"n"},
                    "support":{"R1":"a","R2":"b"}}}
        for s in z.grid.SUPPORTS:
            for m,n in z.check.ROWS.items():
                features=dict(dict.fromkeys(z.DOSE,0.),patch=2304,merger=2304,
                              blocks=18 if n==0 else 32,block_rows=n,layer_inputs=18*2304+14*n)
                for role in z.grid.audit.SIDES:
                    rows.append(dict(pair_id="p",role=role,view_id=role[0],support_view=pairs["p"]["support"][s],
                        arm=z.check.name(s,m),mode=m,support=s,
                        **{prefix+k:v for prefix in ("query_","ref_") for k,v in features.items()}))
        costs=z.costs(rows,pairs)
        self.assertEqual(len(costs),36)
        self.assertTrue(all(t["n"]==1 for t in costs))
        self.assertTrue(all(t["layer_inputs"]==49536 for t in costs if t["mode"]=="c"))
        rows[-1]["ref_h8_original_norm"]=7
        with self.assertRaises(ValueError):
            z.costs(rows,pairs)

    def test_edges(self):
        edges = list(z.grid.comparisons((*z.check.MODES,*z.grid.CONTROLS),z.CONTRASTS))
        self.assertEqual(len(edges),len(set(edges)))
        for edge in z.CONTRASTS:
            self.assertIn(edge,edges)
        for k in z.check.MODES[1:]:
            self.assertIn((k,"a"),edges)
