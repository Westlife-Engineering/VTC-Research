"""Synthetic regression checks for the second matched timing cohort."""
import unittest

from stage_next_timing import design, TARGETS, PROGRAMS, FULL, P, M, CONTROLS
from timing_path_more import direct, sources
from timing_schedule import sequence, SIZES


class Structure(unittest.TestCase):
    def test_resolution_and_pairing(self):
        for n in (1,2,3):
            refs={a:{"chosen":[FULL,"resize616","resize532"][j%n]} for j,a in enumerate(TARGETS)}
            arms,pairs,facts=design(refs)
            self.assertEqual(len(arms),18+n)
            self.assertTrue(set(CONTROLS)<=set(arms))
            self.assertTrue({r["chosen"] for r in refs.values()}<=set(arms))
            self.assertTrue({(a,b) for a in arms for b in (P,M,FULL) if a!=b}<=set(pairs))
            self.assertEqual(len(pairs),len(set(pairs)))
            self.assertTrue(all({a,b}<=set(arms) and a!=b for a,b in pairs))
            for codes in facts.values():
                self.assertEqual(len(set(codes)),4)
                self.assertTrue(set(codes)<=set(arms))
            parents,runs=sources(arms)
            self.assertEqual(set(parents.values()),set(runs))
            self.assertTrue(all(a in PROGRAMS for a in TARGETS))
            self.assertEqual({direct(a) for a in TARGETS},{"U31","R39","R40","R52","R69"})
            self.assertEqual(parents[FULL],"R01")
            self.assertTrue(all(parents[a] in ("R01","V00","V02") for a in arms if a in SIZES))

    def test_reverse_with_cohort(self):
        def item(i,warm=False):
            return dict(id=str(i),role="latency_warm" if warm else "A",group_id=str(i),
                        dataset="MVTec" if i%2 else "VisA",label=i%4==0)
        rows=[item(i) for i in range(200)]
        warm=[item(-i-1,True) for i in range(10)]
        arms,_,_=design(dict.fromkeys(TARGETS,dict(chosen="resize616")))
        seq=list(sequence(arms,warm,rows,"latency_A"))
        self.assertEqual(len(seq),410)
        for a,b in zip(seq[10:210],reversed(seq[210:]),strict=True):
            self.assertEqual(a[0],0)
            self.assertEqual(b[0],1)
            self.assertEqual(a[1],b[1])
            self.assertEqual(a[2],b[2][::-1])


if __name__=="__main__":
    unittest.main()
