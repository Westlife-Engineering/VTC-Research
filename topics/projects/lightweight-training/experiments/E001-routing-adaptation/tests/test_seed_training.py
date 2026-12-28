"""CPU checks of the A9 audit gates, including historical replay."""
from copy import deepcopy
import unittest

from lt import seed_training as s


def config(job):
    panel = job["panels"][0]
    return dict(job, model_revision=s.ft.REVISION, dataset_revision=s.ft.REAL, env_hash=s.ft.ENV,
                precision="BF16 host / FP32 adapter", attention="sdpa", start=0, stop=None,
                stride=1, side=448, taps=[16], slots=[0], ref_k=[16],
                manifests={str(s.ROOT/"manifests"/(panel+".jsonl")):s.ft.LOCKS[panel]},
                commit="abc", source_dir="src", source_hash="def", timeout_seconds=1740, soft_limit=1580)


def reports():
    r = {}
    for a in s.NETS:
        for seed in s.SEEDS:
            p = a+str(seed)
            for mode in (*s.MODES,"warm") if seed == 42 else s.MODES:
                name = "A1-"+a if mode == "warm" else s.owner(a,mode,seed)
                r[name] = dict(arch=a, mode=mode, seed=seed, prefix_inputs="views", first_ce="ce",
                               inputs=mode, label_counts=mode, stream=mode, prefix_ce=p, prefix_updates=p,
                               updates=p+mode, saved={t:dict(weights=p+str(t), opt=t, scheduler=t)
                                                       for t in (0,24,48,*s.STEPS)})
    return r


class SeedTraining(unittest.TestCase):
    def test_roster(self):
        parents,jobs = s.roster()
        self.assertEqual((len(parents),len(jobs)),(6,12))
        for label,job in jobs.items():
            c = config(job)
            a,mode = job["arch"], label.split("-")[1]
            self.assertEqual(s.verifier().config(c,label,a,mode),(job["panels"][0],[0,*s.STEPS]))
            for bad in (dict(seed=42),dict(save_steps=[24,48,*s.STEPS]),dict(init="bad"),
                        dict(require_cache=False),dict(lr=0), dict(parents=[]),dict(resume_sha256="bad")):
                with self.assertRaises(ValueError):
                    s.validate(dict(c,**bad),job)

    def test_initialization(self):
        self.assertEqual(s.initial("m512",42),"7bbdb32f3fb790c6d3a1978c1e477c140893f524d9cf53facb28c95a998ce8ef")
        self.assertEqual(len({s.initial("m512",seed) for seed in s.SEEDS}),3)

    def test_cross_seed_and_prefix(self):
        records = reports()
        s.compare(records)
        name = "A9-repeat-t320-17"
        for field in ("first_ce","inputs","stream","label_counts","prefix_ce","prefix_updates","prefix_inputs"):
            with self.subTest(field=field), self.assertRaises(ValueError):
                s.compare(dict(records, **{name:dict(records[name],**{field:"different"})}))
        for field in ("opt","scheduler","weights"):
            bad = deepcopy(records)
            bad[name]["saved"][96][field] = "bad"
            with self.assertRaises(ValueError):
                s.compare(bad)
        records[name]["updates"] = records["A6-repeat-t320"]["updates"]
        with self.assertRaisesRegex(ValueError,"duplicate updates"):
            s.compare(records)
