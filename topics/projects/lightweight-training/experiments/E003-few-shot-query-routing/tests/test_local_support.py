import unittest
from types import SimpleNamespace

import local_support as ls


class SearchTest(unittest.TestCase):
    def test_complete_matched_grid(self):
        specs={}
        for stage in ('t3','t4'):
            for which in ('A','AB'):
                name=ls.name(stage,'wide',which)
                specs[name]=dict(name=name,k=16,mode='wide',which=which,model=dict(seed=42,weights=stage))
        extra=ls.additions(specs)
        specs.update({a['name']:a for a in extra})
        p=SimpleNamespace(specs=specs)
        d=ls.contrasts(p)
        self.assertEqual(len(specs),16)
        for a,b,c,e in d['groups'].values():
            self.assertTrue({(a,b),(c,e),(a,c),(b,e)}<=set(d['pairs']))
        specs[ls.name('t4','global','ABCD')]['model']={'seed':42,'weights':'t3'}
        with self.assertRaises(RuntimeError):
            ls.contrasts(p)
