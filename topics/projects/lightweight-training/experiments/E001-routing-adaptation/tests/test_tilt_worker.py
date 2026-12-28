"""DScale10. The worker must reject mislabeled jobs before opening panels or loading weights."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from lt import worker


class PrecheckReached(Exception):
    pass


class TiltEntry(unittest.TestCase):
    def routed(self,action,field,manifest,module):
        with TemporaryDirectory() as d:
            for marker in (False,True):
                c=dict(action=action,label="DScale10-synthetic",manifests={manifest:"synthetic"},seed=42)
                if marker:
                    c[field]=True
                (Path(d)/"config.json").write_text(json.dumps(c))
                with patch("sys.argv",["worker",d]), patch.object(worker,"seed_all"), \
                     patch.object(worker,"disk"),patch("torch.use_deterministic_algorithms"), \
                     patch("lt."+module+".precheck",side_effect=PrecheckReached) as entered:
                    with self.assertRaises(PrecheckReached):
                        worker.main()
                    entered.assert_called_once_with(c)

    def test_train_before_generic_scale(self):
        self.routed("train","tilt_train","scale_new_2304.jsonl","tilt_train")

    def test_eval_before_generic_fit(self):
        self.routed("eval","tilt_probe","a6_recheck.jsonl","tilt_probe")

