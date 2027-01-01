"""CPU checks of warmup row identity, reference order, and frozen input drift."""
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch
import json

import warm_refs as warm


def ref(index):
    digest = sha256(str(index).encode()).hexdigest()
    return (f"zip://normal.zip!{index}.jpg#{digest}", f"view-{index}", digest)


class WarmReferencesTests(TestCase):
    def setUp(self):
        self.rows = [
            {"group_id": f"workpiece-{i}", "view_id": f"query-{i}", "refs": [ref(0), ref(1)],
             "support_view_ids": ["view-0"], "questions": {"vis": {"prompt": f"Inspect {i}."}}}
            for i in range(warm.WARM_COUNT)
        ]
        self.targets = json.loads(json.dumps([r | {"refs": [*r["refs"], ref(2), ref(3)]}
                                               for r in self.rows]))

    def test_append_only_preserves_llm_association_and_order(self):
        extended = warm.apply(self.rows, self.targets)
        for before, after in zip(self.rows, extended, strict=True):
            self.assertEqual(before, after | {"refs": after["refs"][:2]})
            self.assertEqual(after["refs"][2:], [ref(2), ref(3)])
            self.assertEqual(len(before["refs"]), 2)

    def test_rejects_query_order_reference_and_duplicate_drift(self):
        with self.assertRaisesRegex(ValueError, "row or order"):
            warm.apply(self.rows[::-1], self.targets)
        changed = self.rows.copy()
        changed[0] = changed[0] | {"refs": [ref(1), ref(0)]}
        with self.assertRaisesRegex(ValueError, "four-reference identity"):
            warm.apply(changed, self.targets)
        self.targets[0]["refs"][3] = self.targets[0]["refs"][2]
        with self.assertRaisesRegex(ValueError, "four-reference identity"):
            warm.apply(self.rows, self.targets)

    def test_rejects_manifest_and_lock_digest_drift(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            manifest = root / "manifests" / warm.MANIFEST
            lock = root / "data-prep" / warm.LOCK
            manifest.parent.mkdir()
            lock.parent.mkdir()
            raw = b"".join(json.dumps(row).encode() + b"\n" for row in self.targets)
            manifest.write_bytes(raw)
            lock_raw = json.dumps({"manifest_sha256": sha256(raw).hexdigest()}).encode()
            lock.write_bytes(lock_raw)
            with patch.object(warm, "LOCK_SHA256", sha256(lock_raw).hexdigest()):
                self.assertEqual(warm.extend(self.rows, root=root), warm.apply(self.rows, self.targets))
                manifest.write_bytes(raw + b"\n")
                with self.assertRaisesRegex(ValueError, "warmup manifest"):
                    warm.extend(self.rows, root=root)
                lock.write_bytes(lock_raw + b"\n")
                with self.assertRaisesRegex(ValueError, "warmup lock"):
                    warm.extend(self.rows, root=root)
