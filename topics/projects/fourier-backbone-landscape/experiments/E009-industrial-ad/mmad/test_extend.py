from unittest import TestCase
import copy
from extend import partition


class PartitionTest(TestCase):
    def setUp(self):
        self.row = dict(id='img', questions=[
            dict(id='img#q001', task='Object Analysis', original_task='Object Details'),
            dict(id='img#q002', task='Anomaly Detection', original_task='Anomaly Detection')])
        self.old = copy.deepcopy([dict(id='img', questions=self.row['questions'][1:])])

    def test_original_ordinal(self):
        extra = partition([self.row], self.old)
        self.assertEqual(extra[0]['questions'], self.row['questions'][:1])

    def test_drift(self):
        self.old[0]['questions'][0]['answer'] = 'D'
        with self.assertRaises(AssertionError):
            partition([self.row], self.old)

    def test_duplicate(self):
        with self.assertRaises(AssertionError):
            partition([self.row]*2, self.old*2)
