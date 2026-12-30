import unittest
from e002.inc_views_check import VARIANTS, VIEWS, question_block


class ViewKeys(unittest.TestCase):
    def setUp(self):
        self.data=[{"key":["q",k,v]} for v in VIEWS for k in VARIANTS]

    def test_worker_order_and_reverse(self):
        a=question_block(iter(self.data),"q")
        b=question_block(iter(self.data[::-1]),"q")
        self.assertEqual(a,b)
        self.assertEqual(a["shift"]["H"]["key"],["q","shift","H"])

    def test_negative(self):
        for block in (self.data[:-1],self.data[:-1]+self.data[:1]):
            with self.assertRaises(ValueError):
                question_block(iter(block),"q")
        with self.assertRaises(ValueError):
            question_block(iter(self.data),"other")
