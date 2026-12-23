"""Controller behavior at an isolated upswing, a recovery, a plateau and a sustained rise."""
from copy import deepcopy
import math
import unittest

import blocks
from valgate import cadence


def example(valid, train=None):
    epochs = list(range(1, 21)) + list(range(25, 25+5*(len(valid)-20), 5))
    train = train or [1-.01*i for i in range(epochs[-1])]
    return {h: dict(train=list(train), valid=dict(zip(epochs, valid, strict=True))) for h in blocks.HEADS}


class GateTests(unittest.TestCase):
    def test_early_noisy_turn_and_recovery(self):
        v = [1, .9, .75, .70, .8, .82, .77, .79, .74, .73, .75, .74, .72, .73, .69, .68, .69, .67, .66, .68]
        r = cadence(example(v))
        self.assertFalse(r['stop'])
        self.assertEqual(r['interval'], 5)
        self.assertEqual(r['heads']['local']['epoch'], 19)

    def test_recovering_window_even_if_old_minimum_not_beaten(self):
        v = [.5, .6, .7, .6, .55]*2 + [.9]*5 + [.7]*5
        self.assertFalse(cadence(example(v))['stop'])

    def test_stale_and_stable_plateau(self):
        r = cadence(example([.6]*20))
        self.assertTrue(r['stop'])
        self.assertEqual(r['heads']['pointwise']['epoch'], 1)
        self.assertEqual(r['heads']['local']['reason'], 'no-material-progress')

    def test_high_training_progress_cannot_override_validation(self):
        v = [.9, .8, .7, .6, .7]*2 + [.9]*5 + [1.]*5
        train = [1.]*15 + [.4]*5
        r = cadence(example(v, train))
        self.assertTrue(r['stop'])
        self.assertEqual(r['heads']['local']['reason'], 'persistent-elevation')
        self.assertEqual(r['heads']['global']['epoch'], 4)

    def test_trend_controls_measurement_frequency(self):
        v = [1-i*.01 for i in range(20)]
        fast = example(v, [1.]*15+[.90]*5)
        self.assertEqual(cadence(fast)['interval'], 10)
        self.assertEqual(cadence(fast, previous_five=True)['interval'], 5)
        fast['local']['train'][-5:] = [.99]*5
        self.assertEqual(cadence(fast)['interval'], 5)
        self.assertFalse(cadence(fast)['stop'])

    def test_single_improving_head_prevents_stopping(self):
        a = example([.6]*10+[.8]*10)
        a['global']['valid'][20] = .4
        self.assertFalse(cadence(a)['stop'])

    def test_validation_grid_is_common(self):
        a = example([.6]*21)
        self.assertTrue(cadence(a)['stop'])
        b = deepcopy(a)
        b['global']['valid'][24] = b['global']['valid'].pop(25)
        with self.assertRaisesRegex(ValueError, 'validation times'):
            cadence(b)
        a['local']['train'][-1] = math.nan
        with self.assertRaisesRegex(ValueError, 'finite'):
            cadence(a)
