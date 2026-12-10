import unittest
from collections import Counter

from benchmarks.vabp.control import MODES, mode_order


class ExperimentControlTests(unittest.TestCase):
    def test_balanced_order(self):
        orders = [mode_order(i) for i in range(4)]
        for order in orders:
            self.assertEqual(set(order), set(MODES))
        for position in range(4):
            self.assertEqual(
                Counter(o[position] for o in orders), Counter({mode: 1 for mode in MODES})
            )
        transitions = Counter((a, b) for o in orders for a, b in zip(o, o[1:]))
        self.assertEqual(len(transitions), 12)
        self.assertEqual(set(transitions.values()), {1})
