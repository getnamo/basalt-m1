"""Checks for the offline routing planner. Run from the server directory with unittest."""

import itertools
import json
import unittest
from pathlib import Path

from perf.route_budget import search, weighted


class RouteBudgetTests(unittest.TestCase):
    def test_search_matches_enumeration(self):
        curves = [
            [[1, 10, 6], [2, 6, 4], [3, 4, 3], [4, 2, 1], [5, 0, 0]],
            [[1, 8, 7], [2, 5, 2], [3, 3, 2], [4, 1, 1]],
        ]
        for slots in range(4, 10):
            expected = {}
            for (i, x), (j, y) in itertools.product([(2, 6.5), (3, 4), (5, 0)], [(2, 5.25), (3, 3)]):
                if i + j == slots:
                    k = int(i == 5)
                    result = (x + y, [i, j])
                    expected[k] = min(expected.get(k, result), result)
            self.assertEqual(search(curves, slots, full=5, batch_cost=0), expected)
        with self.assertRaises(ValueError):
            search(curves[::-1], 6, full=5)

    def test_short_screen(self):
        data = json.loads(Path(__file__).with_name("m1_route_costs.json").read_text())
        plans = search(data["layers"], 4680)
        for count, banks in [(5, [0, 2, 14, 18, 38]), (8, [0, 1, 2, 14, 18, 22, 26, 38])]:
            rows = plans[count][1]
            self.assertEqual(sum(rows), 4680)
            self.assertEqual([i for i, n in enumerate(rows) if n == 256], banks)

    def test_weighted_comparison(self):
        profile = json.loads(Path(__file__).with_name("m1_route_costs.json").read_text())["weighted"]
        for slots in (4280, 4680, 5097):
            for banks in (4, 5, 6):
                rows = weighted(profile, slots, banks, 256)
                self.assertEqual(sum(rows), slots)
                self.assertEqual(rows.count(256), banks)
                self.assertTrue(all(64 <= n <= 180 or n == 256 for n in rows))
        with self.assertRaises(ValueError):
            weighted(profile, 1000, 4, 256)
