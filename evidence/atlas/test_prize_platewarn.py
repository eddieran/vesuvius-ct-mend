import unittest

import numpy as np

from prize_platewarn import ridge
from prize_platewarn_check import DOC, rank, read, summary
from prize_platewarn_queue import order


class TriageTests(unittest.TestCase):
    def test_stable_order(self):
        self.assertEqual(rank([1, 1, 2, 1], 2), {0, 2})

    def test_invalid_to_review(self):
        self.assertEqual(rank([None, 1, None, 3], 1), {0, 2})
        with self.assertRaises(ValueError):
            rank([np.inf, 3], 1)

    def test_ridge_on_constant_measurements(self):
        beta, b = ridge(np.ones((7, 2)), np.ones(7) * 0.5)
        np.testing.assert_allclose(beta, 0)
        self.assertAlmostEqual(b, np.log(0.51))

    def test_review_only_locators(self):
        sites = [dict(id=i, chart="A", scroll="S", x=i, y=i) for i in (1, 2, 3)]
        scores = [
            dict(id=i, score=dict(model=v)) for i, v in enumerate([0.1, None, 0.7], 1)
        ]
        self.assertEqual([r[1] for r in order(scores, sites, 2)], [2, 3])
        with self.assertRaises(ValueError):
            list(order(scores, sites[::-1], 1))
        with self.assertRaises(ValueError):
            list(order(scores, sites, 4))

    def test_reproduce_counts_and_queue(self):
        report = read(DOC / "platewarn.json")
        labels = read(DOC / "plateplus.json")["heldout"]["rows"]
        check = summary(report["rows"], labels, report["thresholds"])
        self.assertEqual(check, report["summary"])
        loc = [
            dict(id=r["id"], scroll=r["scroll"], chart="X", x=0, y=0) for r in labels
        ]
        for n in (7, 12, 15, 30):
            queue = {r[1] for r in order(report["rows"], loc, n)}
            self.assertEqual(
                queue,
                {1 + i for i in rank([r["score"]["model"] for r in report["rows"]], n)},
            )
        with self.assertRaises(ValueError):
            summary(report["rows"][1:], labels, report["thresholds"])

    def test_one_voxel_is_not_an_excess(self):
        report = read(DOC / "platewarn.json")
        labels = [
            dict(id=i, peak=dict(plus=1, plate=1), n=9, um=1, ss=dict(plus=9))
            for i in range(1, 301)
        ]
        check = summary(report["rows"], labels, report["thresholds"])
        self.assertEqual(check["all"]["miss"], 0)


if __name__ == "__main__":
    unittest.main()
