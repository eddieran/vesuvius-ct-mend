"""Test masked support, matched scoring and independent run counts."""

import json
import sys
import unittest
from collections import Counter

import numpy as np

from prize_inkplus_data import DOCS, masked, sites
from prize_inkplus_review import order
from prize_inkplus_score import (
    GROUPS,
    METHODS,
    aggregate,
    check_seals,
    compare,
    labels,
    metrics,
    summarize,
)
from prize_inkplus_worker import axis, interrupted


def independent(label, valid, pred, scope):
    def flatten(a):
        if scope == "pixels":
            return a.reshape(-1)
        return np.concatenate(
            [
                np.lib.stride_tricks.sliding_window_view(a, 21, axis=ax)
                .all(axis=-1)
                .reshape(-1)
                for ax in [0, 1]
            ]
        )

    use = flatten(valid)
    y = flatten(label)[use]
    p = flatten(pred)[use]
    return np.bincount(y.astype(int) * 2 + p, minlength=4)[[3, 1, 2, 0]].tolist()


class Tests(unittest.TestCase):
    def test_explicit_local_build_pin(self):
        import os
        from unittest.mock import patch

        from prize_inkplus_worker import NATIVE, check_binary

        key = "CT_MEND_LOCAL_INPAINT_SHA256"
        with (
            patch.dict(os.environ, {}, clear=True),
            patch("sources.sha", return_value=NATIVE),
        ):
            self.assertEqual(check_binary(None), NATIVE)
            os.environ[key] = "a" * 64
            with self.assertRaises(ValueError):
                check_binary(None)
        with (
            patch.dict(os.environ, {}, clear=True),
            patch("sources.sha", return_value="b" * 64),
        ):
            with self.assertRaises(ValueError):
                check_binary(None)
            for value in ("", "B" * 64, "b" * 63, "b" * 65, "*"):
                os.environ[key] = value
                with self.assertRaises(ValueError):
                    check_binary(None)
            os.environ[key] = "b" * 64
            self.assertEqual(check_binary(None), "b" * 64)

    def test_cold_cache_limits(self):
        from prize_inkplus_corners import check_missing

        for n in (0, 689, 773):
            check_missing(n)
        with self.assertRaises(ValueError):
            check_missing(774)

    def test_chunk_ledger_pins(self):
        import prize_inkplus_corners as alt
        import prize_inkplus_diagonal as second
        import prize_inkplus_run as first
        from prize_inkplus_data import CHUNK_PIN, PLAN_PIN

        self.assertEqual(first.PIN, PLAN_PIN)
        self.assertEqual(second.PIN, alt.PLAN_PIN)
        self.assertEqual(first.CHUNK_PIN, CHUNK_PIN)
        self.assertEqual(second.CHUNK_PIN, alt.CHUNK_PIN)
        self.assertNotEqual(first.CHUNK_PIN, second.CHUNK_PIN)

    def test_set(self):
        rows = list(sites())
        self.assertEqual(
            Counter(r["group"] for r in rows), {**{g: 30 for g in GROUPS}, "centre": 25}
        )
        for i, r in enumerate(rows):
            for s in rows[:i]:
                self.assertGreaterEqual(
                    20 * max(abs(r[k] - s[k]) for k in ("y", "x")), 128
                )

    def test_corners(self):
        from prize_inkplus_corners import site_rows

        cases = list(site_rows())
        self.assertEqual(len(cases), 144)
        self.assertEqual(set(Counter(r["group"] for r in cases).values()), {36})
        all_sites = list(sites()) + cases
        for i, r in enumerate(all_sites):
            for s in all_sites[:i]:
                self.assertGreaterEqual(
                    20 * max(abs(r[k] - s[k]) for k in ("y", "x")), 128
                )

    def test_review_js(self):
        # Exercise both scripts on invented bytes only. No disk or browser interaction.
        import subprocess

        from prize_inkplus_review import ANSWERS, VOTE

        mock = """const assert=require('node:assert/strict');
        const el={};
        const document={getElementById(id){return el[id]??=(id==="choices"?
          {children:Array.from({length:4},()=>({classList:{toggle(){}}}))}:{})}};
        """
        voter = (
            VOTE.split("<script>")[1]
            .split("</script>")[0]
            .replace("PAIRS", 'Array.from({length:120},()=>["mock left","mock right"])')
        )
        check = """assert(el.key.hidden);
        for(let n=0;n<120;n++)cast(2);
        assert(!el.key.hidden);
        assert.equal(votes.length,120);
        el.back.onclick();assert(el.key.hidden);cast(3);
        assert.equal(votes[119],"Neither");assert(!el.key.hidden)"""
        subprocess.run(["node", "-"], input=mock + voter + check, check=True, text=True)
        keys = (
            ANSWERS.split("<script>")[1]
            .split("</script>")[0]
            .replace(
                "ANSWERS", 'Array.from({length:120},(_,i)=>({pair:["a","b"],flip:i%2}))'
            )
        )
        answer = """(async()=>{
         const file=n=>({target:{files:[{text:async()=>JSON.stringify({study,votes:Array(n).fill("A")})}]}});
         await el.load.onchange(file(119));assert(el.review.hidden);
         await el.load.onchange(file(120));assert(!el.review.hidden);
         assert(el.status.textContent.includes("CT Mend 60"));
         assert(el.status.textContent.includes("VC3D 60"));
         el.next.onclick();assert.equal(el.la.textContent,"A · VC3D")
        })()"""
        subprocess.run(["node", "-"], input=mock + keys + answer, check=True, text=True)

    def test_mask(self):
        mesh = np.ones((291, 262, 3), np.float32)
        row = next(sites())
        a = masked(mesh, row)
        self.assertEqual(int((a[..., 0] < 0).sum()), 25)
        self.assertTrue(np.all(mesh == 1))
        self.assertTrue((a[3:8, 3:8] == -1).all())

    def test_stencil(self):
        b = interrupted()
        self.assertEqual(int(b.sum()), 16000)
        self.assertTrue(b[14:114, 14:114].all())
        a = (axis() + 0.5).astype(int)
        np.testing.assert_array_equal(
            np.flatnonzero((a >= 3) & (a < 8)), np.arange(14, 114)
        )

    def test_independent(self):
        rng = np.random.default_rng(99)
        y, v, p = [rng.random((40, 50)) > 0.05 for _ in range(3)]
        for s in ("pixels", "runs21"):
            self.assertEqual(
                compare(y, v, {k: p for k in METHODS}, s)["mend"],
                independent(y, v, p, s),
            )

    def test_undefined(self):
        self.assertIsNone(metrics([0, 0, 0, 70])["f05"])
        self.assertEqual(metrics([3, 1, 1, 0])["f05"], 0.75)
        with self.assertRaises(ValueError):
            metrics([0, 0, 0, -1])

    def test_inconsistent(self):
        one = {k: [1, 0, 0, 20] for k in METHODS}
        mismatched = {**one, "vc": [0, 0, 0, 21]}
        with self.assertRaises(ValueError):
            aggregate([{"accepted": True, "pixels": mismatched, "runs21": one}])

    def test_blind(self):
        ids = order("a")
        self.assertEqual(sorted(i for i, _ in ids), list(range(120)))
        groups = list(sites())
        self.assertEqual(
            set(Counter((groups[i]["group"], k) for i, k in ids).values()), {15}
        )


def verify(diagonal):
    from prize_inkplus_score import cohort

    check_seals(diagonal)
    _, WORK, _, sites = cohort(diagonal)
    report = json.loads((DOCS / "inkplus.json").read_text())[
        "diagonal" if diagonal else "axial"
    ]
    if summarize(report["rows"], diagonal) != report["summary"]:
        raise AssertionError("Totals")
    y, v = labels()
    n = 0
    for i, (r, row) in enumerate(zip(sites(), report["rows"], strict=True)):
        if any(r[k] != row[k] for k in r):
            raise AssertionError("Site order")
        top, left = r["y"] * 20 - 50, r["x"] * 20 - 50
        b = np.s_[top : top + 100, left : left + 100]
        with (
            np.load(WORK / f"masked/{i:03}.npz") as a,
            np.load(WORK / f"control/{i:03}.npz") as c,
        ):
            for m in METHODS:
                p = (a if m != "intact" else c)[m] >= 0.5
                for scope in ("pixels", "runs21"):
                    if independent(y[b], v[b], p, scope) != row[scope][m]:
                        raise AssertionError((i, m, scope))
                    n += 1
    print("Independent confusion matrices verified", n)


if __name__ == "__main__":
    if "--archive" in sys.argv:
        verify(False)
        verify(True)
    else:
        unittest.main()
