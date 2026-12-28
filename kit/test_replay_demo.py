"""Synthetic plan selection, before any CT is read."""

import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import replay_demo as tool


class Profile(unittest.TestCase):
    def setUp(self):
        jobs = [
            {"id": i, "nodes": 2, "gf_sha256": "a", "proposal_sha256": "b"}
            for i in range(1, 6)
        ]
        self.plan = [{"name": "test", "sites": jobs}]
        self.record = {
            "platforms": {
                name: {
                    "sites": {
                        f"test-{i:02}": {"n": 2, "max_vox": 0.00001, "sha256": tag}
                        for i in range(1, 6)
                    }
                }
                for name, tag in (
                    ("mac-arm64", "a"),
                    ("linux-arm64", "l"),
                    ("linux-amd64", "x"),
                )
            }
        }

    def test_selection(self):
        plan = tool.plan_for(self.record, self.plan, "linux-amd64")
        self.assertTrue(
            all(
                r["proposal_sha256"] == "b" and r["gf_sha256"] == "x"
                for r in plan[0]["sites"]
            )
        )

    def test_unknown(self):
        with self.assertRaises(ValueError):
            tool.plan_for(self.record, self.plan, "other")

    def test_threshold(self):
        self.record["platforms"]["linux-arm64"]["sites"]["test-01"]["max_vox"] = 0.006
        with self.assertRaises(ValueError):
            tool.plan_for(self.record, self.plan, "linux-arm64")

    def test_missing(self):
        self.plan[0]["sites"].pop()
        with self.assertRaises(ValueError):
            tool.plan_for(self.record, self.plan, "linux-amd64")

    def test_corrupted(self):
        with tempfile.TemporaryDirectory() as tmp:
            f = Path(tmp) / "t"
            f.write_text(json.dumps(self.record))
            with self.assertRaises(ValueError):
                tool.checked_json(f, tool.PIN)

    def test_existing(self):
        with self.assertRaises(ValueError):
            tool.run("tiny", Path(__file__))


if __name__ == "__main__":
    unittest.main()
