"""Exercise archived summary checks in the workspace or the extracted bundle."""

import json
import unittest
from pathlib import Path
from unittest.mock import patch

import check_ink_evidence as audit

ROOT = Path(__file__).resolve().parent


def metrics(key):
    name = "w043" if key == "w043" else "ink-bridge-" + key
    path = ROOT / "evidence" / name
    if not path.exists():
        path = (
            ROOT / "outputs" / ("qa/hold-w043" if key == "w043" else name + "/reports")
        )
    return json.loads((path / "metrics.json").read_bytes())


class Evidence(unittest.TestCase):
    def test_batches(self):
        for key in audit.LOCKS:
            audit.batch(metrics(key), key)
        audit.holdout(metrics("w043"))

    def test_counts(self):
        for k in ("tp", "f05"):
            d = metrics("139")
            d["sites"][0]["ink"]["methods"]["vc"]["supervision"][k] = -1
            with self.assertRaises(ValueError):
                audit.batch(d, "139")

    def test_no_t2_labels(self):
        d = metrics("centered")
        d["full_roi"]["methods"]["mend"]["supervision"] = {}
        with self.assertRaises(ValueError):
            audit.batch(d, "centered")

    def test_error(self):
        d = metrics("t2")
        d["sites"][2]["geometry"]["prior"]["surface_sse"] += 1
        with self.assertRaises(ValueError):
            audit.batch(d, "t2")

    def test_flips(self):
        d = metrics("139")
        d["sites"][2]["ink"]["methods"]["vc"]["vs_intact"]["flips"] += 1
        with self.assertRaises(ValueError):
            audit.batch(d, "139")

    def test_holdout(self):
        d = metrics("w043")
        d["sites"][0]["centered"]["different"] += 1
        with self.assertRaises(ValueError):
            audit.holdout(d)

    def test_bad_digest(self):
        with (
            patch.object(audit, "sums", return_value={audit.ARCHIVE: "0" * 64}),
            self.assertRaisesRegex(ValueError, "review.zip"),
        ):
            audit.verify_files(ROOT)

    def test_bad_path(self):
        with (
            patch.object(audit, "sums", return_value={"../outside": "0" * 64}),
            self.assertRaises(ValueError),
        ):
            audit.verify_files(ROOT)


if __name__ == "__main__":
    unittest.main()
