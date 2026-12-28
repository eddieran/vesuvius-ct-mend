"""Offline synthetic cache tests. Run python3.11 -I -B -S test_prepare_demo.py."""

import hashlib
import io
import json
import runpy
import sys
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import prepare_demo as demo


def sha(data):
    return hashlib.sha256(data).hexdigest()


def put(path, data):
    path.parent.mkdir(exist_ok=True, parents=True)
    path.write_bytes(data)


class PrepareTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        base = Path(folder.name).resolve()
        self.root, self.src = base / "package", base / "source"
        self.dest = self.root / demo.GRID / "outputs"
        self.key = "cache/PHerc0814/header"
        self.other = "cache/PHerc1447/block"
        self.ref = demo.REF + "geometry.py"
        self.data = {
            self.key: b"header",
            self.other: b"block",
            self.ref: b"raise AssertionError",
        }
        self.locks = {}
        for group, keys in (("tiny", [self.key]), ("paired", [self.key, self.other])):
            self.lock(group, [k.removeprefix("cache/") for k in keys])
        self.lock("elastic", ["PHerc0814/header", "PHerc0814/extra"])
        put(self.root / "plan.json", b"{}")
        self.enterContext(patch.object(demo, "LOCKS", self.locks))
        self.enterContext(
            patch.object(
                demo,
                "PLANS",
                {
                    "tiny": [],
                    "paired": [],
                    "elastic": [("plan.json", sha(b"{}"))],
                },
            )
        )
        self.enterContext(
            patch.object(demo, "REFERENCE", {"geometry.py": sha(self.data[self.ref])})
        )
        self.enterContext(patch.object(demo, "ROOT", self.root))
        self.https = self.enterContext(
            patch.object(
                demo.http.client,
                "HTTPSConnection",
                side_effect=AssertionError("Unexpected network"),
            )
        )

    def lock(self, group, names):
        raw = "".join(
            f"{sha(self.data.get('cache/' + name, b'x'))}  {name}\n" for name in names
        ).encode()
        put(self.root / group, raw)
        self.locks[group] = [(group, len(names), sha(raw))]

    def test_read_only_default_and_group_counts(self):
        text = io.StringIO()
        with patch.object(sys, "argv", ["prepare_demo.py"]), redirect_stdout(text):
            self.assertEqual(demo.main(), 1)
        report = json.loads(text.getvalue())
        self.assertEqual(report["unique"]["missing"], 3)
        self.assertEqual(report["groups"]["tiny"]["total"], 1)
        self.assertEqual(report["groups"]["paired"]["total"], 3)
        self.assertNotIn("elastic", report["groups"])
        self.assertEqual(len(report["issues"]), 3)
        self.assertFalse(self.dest.exists())

    def test_elastic_only_then_bundle_reuses_shared_files(self):
        for key, data in self.data.items():
            put(self.src / key, data)
        put(self.src / "cache/PHerc0814/extra", b"x")
        for group, total, copied in (
            ("elastic", 2, 2),
            ("bundle", 4, 2),
            ("all", 3, 0),
        ):
            text = io.StringIO()
            args = ["prepare_demo.py", group, "--from-cache", str(self.src)]
            with patch.object(sys, "argv", args), redirect_stdout(text):
                self.assertEqual(demo.main(), 0)
            report = json.loads(text.getvalue())
            self.assertEqual(report["unique"]["verified"], total)
            self.assertEqual(report["copied"], copied)
            self.assertEqual("elastic" in report["groups"], group != "all")

    def test_elastic_plan_tamper_isolated_from_default(self):
        put(self.root / "plan.json", b"changed")
        self.assertEqual(demo.prepare(self.root)["unique"]["total"], 3)
        for group in ("elastic", "bundle"):
            with self.assertRaises(ValueError):
                demo.prepare(self.root, group, fetch=True)
        self.assertFalse(self.dest.exists())

    def test_launcher_from_child_but_no_parent_traversal_in_source(self):
        child = self.root / "ct-mend-surfaces"
        child.mkdir()
        put(self.root / "prepare_demo.py", Path(demo.__file__).read_bytes())
        script = runpy.run_path(str(child / ".." / "prepare_demo.py"))
        self.assertEqual(script["ROOT"], child)
        self.assertEqual(demo.safe(script["ROOT"]), child)
        put(self.src / self.key, b"header")
        with self.assertRaises(ValueError):
            demo.prepare(self.root, "tiny", self.src / "cache" / "..")
        self.assertFalse(self.dest.exists())

    def test_copy_resume_and_no_execution(self):
        put(self.src / self.key, self.data[self.key])
        put(self.src / self.ref, b"bad")
        report = demo.prepare(self.root, from_cache=self.src)
        self.assertEqual(report["copied"], 1)
        self.assertTrue(demo.prepare(self.root, "tiny")["ready"])
        self.assertFalse((self.dest / self.ref).exists())
        for key in (self.other, self.ref):
            put(self.src / key, self.data[key])
        report = demo.prepare(self.root, from_cache=self.src)
        self.assertEqual(report["copied"], 2)
        self.assertTrue(report["ready"])
        self.assertEqual(
            demo.prepare(self.root, from_cache=self.src, fetch=True)["copied"], 0
        )
        for key, data in self.data.items():
            self.assertEqual((self.dest / key).read_bytes(), data)
            self.assertFalse((self.dest / key).samefile(self.src / key))

    def test_never_replace_existing_damage(self):
        put(self.src / self.key, b"header")
        put(self.dest / self.key, b"corrupt")
        report = demo.prepare(self.root, "tiny", self.src, True)
        self.assertEqual(report["unique"]["damaged"], 1)
        self.assertEqual((self.dest / self.key).read_bytes(), b"corrupt")

    def test_fetch_only_absent_and_resume_on_interruption(self):
        put(self.src / self.key, self.data[self.key])
        with patch.object(
            demo, "download", side_effect=[OSError("paused"), b"wrong"]
        ) as get:
            report = demo.prepare(self.root, "paired", self.src, True)
            self.assertEqual(get.call_count, 2)
            self.assertEqual(report["unique"]["missing"], 2)
        self.assertFalse((self.dest / self.ref).exists())
        with patch.object(demo, "download", side_effect=self.data.__getitem__):
            self.assertEqual(demo.prepare(self.root, fetch=True)["fetched"], 2)
        self.assertTrue(demo.prepare(self.root)["ready"])

    def test_manifest_tamper_and_unsafe_names(self):
        put(self.root / "tiny", b"")
        with self.assertRaises(ValueError):
            demo.prepare(self.root, "tiny", fetch=True)
        for key in (
            "../outside",
            "PHerc0814/../x",
            "PHerc0814//x",
            "PHerc0814/x?q",
            "/absolute",
        ):
            with self.subTest(key=key), self.assertRaises(ValueError):
                self.lock("tiny", [key])
                demo.prepare(self.root, "tiny", fetch=True)
        self.assertFalse(self.dest.exists())

    def test_reject_symlinked_parents_and_dangling_file(self):
        put(self.src / self.key, self.data[self.key])
        alias = self.src.parent / "alias"
        alias.symlink_to(self.src, target_is_directory=True)
        with self.assertRaises(ValueError):
            demo.prepare(self.root, "tiny", alias)
        self.dest.mkdir(parents=True)
        (self.dest / "cache").symlink_to(self.src / "cache", target_is_directory=True)
        with self.assertRaises(ValueError):
            demo.prepare(self.root, "tiny", self.src)
        (self.dest / "cache").unlink()
        path = self.dest / self.key
        path.parent.mkdir(parents=True)
        path.symlink_to(self.src / "nowhere")
        with self.assertRaises(ValueError):
            demo.prepare(self.root, "tiny", self.src)
        self.assertFalse((self.src / "nowhere").exists())

    def test_no_clobber_if_destination_appears_and_no_temporary_left(self):
        path = self.dest / self.key
        put(path, b"other writer")
        with self.assertRaises(FileExistsError):
            demo.install(path, self.key, sha(b"x"), b"x")
        self.assertEqual(list(path.parent.iterdir()), [path])
        self.assertEqual(path.read_bytes(), b"other writer")

    def test_explicit_fetch_flag_required(self):
        with (
            patch.object(sys, "argv", ["prepare_demo.py", "--fet"]),
            redirect_stderr(io.StringIO()),self.assertRaises(SystemExit) as exc
        ):
            demo.main()
        self.assertEqual(exc.exception.code, 2)


if __name__ == "__main__":
    unittest.main()
