import json
import os
import tempfile
import unittest
from contextlib import chdir
from pathlib import Path
from unittest.mock import patch

import preview as p

A, B, C = "1" * 40, "2" * 40, "3" * 40


def ids(state):
    return [v["sha"] for v in state["versions"]]


class Policy(unittest.TestCase):
    def test_rollback_and_restore(self):
        state = p.change(p.initial_state(), "deploy", A)
        other = p.change(state, "preview", B)
        self.assertEqual(other["current"], A)
        self.assertEqual(p.resolve("deploy", B[:12], C, other), B)
        back = p.change(other, "deploy", p.BASELINE)
        self.assertEqual(back["current"], p.BASELINE)
        self.assertTrue(back["versions"][0]["pinned"])
        restored = p.change(back, "restore", p.resolve("restore", B, C, back))
        self.assertEqual(restored["current"], C)
        self.assertIn(A, ids(restored))

    def test_prune_keeps_pins_and_current_outside_quota(self):
        state = p.change(p.initial_state(), "deploy", A)
        state = p.change(state, "preview", B, protect=True, label="v1")
        for i in range(11):
            state = p.change(state, "preview", f"{i:012x}" + "c" * 28)
        self.assertEqual(len(ids(state)), 5 + 3)
        self.assertIn(A, ids(state))
        self.assertIn(B, ids(state))
        self.assertNotIn("0" * 12 + "c" * 28, ids(state))
        kept = p.change(state, "cleanup", A)
        self.assertEqual(set(ids(kept)), {A, B, p.BASELINE})
        self.assertEqual(kept, p.change(kept, "cleanup", A))
        unpinned = p.change(kept, "unpin", B)
        self.assertIn(B, ids(unpinned))
        self.assertNotIn(B, ids(p.change(unpinned, "cleanup", A)))

    def test_delete_guards_and_invalid_inputs(self):
        state = p.change(p.initial_state(), "deploy", A)
        state = p.change(state, "pin", B)
        for sha in (A, B, p.BASELINE, C, "../file"):
            with self.assertRaises(ValueError):
                p.change(state, "delete", sha)
        self.assertNotIn(B, ids(p.change(p.change(state, "unpin", B), "delete", B)))
        for value in ("", "latest", "HEAD", "0" * 6, "a" * 41, "$(echo bad)", "a" * 7 + "\nxyz"):
            with self.assertRaises(ValueError):
                p.resolve("delete", value, A, state)
        with self.assertRaises(ValueError):
            p.change(state, "preview", A[:12] + "f" * 28)
        with self.assertRaises(ValueError):
            p.change(state, "cleanup", A, protect=True)

    def test_build_plan_and_archive(self):
        with (
            tempfile.TemporaryDirectory() as work,
            chdir(work),
            patch.dict(
                os.environ,
                OPERATION="deploy",
                TARGET="latest",
                RESOLVED=A,
                PREVIOUS="new",
                GITHUB_OUTPUT="out",
                PROTECT="true",
                REBUILD="false",
                LABEL="<new>",
            ),
        ):
            with patch.object(p, "run", side_effect=["", A]):
                p.plan()
            self.assertIn(f"builds={A} {p.BASELINE}", Path("out").read_text())
            for sha in (A, p.BASELINE):
                for lang in ("en", "zh"):
                    src = Path("staged", sha, lang)
                    src.mkdir(parents=True)
                    (src / "index.html").write_text(lang + sha)
            Path("archive").mkdir()  # Stand in for the mocked git init.
            with patch.object(p, "run"):
                p.assemble()
            site = Path("site")
            self.assertEqual((site / "index.html").read_text(), "en" + A)
            self.assertEqual((site / "zh/index.html").read_text(), "zh" + A)
            for sha in (A, p.BASELINE):
                self.assertEqual((site / sha[:12] / "index.html").read_text(), "en" + sha)
                self.assertEqual((site / "zh" / sha[:12] / "index.html").read_text(), "zh" + sha)
            markup = (site / "versions/index.html").read_text(encoding="utf-8")
            self.assertIn("&lt;new&gt;", markup)
            self.assertNotIn("<new>", markup)
            state = (site / "versions/versions.json").read_text(encoding="utf-8")
            self.assertEqual(json.loads(state)["current"], A)
            Path("out").write_text("")
            with patch.object(p, "run", side_effect=[C, state, A]):
                p.plan()
            self.assertEqual(Path("out").read_text().splitlines()[-1], "builds=")
            os.environ["REBUILD"] = "true"
            with patch.object(p, "run", side_effect=[C, state, A]):
                p.plan()
            self.assertEqual(Path("out").read_text().splitlines()[-1], f"builds={A}")


if __name__ == "__main__":
    unittest.main()
