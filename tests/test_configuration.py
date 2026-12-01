"""Tests for TOML configuration inheritance."""

import tempfile
import unittest
from pathlib import Path

from eqe.configuration import load_toml


class LoadTomlTests(unittest.TestCase):
    """Check inheritance merging and source snapshot behavior."""

    def test_merges_multiple_levels_and_captures_independent_snapshots(self):
        """Merge nested tables while replacing values and preserving source text."""
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            base = root / "base.toml"
            middle = root / "middle.toml"
            leaf = root / "leaf.toml"
            base.write_text(
                '[settings]\nkeep = "base"\nreplace = 1\nitems = [1, 2]\nempty = [1]\n'
            )
            middle.write_text(
                'extends = "base.toml"\n[settings]\nreplace = 2.5\nitems = []\n'
            )
            leaf.write_text(
                'extends = "middle.toml"\n[settings.nested]\nvalue = true\n'
            )

            loaded = load_toml(leaf)
            self.assertEqual(
                loaded.data,
                {
                    "settings": {
                        "keep": "base",
                        "replace": 2.5,
                        "items": [],
                        "empty": [1],
                        "nested": {"value": True},
                    }
                },
            )
            self.assertEqual(
                loaded.sources, (base.resolve(), middle.resolve(), leaf.resolve())
            )
            self.assertEqual(loaded.source_text[base.resolve()], base.read_text())
            base.write_text("changed = true\n")
            self.assertIn('keep = "base"', loaded.source_text[base.resolve()])
            loaded.data["settings"]["nested"]["value"] = False
            self.assertTrue(load_toml(leaf).data["settings"]["nested"]["value"])

    def test_plain_toml_preserves_all_keys(self):
        """Return ordinary TOML data unchanged when there is no extends key."""
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "plain.toml"
            path.write_text('extends = ""\n')
            with self.assertRaises(TypeError):
                load_toml(path)
            path.write_text('ordinary = "value"\n')
            self.assertEqual(load_toml(path).data, {"ordinary": "value"})

    def test_rejects_incompatible_types_and_bool_integer_conflict(self):
        """Reject incompatible table, list, scalar, and boolean/numeric overrides."""
        cases = (
            ("x = 1", "x = true", "x"),
            ("x = {}", "x = []", "x"),
            ("x = 1", 'x = "a"', "x"),
        )
        for base_text, leaf_text, key in cases:
            with (
                self.subTest(base=base_text, leaf=leaf_text),
                tempfile.TemporaryDirectory() as directory,
            ):
                root = Path(directory)
                (root / "base.toml").write_text(base_text)
                (root / "leaf.toml").write_text(f'extends = "base.toml"\n{leaf_text}\n')
                with self.assertRaisesRegex(TypeError, key):
                    load_toml(root / "leaf.toml")

    def test_rejects_invalid_extends_and_missing_base(self):
        """Reject list, empty, absolute, and cross-directory inheritance paths."""
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            leaf = root / "leaf.toml"
            for value in (
                'extends = ["base.toml"]\n',
                'extends = ""\n',
                'extends = "../base.toml"\n',
                'extends = "/tmp/base.toml"\n',
            ):
                leaf.write_text(value)
                with (
                    self.subTest(value=value),
                    self.assertRaises((TypeError, ValueError)),
                ):
                    load_toml(leaf)
            leaf.write_text('extends = "missing.toml"\n')
            with self.assertRaisesRegex(OSError, "missing.toml") as caught:
                load_toml(leaf)
            self.assertTrue(
                any(
                    "while reading TOML source" in note
                    for note in caught.exception.__notes__
                )
            )

    def test_rejects_cycles_with_chain(self):
        """Report the source chain when inheritance loops back to a file."""
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "a.toml").write_text('extends = "b.toml"\n')
            (root / "b.toml").write_text('extends = "a.toml"\n')
            with self.assertRaisesRegex(ValueError, "a.toml.*b.toml.*a.toml"):
                load_toml(root / "a.toml")

    def test_source_text_preserves_line_endings(self):
        """Capture UTF-8 source bytes without normalizing Windows line endings."""
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "source.toml"
            original = b'value = "example"\r\n'
            path.write_bytes(original)
            loaded = load_toml(path)
            self.assertEqual(
                loaded.source_text[path.resolve()].encode("utf-8"), original
            )


if __name__ == "__main__":
    unittest.main()
