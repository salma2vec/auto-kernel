import json
from pathlib import Path
import shutil
import tempfile
import unittest
from auto_kernel.replay_panel import replay_panel


class ReplayPanelTests(unittest.TestCase):
    source = Path(__file__).resolve().parents[1] / "experiments" / "sequential-reference"

    def test_both_retained_collections_replay(self):
        for name in ("sequential-reference", "sequential-repeat"):
            checked = replay_panel(self.source.parent / name)
            self.assertTrue(checked["valid"], checked)
            self.assertEqual(checked["trials"], 18)

    def test_summary_tamper_and_control_omission_fail(self):
        with tempfile.TemporaryDirectory() as tmp:
            destination = Path(tmp) / "panel"
            shutil.copytree(self.source, destination)
            path = destination / "summary.json"
            report = json.loads(path.read_text())
            report["counts"]["promotions"] += 1
            path.write_text(json.dumps(report))
            self.assertFalse(replay_panel(destination)["valid"])
            shutil.copyfile(self.source / "summary.json", path)
            (destination / "rms_norm-31-slowdown.json").unlink()
            self.assertFalse(replay_panel(destination)["valid"])

    def test_duplicate_json_keys_fail(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "summary.json"
            path.write_text('{"schema_version": 1, "schema_version": 2}')
            self.assertIn("duplicate", replay_panel(tmp)["reason"])
