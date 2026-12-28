"""Checkpoint retention under partial writes and failed Hub commits."""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock

from lab.runtime import Run
from lab.storage import Store


class StorageTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.cfg = {"params": {}, "storage": {"local_minutes": 5, "hub_minutes": 30}}
        self.plan = {"session": "session", "code": "old", "steps": [1, 2]}
        self.store = Mock(run_id="test")
        self.store.read.return_value = ("head", self.plan)
        self.cache = self.root / "session"
        for step in self.plan["steps"]:
            snapshot = self.cache / str(step)
            snapshot.mkdir(parents=True)
            (snapshot / "state.pt").write_bytes(b"saved")

    def test_failed_first_sync_after_restart_preserves_previous_snapshots(self):
        run = Run(self.cfg, self.store, self.plan, self.root, None)
        run.prepare_inputs()
        self.store.publish.side_effect = TimeoutError()
        with self.assertRaises(TimeoutError):
            run.save_checkpoint(self.cache / "2", step=3)
        self.assertEqual(sorted(p.name for p in self.cache.iterdir()), ["1", "2", "3"])
        self.store.publish.side_effect = None
        self.store.publish.return_value = {**self.plan, "steps": [2, 3]}
        run.flush()
        self.assertEqual(sorted(p.name for p in self.cache.iterdir()), ["2", "3"])

    def test_stale_plan_or_empty_local_snapshot_blocks_resume(self):
        for change in ({"code": "different"}, {"steps": [1]}):
            self.store.read.return_value = ("head", {**self.plan, **change})
            with self.assertRaises(RuntimeError):
                Run(self.cfg, self.store, self.plan, self.root, None)
        self.store.read.return_value = ("head", self.plan)
        (self.cache / "3").mkdir()
        with self.assertRaises(ValueError):
            Run(self.cfg, self.store, self.plan, self.root, None)
        self.store.publish.assert_not_called()

    def test_partial_weight_publish_cannot_remove_other_weights(self):
        state = {**self.plan, "weights": ["best.pt", "final.pt", "report.json"]}
        self.store.root = "runs/test"
        self.store.read.return_value = ("head", state)
        weights = self.root / "weights"
        weights.mkdir()
        (weights / "report.json").write_text("{}")
        with self.assertRaises(ValueError):
            Store.publish(self.store, state, weights)
        self.store.api.create_commit.assert_not_called()
