"""Offline regressions for the controller's authority over a paid instance."""

import contextlib
import io
import json
import os
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import call, patch

from lab import supervisor


class ControllerTests(unittest.TestCase):
    def setUp(self):
        workdir = self.enterContext(tempfile.TemporaryDirectory())
        self.enterContext(contextlib.chdir(workdir))
        self.enterContext(contextlib.redirect_stdout(io.StringIO()))
        self.enterContext(patch.dict(os.environ, HF_TOKEN="fake", SWANLAB_API_KEY="fake"))
        self.vast = self.enterContext(patch.object(supervisor, "vast"))
        self.connect = self.enterContext(patch.object(supervisor, "connect"))
        self.enterContext(patch.object(supervisor, "Relay"))
        self.clock = self.enterContext(patch.object(supervisor, "time"))
        self.clock.time.return_value = 1000
        self.row = {
            "id": 42,
            "machine_id": 7,
            "label": "test",
            "start_date": 999,
            "dph_total": 1,
            "actual_status": "running",
            "intended_status": "running",
            "ssh_host": "test",
            "ssh_port": 22,
        }
        self.limits = {
            "budget_usd": 5,
            "transfer_reserve_usd": 1,
            "max_minutes": 60,
            "boot_minutes": 10,
            "wait_minutes": 12,
        }

    def supervise(self):
        cfg = {
            "limits": self.limits,
            "swanlab": {},
            "environment": {"python": "auto"},
            "storage": {"repo": "test"},
        }
        supervisor.supervise(cfg, "test", 42, {"code": "test"}, b"")

    def last(self):
        return json.loads(Path(".lab/test.jsonl").read_text(encoding="utf-8").splitlines()[-1])

    def test_ambiguous_poll_never_mutates_instance(self):
        proc = self.connect.return_value
        proc.poll.return_value = proc.returncode = None
        for failure in (
            json.dumps({**self.row, "actual_status": "missing"}),
            '{"instances":null}',
            "invalid JSON",
            '{"id":43}',
            TimeoutError(),
            KeyboardInterrupt(),
        ):
            with self.subTest(failure=failure):
                proc.wait.side_effect = [subprocess.TimeoutExpired("ssh", 15), 0]
                self.vast.reset_mock()
                self.vast.side_effect = [json.dumps(self.row), failure]
                with self.assertRaises((RuntimeError, ValueError, TimeoutError, KeyboardInterrupt)):
                    self.supervise()
                self.assertEqual(self.vast.call_args_list, [call("show", "instance", "42")] * 2)
                self.assertEqual(self.last()["event"], "interrupted")
                self.assertTrue(self.last()["needs_review"])

    def test_worker_success_error_and_busy_lock_leave_instance_for_review(self):
        self.vast.return_value = json.dumps(self.row)
        for code in (0, 1, 75):
            with self.subTest(code=code):
                self.vast.reset_mock()
                self.connect.return_value.returncode = code
                if code:
                    with self.assertRaises(RuntimeError):
                        self.supervise()
                    self.assertEqual(self.last()["exit_code"], code)
                else:
                    self.supervise()
                    self.assertEqual(self.last()["event"], "completed")
                self.assertTrue(self.last()["needs_review"])
                self.vast.assert_called_once_with("show", "instance", "42")

    def test_only_confirmed_limits_stop_and_preserve_disk(self):
        stopped = {**self.row, "actual_status": "exited", "intended_status": "stopped"}
        for reason in ("rent", "duration"):
            with self.subTest(reason=reason):
                self.limits["budget_usd"] = 1.0001 if reason == "rent" else 5
                self.limits["max_minutes"] = 60 if reason == "rent" else 0.01
                self.vast.reset_mock()
                self.vast.side_effect = [json.dumps(self.row)] * 2 + ["", json.dumps(stopped)]
                with self.assertRaises(TimeoutError):
                    self.supervise()
                show = call("show", "instance", "42")
                self.assertEqual(
                    self.vast.call_args_list, [show, show, call("stop", "instance", "42"), show]
                )
                self.assertEqual(self.last()["event"], "stopped")
                self.assertEqual(self.last()["reason"], reason)
                self.connect.assert_not_called()

    def test_changed_identity_at_limit_requires_review(self):
        self.limits["max_minutes"] = 0.01
        self.vast.side_effect = [json.dumps(self.row), json.dumps({**self.row, "label": "other"})]
        with self.assertRaises(RuntimeError):
            self.supervise()
        self.assertEqual(self.last()["event"], "stop_unconfirmed")
        self.assertEqual(self.vast.call_args_list, [call("show", "instance", "42")] * 2)

    def test_lost_stop_confirmation_never_escalates(self):
        self.limits["max_minutes"] = 0.01
        self.vast.side_effect = [json.dumps(self.row)] * 2 + [
            "",
            '{"instances":null}',
            TimeoutError(),
        ]
        with self.assertRaises(TimeoutError):
            self.supervise()
        show = call("show", "instance", "42")
        self.assertEqual(
            self.vast.call_args_list, [show, show, call("stop", "instance", "42"), show, show]
        )
        self.assertEqual(self.last()["event"], "stop_unconfirmed")
        self.assertTrue(self.last()["needs_review"])

    def test_boot_timeout_is_not_a_budget_limit(self):
        def advance(seconds):
            self.clock.time.return_value += seconds

        self.clock.sleep.side_effect = advance
        self.limits["boot_minutes"] = 0.2
        self.vast.return_value = json.dumps({**self.row, "actual_status": "loading"})
        with self.assertRaisesRegex(TimeoutError, "booting"):
            self.supervise()
        self.assertEqual(self.last()["event"], "interrupted")
        self.assertEqual(self.vast.call_args_list, [call("show", "instance", "42")] * 2)
