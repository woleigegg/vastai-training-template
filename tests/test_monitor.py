"""Hardware series should render on the default axis without extra metrics."""

import os
import sys
import unittest
from contextlib import nullcontext
from unittest.mock import Mock, call, patch

from lab import monitor


class HardwareChartTests(unittest.TestCase):
    def test_default_axis_and_repeated_clock_tick(self):
        tracker = Mock()
        stats = Mock()
        stats.net_io_counters.side_effect = [
            Mock(bytes_recv=n * monitor.MIB, bytes_sent=0) for n in (0, 1, 4)
        ]
        stats.disk_usage.return_value.free = 2**30
        stats.Process.return_value.memory_info.return_value.rss = 1024
        stats.virtual_memory.return_value = Mock(percent=50, total=4 * 2**30)
        stop = Mock()
        stop.wait.side_effect = [False, False, True]
        with (
            patch.dict(os.environ, LAB_MACHINE_ID="42"),
            patch.dict(sys.modules, psutil=stats),
            patch.object(monitor.time, "monotonic", side_effect=[10.0, 10.0, 12.0]),
            patch.object(monitor, "_gpu_readers", return_value=nullcontext((None, []))),
        ):
            monitor._collect(tracker, Mock(progress_step=100), 5, stop)
        self.assertEqual(
            tracker.define_metric.call_args_list,
            [
                call("hardware/*", section_name="Hardware"),
                call("hardware_M42/*", section_name="Hardware M42"),
            ],
        )
        first, second = tracker.log.call_args_list
        frame = first.args[0]
        self.assertEqual(frame["hardware/train_step"], 100)
        self.assertNotIn("hardware/download_mib_s", frame)
        self.assertEqual(second.args[0]["hardware/download_mib_s"], 2.0)
        self.assertEqual(frame["hardware_M42/ram_capacity_mib"], 4096)
