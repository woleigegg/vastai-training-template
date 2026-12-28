"""Hardware series should render on the default axis without extra metrics."""

import os
import sys
import unittest
from contextlib import nullcontext
from threading import Event
from unittest.mock import Mock, call, patch

from lab import monitor


class HardwareChartTests(unittest.TestCase):
    def test_hardware_groups_use_default_axis(self):
        tracker = Mock()
        stats = Mock()
        stats.net_io_counters.return_value = Mock(bytes_recv=0, bytes_sent=0)
        stats.disk_usage.return_value.free = 2**30
        stats.Process.return_value.memory_info.return_value.rss = 1024
        stats.virtual_memory.return_value = Mock(percent=50, total=4 * 2**30)
        stop = Event()
        stop.set()
        with (
            patch.dict(os.environ, LAB_MACHINE_ID="42"),
            patch.dict(sys.modules, psutil=stats),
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
        frame = tracker.log.call_args.args[0]
        self.assertEqual(frame["hardware/train_step"], 100)
        self.assertEqual(frame["hardware_M42/ram_capacity_mib"], 4096)
