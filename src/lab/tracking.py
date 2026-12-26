"""SwanLab sessions for the worker and the SSH controller."""

import json
import os
import sys
from threading import Lock

PREFIX = b"LAB_METRIC "
READY = b"LAB_READY\n"


def start_run(cfg, run_id, plan, *, local=False):
    import swanlab

    tracking = cfg["swanlab"]
    automatic = not local and tracking.get("transport", "auto") == "auto"
    settings = None
    if local:
        # The controller must not contribute its own hardware, files or console.
        settings = swanlab.Settings(
            probe={
                "hardware": False,
                "runtime": False,
                "monitor": False,
                "requirements": False,
                "git": False,
                "conda": False,
                "swanlab": False,
            },
            terminal={"proxy_type": "none"},
        )
    return swanlab.init(
        project=tracking["project"],
        workspace=tracking.get("workspace") or None,
        id=run_id,
        name=run_id,
        resume="must" if plan["steps"] else "allow",
        public=False,
        mode="online",
        on_online_error="disabled" if automatic else "raise",
        settings=settings,
        config={"code": plan["code"], "inputs": plan["inputs"], "params": cfg["params"]},
    )


def worker_tracker(cfg, run_id, plan):
    mode = cfg["swanlab"].get("transport", "auto")
    if mode != "ssh":
        # The SDK classifies transient login/start errors, including HTTP 522.
        # Bad credentials, invalid config and missing resume targets still raise.
        tracker = start_run(cfg, run_id, plan)
        if tracker.mode == "online":
            if fd := os.environ.pop("LAB_METRICS_FD", None):
                with os.fdopen(int(fd), "wb") as events:
                    events.write(PREFIX + b'{"direct":true}\n')
            print("Lab SwanLab: direct", flush=True)
            return tracker
        tracker.finish()
        if mode != "auto":
            raise RuntimeError("SwanLab 直连未能进入在线模式")
        print("Lab SwanLab: direct -> ssh", flush=True)
    os.environ.pop("SWANLAB_API_KEY", None)
    return SshTracker()


class SshTracker:
    """The scalar tracking interface used by Run and monitor_hardware."""

    def __init__(self):
        self._lock = Lock()
        self._stream = os.fdopen(int(os.environ.pop("LAB_METRICS_FD")), "wb")
        self._send({"start": True})
        if sys.stdin.buffer.readline() != READY:
            raise RuntimeError("本机 SwanLab 中继未就绪")

    def _send(self, event):
        # Hardware sampling and the training loop may write concurrently.
        frame = PREFIX + json.dumps(event, allow_nan=False).encode() + b"\n"
        with self._lock:
            self._stream.write(frame)
            self._stream.flush()

    def define_metric(self, key, **opts):
        self._send({"define": key, "options": opts})

    def log(self, metrics, *, step=None):
        self._send({"metrics": metrics, "step": step})

    def finish(self, *, state="success", error=None):
        self._send({"finish": state, "error": error})
        self._stream.close()
