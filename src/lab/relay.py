"""One controller-side receiver per SSH connection."""

import json
import math
import sys
from threading import Thread

from .tracking import PREFIX, READY, start_run


class Relay:
    def __init__(self, cfg, run_id, plan):
        self.cfg = cfg
        self.run_id = run_id
        self.plan = plan
        self.thread = None
        self.error = None

    def start(self, process, payload):
        self.thread = Thread(
            target=self._serve, args=(process, payload), name="lab-ssh", daemon=True
        )
        self.thread.start()

    def join(self):
        if self.thread is None:
            return
        thread, self.thread = self.thread, None
        thread.join(timeout=30)
        if thread.is_alive():
            raise RuntimeError("等待 SwanLab 中继结束超时")
        if self.error:
            raise RuntimeError(f"SwanLab 中继失败: {self.error}") from self.error

    def _serve(self, process, payload):
        try:
            with process.stdin as pipe, process.stdout as stream:
                try:
                    pipe.write(payload)
                    pipe.flush()
                except BrokenPipeError:
                    # SSH may fail to connect or the remote lock may be held.
                    return
                self.receive(stream, pipe)
        except Exception as exc:  # noqa: BLE001 - re-raised by join() on the supervisor thread
            self.error = exc
            if process.poll() is None:
                process.kill()

    def receive(self, stream, pipe):
        tracker = None
        try:
            for line in stream:
                if not line.startswith(PREFIX):
                    # Some hosts print a login banner before starting bootstrap.
                    sys.stderr.write(line.decode(errors="replace"))
                    continue
                event = json.loads(line[len(PREFIX) :])
                if event.get("direct"):
                    if tracker or self.cfg["swanlab"].get("transport") == "ssh":
                        raise RuntimeError("意外的 SwanLab 直连请求")
                    pipe.close()
                    continue
                if event.get("start"):
                    if pipe.closed or self.cfg["swanlab"].get("transport") == "direct":
                        raise RuntimeError("意外的 SwanLab 中继请求")
                    tracker = start_run(self.cfg, self.run_id, self.plan, local=True)
                    if tracker.mode != "online":
                        raise RuntimeError("本机 SwanLab 未连接云端")
                    print("Lab SwanLab: ssh", flush=True)
                    pipe.write(READY)
                    pipe.close()
                elif tracker is None:
                    raise RuntimeError("中继未初始化")
                elif "define" in event:
                    tracker.define_metric(event["define"], **event["options"])
                elif "metrics" in event:
                    values = event["metrics"]
                    if not all(
                        isinstance(v, (float, int)) and math.isfinite(v) for v in values.values()
                    ):
                        raise ValueError("SSH 中继仅支持有限数值标量")
                    tracker.log(values, step=event["step"])
                elif "finish" in event:
                    completed, tracker = tracker, None
                    completed.finish(state=event["finish"], error=event["error"])
                else:
                    raise ValueError("未识别的中继消息")
        finally:
            if tracker is not None:
                tracker.finish(state="crashed", error="SSH stream ended before worker finish")
