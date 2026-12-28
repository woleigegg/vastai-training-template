"""The only interface a task needs. Serialization belongs to the task."""

import shutil
import tempfile
import time
from pathlib import Path

from .storage import Store, check_snapshot


class Run:
    def __init__(self, cfg: dict, store: Store, plan: dict, cache: Path, tracker):
        self.id = store.run_id
        self.params = cfg["params"]
        self._tracker = tracker
        self._store = store
        self._storage = cfg["storage"]
        self._cache = cache / plan["session"]
        self._cache.mkdir(parents=True, exist_ok=True)
        head, remote = store.read()
        if remote and remote["session"] != plan["session"]:
            raise RuntimeError("该实验 ID 已被占用")
        if remote and any(remote.get(k) != plan.get(k) for k in ("code", "task", "inputs")):
            raise RuntimeError("远端代码、任务或输入已变化，请核对当前阶段")
        if not remote and plan["steps"]:
            raise RuntimeError("远端存档已消失，拒绝重新开始")
        self._state = remote or plan
        self.inputs = {}
        self._last_local = time.monotonic()
        self._last_upload = None
        self.step = self._cloud_step()
        if plan["steps"] and self.step < plan["steps"][-1]:
            raise RuntimeError("远端检查点步数回退，请核对存档")
        self.resume_dir = None
        local = self._snapshots()
        if local and int(local[-1].name) >= self.step:
            check_snapshot(local[-1])
            self.step = int(local[-1].name)
            self.resume_dir = local[-1]
        elif self.step >= 0:
            self.resume_dir = store.restore(head, self.step)
        self.progress_step = self.step

    def prepare_inputs(self) -> None:
        self.inputs = self._store.inputs(self._state)
        self._last_local = time.monotonic()

    def _cloud_step(self) -> int:
        return self._state["steps"][-1] if self._state["steps"] else -1

    def _snapshots(self) -> list[Path]:
        return sorted(
            (p for p in self._cache.iterdir() if p.name.isdecimal() and p.is_dir()),
            key=lambda p: int(p.name),
        )

    def log(self, metrics: dict, *, step: int) -> None:
        self._tracker.log(metrics, step=step)
        self.progress_step = max(self.progress_step, step)

    def checkpoint_due(self) -> bool:
        return time.monotonic() - self._last_local >= self._storage["local_minutes"] * 60

    def save_checkpoint(self, folder: str | Path, *, step: int, sync: bool = False) -> None:
        """Take a local snapshot of a complete directory and optionally force a Hub commit."""
        if type(step) is not int or step <= self.step:
            raise ValueError("检查点步数须为非负且严格递增的整数")
        folder = Path(folder).resolve()
        if folder == self._cache.resolve() or folder in self._cache.resolve().parents:
            raise ValueError("请使用独立的检查点目录")
        if any(p.is_symlink() for p in folder.rglob("*")):
            raise ValueError("检查点目录不能包含符号链接")
        check_snapshot(folder)
        dest = self._cache / str(step)
        with tempfile.TemporaryDirectory(dir=self._cache) as tmp:
            staged = Path(tmp) / "snapshot"
            shutil.copytree(folder, staged)
            staged.rename(dest)
        self.step = step
        self.progress_step = max(self.progress_step, step)
        self._last_local = time.monotonic()
        if (
            sync
            or self._last_upload is None
            or (self._last_local - self._last_upload >= self._storage["hub_minutes"] * 60)
        ):
            self.flush()

    def flush(self) -> None:
        if self.step > self._cloud_step():
            self._state = self._store.publish(self._state, self._cache / str(self.step), self.step)
            self._last_upload = time.monotonic()
            # Keep the local recovery history intact until the Hub commit succeeds.
            for old in self._snapshots()[:-2]:
                shutil.rmtree(old)

    def publish_weights(self, folder: str | Path) -> None:
        self._state = self._store.publish(self._state, Path(folder))
