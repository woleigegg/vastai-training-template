"""Versioned inputs, checkpoints and weights in Hugging Face Hub."""

import json
from pathlib import Path
from uuid import uuid4

from huggingface_hub import CommitOperationAdd, CommitOperationDelete, HfApi


def check_snapshot(folder: Path):
    if not any(p.is_file() and p.stat().st_size for p in folder.rglob("*")):
        raise ValueError(f"检查点没有有效文件，请核对存档: {folder}")


class Store:
    def __init__(self, repo: str, run_id: str):
        self.api = HfApi(token=True)
        self.repo = repo
        self.run_id = run_id
        self.root = f"runs/{run_id}"
        self.manifest = f"{self.root}/state.json"

    def read(self) -> tuple[str, dict | None]:
        head = self.api.repo_info(self.repo).sha
        if not head:
            raise ValueError("请在输出仓库中创建首个提交，例如 README.md")
        if not self.api.file_exists(self.repo, self.manifest, revision=head):
            return head, None
        path = self.api.hf_hub_download(self.repo, self.manifest, revision=head)
        return head, json.loads(Path(path).read_bytes())

    def prepare(self, code: str, inputs: dict, resume: bool, *, task: str | None = None) -> dict:
        self.api.auth_check(self.repo, write=True)
        _, state = self.read()
        if resume:
            if not state or not state["steps"]:
                raise ValueError("找不到完整的远端检查点，已取消恢复")
            if state["code"] != code:
                raise ValueError(f"恢复时请切换到原提交 {state['code']}")
            if state.get("task") != task:
                expected = (
                    f"--task {state['task']}" if state.get("task") else "lab.toml (omit --task)"
                )
                raise ValueError(f"Resume requires the original task: {expected}")
            return state
        if state:
            raise ValueError("该实验已有产物，请换 ID 或使用 resume")
        pinned = {}
        for name, spec in inputs.items():
            info = self.api.repo_info(
                spec["repo"], repo_type=spec["type"], revision=spec.get("revision", "main")
            )
            if not info.sha:
                raise ValueError(f"无法解析输入 {name} 的提交")
            pinned[name] = {**spec, "revision": info.sha}
        return {"code": code, "task": task, "inputs": pinned, "steps": [], "session": uuid4().hex}

    def inputs(self, state: dict) -> dict[str, Path]:
        return {
            name: Path(
                self.api.snapshot_download(
                    spec["repo"],
                    repo_type=spec["type"],
                    revision=spec["revision"],
                    allow_patterns=spec.get("patterns"),
                )
            )
            for name, spec in state["inputs"].items()
        }

    def restore(self, head: str, step: int) -> Path:
        prefix = f"{self.root}/checkpoints/{step}"
        snapshot = self.api.snapshot_download(
            self.repo, revision=head, allow_patterns=[f"{prefix}/*"]
        )
        folder = Path(snapshot) / prefix
        check_snapshot(folder)
        return folder

    def publish(self, state: dict, folder: Path, step: int | None = None) -> dict:
        head, current = self.read()
        if current != state and (current is not None or state.get("version")):
            raise RuntimeError("实验已被其他进程更新，拒绝覆盖")
        updated = {**state, "version": uuid4().hex}
        if step is not None:
            if state["steps"] and step <= state["steps"][-1]:
                raise ValueError("检查点步数必须递增")
            updated["steps"] = [*state["steps"][-1:], step]
            prefix = f"{self.root}/checkpoints/{step}"
        else:
            prefix = f"{self.root}/weights"
        files = {}
        for path in folder.rglob("*"):
            if path.is_symlink():
                raise ValueError("上传目录不能包含符号链接")
            if path.is_file():
                files[path.relative_to(folder).as_posix()] = path
        if not files or not any(path.stat().st_size for path in files.values()):
            raise ValueError(f"没有可上传的有效文件: {folder}")

        ops = [CommitOperationAdd(f"{prefix}/{name}", path) for name, path in files.items()]
        if step is not None and len(state["steps"]) == 2:
            old = state["steps"][0]
            ops.append(CommitOperationDelete(f"{self.root}/checkpoints/{old}/", is_folder=True))
        if step is None:
            if any(
                name not in files or not files[name].stat().st_size
                for name in state.get("weights", [])
            ):
                raise ValueError("此次发布缺少已有权重文件，保留原版本等待核对")
            updated["weights"] = sorted(files)
        ops.append(CommitOperationAdd(self.manifest, json.dumps(updated).encode()))
        self.api.create_commit(
            self.repo, operations=ops, parent_commit=head, commit_message=f"Save {prefix}"
        )
        return updated
