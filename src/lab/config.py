"""Project configuration and the immutable source bundle sent over SSH."""

import io
import json
import math
import os
import re
import shutil
import subprocess
import sys
import tomllib
from pathlib import Path
from zipfile import ZipFile


def _project_config(read, task: str | None) -> dict:
    """Resolve the same project from the working tree and from git archive."""
    cfg = tomllib.loads(read("lab.toml").decode("utf-8-sig"))
    if task:
        path = Path(task)
        if path.anchor or ".." in path.parts or path.suffix != ".toml":
            raise ValueError("--task must be a repository-relative .toml path")
        task = path.as_posix()
        selected = tomllib.loads(read(task).decode("utf-8-sig"))
        if selected.keys() - {"job", "inputs", "params"}:
            raise ValueError("Task files accept only [job], [inputs] and [params]")
        for key in ("job", "inputs", "params"):
            cfg[key] = selected.get(key, {})
    cfg["task"] = task
    cfg.setdefault("job", {}).setdefault("entrypoint", "")
    cfg.setdefault("inputs", {})
    cfg.setdefault("params", {})
    cfg["storage"]["repo"] = (os.getenv("LAB_HF_REPO") or cfg["storage"].get("repo", "")).strip()
    return cfg


def read_config(task: str | None = None) -> dict:
    cfg = _project_config(lambda name: Path(name).read_bytes(), task)
    if cfg["environment"]["install"] not in ("missing", "preinstalled"):
        raise ValueError("environment.install 应为 missing 或 preinstalled")
    if cfg["swanlab"].get("transport", "auto") not in ("auto", "direct", "ssh"):
        raise ValueError("swanlab.transport 应为 auto、direct 或 ssh")
    monitor = cfg.get("monitor", {})
    seconds = monitor.get("interval_seconds", 5)
    if not isinstance(monitor.get("enabled", True), bool):
        raise TypeError("monitor.enabled 应为布尔值")
    if type(seconds) not in (int, float) or not 1 <= seconds < math.inf:
        raise ValueError("monitor.interval_seconds 必须是至少 1 秒的有限数值")
    limits = cfg["limits"]
    for key in ("max_minutes", "budget_usd", "boot_minutes", "wait_minutes"):
        if not math.isfinite(limits[key]) or limits[key] <= 0:
            raise ValueError(f"limits.{key} 必须是正数")
    if not 0 <= limits["transfer_reserve_usd"] < limits["budget_usd"]:
        raise ValueError("流量预留必须非负且小于实例预算")
    storage = cfg["storage"]
    if not 0 < storage["local_minutes"] <= storage["hub_minutes"] < math.inf:
        raise ValueError("检查点间隔须满足 0 < local_minutes <= hub_minutes")
    for name, spec in cfg["inputs"].items():
        if spec["type"] not in ("dataset", "model") or not spec["repo"]:
            raise ValueError(f"无效的输入源 inputs.{name}")
        if "patterns" in spec and not isinstance(spec["patterns"], list):
            raise ValueError(f"inputs.{name}.patterns 应为列表")
    json.dumps(cfg["params"], allow_nan=False)
    return cfg


def vast_cli() -> str | None:
    # Running .venv/Scripts/lab.exe directly does not activate the venv on PATH.
    return shutil.which("vastai", path=str(Path(sys.executable).parent)) or shutil.which("vastai")


def missing(cfg: dict) -> list[str]:
    required = {
        "job.entrypoint": cfg["job"]["entrypoint"],
        "storage.repo": cfg["storage"]["repo"],
        "swanlab.project": cfg["swanlab"]["project"],
        "HF_TOKEN": os.getenv("HF_TOKEN"),
        "SWANLAB_API_KEY": os.getenv("SWANLAB_API_KEY"),
        "git": shutil.which("git"),
        "ssh": shutil.which("ssh"),
        "vastai": vast_cli(),
    }
    if key := os.getenv("LAB_SSH_KEY"):
        required["LAB_SSH_KEY"] = Path(key).expanduser().is_file()
    return [key for key, value in required.items() if not value]


def check_id(run_id: str) -> str:
    if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_-]{0,47}", run_id):
        raise ValueError("实验 ID 仅限 1 至 48 位字母、数字、下划线和连字符，首位为字母或数字")
    return run_id


def source_bundle(cfg: dict) -> tuple[str, bytes]:
    if problems := missing(cfg):
        raise ValueError("Missing: " + ", ".join(problems))
    entry = cfg["job"]["entrypoint"]
    if not re.fullmatch(r"[A-Za-z_]\w*(?:\.[A-Za-z_]\w*)*:[A-Za-z_]\w*", entry):
        raise ValueError("入口格式应为 module:function")

    def git(*args):
        return subprocess.check_output(["git", *args])

    if git("status", "--porcelain", "--untracked-files=no"):
        raise ValueError("请先提交已跟踪文件的变更")
    sha = git("rev-parse", "HEAD").decode().strip()
    archive = git("archive", "--format=zip", sha)
    module = entry.split(":")[0].replace(".", "/")
    with ZipFile(io.BytesIO(archive)) as bundle:
        names = set(bundle.namelist())
        if not {f"{module}.py", f"{module}/__init__.py"} & names:
            raise ValueError(f"提交中没有入口模块 {module}")
        required = {
            "lab.toml",
            "uv.lock",
            "pyproject.toml",
            "src/lab/worker.py",
            "src/lab/bootstrap.py",
        }
        if not required <= names:
            raise ValueError("请在项目根目录执行，并提交配置、锁文件和框架")
        for path in map(Path, names):
            if (
                path.name == ".env"
                or path.suffix in (".key", ".pem")
                or (path.name.startswith(".env.") and path.name != ".env.example")
            ):
                raise ValueError(f"提交中存在疑似密钥文件 {path}")
        if cfg["task"] and cfg["task"] not in names:
            raise ValueError(f"Task file is not committed: {cfg['task']}")
        if _project_config(bundle.read, cfg["task"]) != cfg:
            raise ValueError("Working tree configuration differs from the Git commit")
    return sha, archive
