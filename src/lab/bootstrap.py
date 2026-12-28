"""Executed through SSH on the Linux host before third-party packages are available."""

import fcntl
import io
import json
import os
import re
import subprocess
import sys
import tomllib
from pathlib import Path
from zipfile import ZipFile


def main():
    request = json.loads(sys.stdin.buffer.readline())
    plan = request["plan"]
    if not re.fullmatch("[0-9a-f]{32}", plan["session"]):
        raise ValueError("Invalid session")
    root = Path("/workspace/lab") / plan["session"]
    root.mkdir(parents=True, exist_ok=True)
    # A cold restore isolates the cache, but it must still respect the session lock.
    with (root / ".lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return 75
        if request.get("from_hub"):
            if not re.fullmatch("[0-9a-f]{32}", request["attempt"]):
                raise ValueError("Invalid attempt")
            root = root.with_name(f"{root.name}-{request['attempt']}")
            root.mkdir(exist_ok=True)
        os.chdir(root)
        return launch(request, lock.fileno())


def launch(request, lock_fd):
    done = Path(".done-" + request["attempt"])
    if done.exists():
        return 0
    # Leave stdin open for the relay acknowledgement, including on a cached restart.
    archive = sys.stdin.buffer.read(request["archive_size"])
    if len(archive) != request["archive_size"]:
        raise RuntimeError("Incomplete Lab archive")
    if not Path(".ready").exists():
        with ZipFile(io.BytesIO(archive)) as bundle:
            bundle.extractall()
        cfg = tomllib.loads(Path("lab.toml").read_text())
        if cfg["environment"]["install"] == "missing":
            project = tomllib.loads(Path("pyproject.toml").read_text())["project"]
            deps = project["optional-dependencies"]["worker"]
            if cfg["swanlab"].get("transport") == "ssh":
                deps = [dep for dep in deps if not dep.startswith("swanlab")]
            subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "pip",
                    "install",
                    "--disable-pip-version-check",
                    "--no-input",
                    *deps,
                ],
                check=True,
                stdout=sys.stderr,
            )
        Path(".ready").touch()

    env = {
        **os.environ,
        **request["secrets"],
        "PYTHONPATH": str(Path.cwd() / "src") + os.pathsep + os.getenv("PYTHONPATH", ""),
        "LAB_RUN_ID": request["run_id"],
        "LAB_HF_REPO": request["storage_repo"],
        "LAB_INSTANCE_ID": str(request.get("instance_id") or ""),
        "LAB_HOURLY_USD": str(request["hourly_usd"]),
        "LAB_START_DATE": str(request["start_date"]),
        "LAB_MACHINE_ID": str(request.get("machine_id") or ""),
        "LAB_PLAN": json.dumps(request["plan"]),
    }
    if request.get("from_hub"):
        cache = Path.cwd() / ".lab" / "hf"
        env.update(
            HF_HOME=str(cache), HF_HUB_CACHE=str(cache / "hub"), HF_XET_CACHE=str(cache / "xet")
        )
        print(f"Lab isolated HF cache: {cache}", flush=True)
    # Reserve SSH stdout for metrics. Ordinary worker output goes to the SSH console.
    with os.fdopen(os.dup(sys.stdout.fileno()), "wb") as events:
        env["LAB_METRICS_FD"] = str(events.fileno())
        result = subprocess.run(
            [sys.executable, "-u", "-m", "lab.worker"],
            env=env,
            stdin=sys.stdin,
            stdout=sys.stderr,
            pass_fds=(lock_fd, events.fileno()),
            check=False,
        )
    if result.returncode:
        return 1
    done.touch()
    return 0


if __name__ == "__main__":
    sys.exit(main())
