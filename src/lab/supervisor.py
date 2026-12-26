"""Follow a single instance allocated by the user or their agent."""

import json
import math
import os
import re
import shlex
import subprocess
import time
from base64 import b64encode
from pathlib import Path
from uuid import uuid4

from .auth import vast_error
from .config import vast_cli
from .relay import Relay


def vast(*args: str) -> str:
    env = os.environ.copy()
    for key in ("HF_TOKEN", "SWANLAB_API_KEY"):
        env.pop(key, None)
    if not env.get("VAST_API_KEY"):
        env.pop("VAST_API_KEY", None)
    result = subprocess.run(
        [vast_cli() or "vastai", *args, "--raw"],
        env=env,
        capture_output=True,
        timeout=25,
        check=True,
    )
    if error := vast_error(result.stderr):
        status = error.get("status_code", "?")
        raise RuntimeError(f"Vast {' '.join(args[:2])} 请求失败 (HTTP {status})")
    return result.stdout.decode()


def instance(number: int) -> dict | None:
    data = json.loads(vast("show", "instance", str(number)))
    row = data.get("instances", data)
    if row is not None and row.get("id") != number:
        raise RuntimeError("Vast 返回的实例 ID 不匹配")
    return row


def release(number: int, action: str):
    # Some CLI versions return an empty stdout even for a successful destroy.
    flags = ["--yes"] if action == "destroy" else []
    vast(action, "instance", str(number), *flags)
    for _ in range(12):
        time.sleep(3)
        row = instance(number)
        if row is None or (
            action == "stop"
            and row["intended_status"] == "stopped"
            and row["actual_status"] in ("stopped", "exited")
        ):
            return
    raise RuntimeError(f"无法确认实例 {number} 已执行 {action}，请立即核对 Vast 控制台")


def ssh_address(row: dict) -> tuple[str, int] | None:
    """Follow the direct and proxied port rules used by vastai ssh-url."""
    ports = row.get("ports")
    direct = ports.get("22/tcp") if isinstance(ports, dict) else None
    if direct and row.get("public_ipaddr"):
        return row["public_ipaddr"], int(direct[0]["HostPort"])
    if row.get("ssh_host") and row.get("ssh_port"):
        offset = 1 if "jupyter" in (row.get("image_runtype") or "") else 0
        return row["ssh_host"], int(row["ssh_port"]) + offset
    return None


def connect(row: dict, python: str) -> subprocess.Popen:
    address = ssh_address(row)
    if not address:
        raise ValueError("SSH 地址尚未就绪")
    host, port = address
    if not re.fullmatch(r"[a-zA-Z0-9.-]+", host) or not 0 < port < 65536:
        raise ValueError("无效的 SSH 地址")
    ssh = [
        "ssh",
        "-T",
        "-o",
        "BatchMode=yes",
        "-o",
        "ForwardAgent=no",
        "-o",
        "ConnectTimeout=12",
        "-o",
        "ServerAliveInterval=10",
        "-o",
        "ServerAliveCountMax=3",
        "-o",
        "StrictHostKeyChecking=accept-new",
        "-o",
        f"HostKeyAlias=lab-{row['id']}",
        "-o",
        "UserKnownHostsFile=.lab/known_hosts",
    ]
    if key := os.getenv("LAB_SSH_KEY"):
        ssh.extend(["-i", str(Path(key).expanduser()), "-o", "IdentitiesOnly=yes"])
    if python == "auto":
        python = "$(if [ -x /venv/main/bin/python ]; then echo /venv/main/bin/python; else echo python3; fi)"
    else:
        python = shlex.quote(python)
    script = b64encode(Path(__file__).with_name("bootstrap.py").read_bytes()).decode()
    command = f"""exec {python} -c "import base64;exec(base64.b64decode('{script}'))" """
    env = os.environ.copy()
    for key in ("VAST_API_KEY", "HF_TOKEN", "SWANLAB_API_KEY"):
        env.pop(key, None)
    return subprocess.Popen(
        [*ssh, "-p", str(port), f"root@{host}", command],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        env=env,
    )


def disconnect(proc, relay):
    if proc is not None and proc.poll() is None:
        proc.kill()
        proc.wait()
    relay.join()


def rate(row: dict, paused: bool) -> float:
    detail = row.get("instance") or {}
    if paused:
        price = detail.get("diskHour", row.get("storage_total_cost"))
        if price is not None and 0 <= float(price) < math.inf:
            return float(price)
    price = max(float(row["dph_total"]), float(detail.get("totalHour") or 0))
    if not 0 < price < math.inf:
        raise ValueError("无法获取有效的实例费用")
    return price


def supervise(cfg, run_id, number, plan, archive, on_exit, *, from_hub=False):
    limits = cfg["limits"]
    available = limits["budget_usd"] - limits["transfer_reserve_usd"]
    row = instance(number)
    if not row:
        raise ValueError(f"找不到实例 {number}")
    relay = Relay(cfg, run_id, plan)
    secrets = {"HF_TOKEN": os.environ["HF_TOKEN"]}
    if cfg["swanlab"].get("transport", "auto") != "ssh":
        secrets["SWANLAB_API_KEY"] = os.environ["SWANLAB_API_KEY"]
    payload = (
        json.dumps(
            {
                "plan": plan,
                "run_id": run_id,
                "storage_repo": cfg["storage"]["repo"],
                "instance_id": number,
                "machine_id": row.get("machine_id"),
                "attempt": uuid4().hex,
                "from_hub": from_hub,
                "archive_size": len(archive),
                "secrets": secrets,
            }
        ).encode()
        + b"\n"
        + archive
    )
    journal = Path(".lab") / f"{run_id}.jsonl"
    journal.parent.mkdir(exist_ok=True)
    cost = 0.0
    proc = None

    def record(event, **details):
        item = {
            "time": int(time.time()),
            "instance": number,
            "event": event,
            "estimated_usd": round(cost, 6),
            **details,
        }
        line = json.dumps(item, ensure_ascii=False)
        print(line, flush=True)
        with journal.open("a", encoding="utf-8") as f:
            f.write(line + "\n")

    try:
        start = float(row["start_date"])
        now = time.time()
        if not 0 < start <= now + 60:
            raise ValueError("无效的实例开始时间")
        deadline = start + limits["max_minutes"] * 60
        # For unknown time before attachment, assume the current full rate.
        cost = max(0, now - start) * rate(row, False) / 3600
        last, previous, phase, since = now, 0, None, now
        record("attached", machine=row.get("machine_id"), code=plan["code"], on_exit=on_exit)
        while row:
            now = time.time()
            status = row["actual_status"]
            waiting = (
                bool(row.get("is_bid"))
                and status in ("stopped", "exited")
                and (row.get("intended_status") == "running")
            )
            hourly = rate(row, waiting)
            cost += max(0, now - last) * max(previous, hourly) / 3600
            if previous and previous != hourly:
                record("rate_changed", hourly_usd=hourly)
            remaining = min(deadline - now, (available - cost) * 3600 / max(hourly, 1e-12))
            last, previous = now, hourly
            if remaining <= 0:
                raise TimeoutError("达到实例预算或最长占用时间")
            if waiting:
                disconnect(proc, relay)
                proc = None
                current = "waiting"
            elif status == "running" and ssh_address(row):
                if proc is None or proc.poll() in (255, 75):
                    relay.join()
                    proc = connect(row, cfg["environment"]["python"])
                    relay.start(proc, payload)
                    current = "booting"
                elif proc.returncode not in (0, None):
                    relay.join()
                    raise RuntimeError(f"远端任务退出，状态码 {proc.returncode}")
                else:
                    current = "connected"
            elif status in ("loading", "created", "starting", "scheduling", "running") or (
                status is None and row.get("intended_status") == "running"
            ):
                current = "booting"
            else:
                raise RuntimeError(f"实例状态 {status}，无法继续")
            if phase != current:
                phase, since = current, now
                record(phase, status=status, hourly_usd=hourly)
            if phase != "connected":
                limit = limits["wait_minutes" if waiting else "boot_minutes"] * 60
                if now - since >= limit:
                    raise TimeoutError(f"{phase} 超时")
            delay = min(15, remaining)
            if proc is not None:
                try:
                    proc.wait(timeout=delay)
                except subprocess.TimeoutExpired:
                    pass
                if proc.returncode == 0:
                    relay.join()
                    cost += (time.time() - last) * hourly / 3600
                    record("completed")
                    return
                if proc.returncode in (255, 75):
                    time.sleep(min(5, delay))
            else:
                time.sleep(delay)
            if time.time() - last >= remaining:
                cost += (time.time() - last) * hourly / 3600
                raise TimeoutError("达到实例预算或最长占用时间")
            row = instance(number)
        raise RuntimeError("实例已不存在")
    except (Exception, KeyboardInterrupt) as error:
        record("interrupted", reason=type(error).__name__)
        raise
    finally:
        try:
            disconnect(proc, relay)
        finally:
            if row:
                try:
                    release(number, on_exit)
                except Exception:
                    record("release_unconfirmed", action=on_exit)
                    raise
                record("released", action=on_exit)
