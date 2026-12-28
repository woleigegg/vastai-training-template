"""Follow a single instance allocated by the user or their agent."""

import json
import math
import os
import re
import shlex
import subprocess
import sys
import time
from base64 import b64encode
from contextlib import suppress
from io import BytesIO
from pathlib import Path
from uuid import uuid4
from zipfile import ZipFile

from .auth import vast_error
from .config import vast_cli
from .relay import Relay

# Windows OpenSSH may report a disconnected channel as unsigned -1.
RECONNECT_CODES = (255, 0xFFFFFFFF)
BOOT_STATES = ("loading", "created", "starting", "scheduling", "running")
STOPPED_STATES = ("stopped", "exited")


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
    if error := vast_error(result.stderr) or vast_error(result.stdout):
        status = error.get("status_code", "?")
        raise RuntimeError(f"Vast {' '.join(args[:2])} 请求失败 (HTTP {status})")
    return result.stdout.decode()


def instance(number: int) -> dict | None:
    data = json.loads(vast("show", "instance", str(number)))
    if not isinstance(data, dict) or data.get("error") or data.get("success") is False:
        raise RuntimeError("Vast 实例查询失败")
    row = data.get("instances", data)
    if row is not None and row.get("id") != number:
        raise RuntimeError("Vast 返回的实例 ID 不匹配")
    return row


def stop_at_limit(number: int, attached: dict):
    """The only automatic cloud action. Never discard the instance disk."""
    row = instance(number)
    if (
        not row
        or not attached.get("machine_id")
        or any(row.get(key) != attached.get(key) for key in ("machine_id", "start_date", "label"))
    ):
        raise RuntimeError("无法确认原实例身份，请立即核对状态和计费")
    if row["actual_status"] in STOPPED_STATES and row["intended_status"] == "stopped":
        return
    if row["actual_status"] not in BOOT_STATES + STOPPED_STATES:
        raise RuntimeError("实例状态不明，请立即核对状态和计费")
    vast("stop", "instance", str(number))
    for _ in range(12):
        time.sleep(3)
        row = instance(number)
        if row and row["intended_status"] == "stopped" and row["actual_status"] in STOPPED_STATES:
            return
    raise RuntimeError(f"无法确认实例 {number} 已停机，请立即核对 Vast 控制台")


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


def connect(row: dict, python: str, archive: bytes) -> subprocess.Popen:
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
    # A pinned task may require a different bootstrap than the local controller.
    with ZipFile(BytesIO(archive)) as bundle:
        script = b64encode(bundle.read("src/lab/bootstrap.py")).decode()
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


def supervise(cfg, run_id, number, plan, archive, *, from_hub=False):
    limits = cfg["limits"]
    available = limits["budget_usd"] - limits["transfer_reserve_usd"]
    relay = Relay(cfg, run_id, plan)
    journal = Path(".lab") / f"{run_id}.jsonl"
    cost = 0.0
    proc = None
    row = None
    phase = "attaching"

    def record(event, **details):
        item = {
            "time": int(time.time()),
            "instance": number,
            "event": event,
            "estimated_usd": round(cost, 6),
            **details,
        }
        line = json.dumps(item, ensure_ascii=False)
        try:
            journal.parent.mkdir(exist_ok=True)
            with journal.open("a", encoding="utf-8") as f:
                f.write(line + "\n")
        except OSError as exc:
            with suppress(OSError):
                print(f"无法写入调度日志 ({type(exc).__name__})", file=sys.stderr)
        with suppress(OSError):
            print(line, flush=True)

    try:
        row = attached = instance(number)
        if not row:
            raise ValueError(f"找不到实例 {number}")
        start = float(row["start_date"])
        now = time.time()
        if not 0 < start <= now + 60:
            raise ValueError("无效的实例开始时间")
        deadline = start + limits["max_minutes"] * 60
        # For unknown time before attachment, assume the current full rate.
        cost = max(0, now - start) * rate(row, False) / 3600
        last, previous, since = now, 0, now
        record("attached", machine=row.get("machine_id"), code=plan["code"], deadline=deadline)
        payload = worker_payload(cfg, run_id, row, plan, archive, from_hub)
        while True:
            now = time.time()
            status = row["actual_status"]
            waiting = (
                bool(row.get("is_bid"))
                and status in STOPPED_STATES
                and (row.get("intended_status") == "running")
            )
            hourly = rate(row, waiting)
            cost += max(0, now - last) * max(previous, hourly) / 3600
            if previous and previous != hourly:
                record("rate_changed", hourly_usd=hourly)
            rent_seconds = (available - cost) * 3600 / max(hourly, 1e-12)
            remaining = min(deadline - now, rent_seconds)
            last, previous = now, hourly
            if remaining <= 0:
                break
            if waiting:
                disconnect(proc, relay)
                proc = None
                current = "waiting"
            elif status == "running" and ssh_address(row):
                if proc is None or proc.poll() in RECONNECT_CODES:
                    relay.join()
                    proc = connect(row, cfg["environment"]["python"], archive)
                    relay.start(proc, payload)
                    current = "booting"
                else:
                    current = "connected"
            elif status in BOOT_STATES or (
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
                if proc.returncode is not None and proc.returncode not in RECONNECT_CODES:
                    relay.join()
                    if proc.returncode == 75:
                        raise RuntimeError("远端会话锁已占用，请核对现有 worker")
                    if proc.returncode:
                        raise RuntimeError(f"远端任务退出，状态码 {proc.returncode}")
                    cost += (time.time() - last) * hourly / 3600
                    record("completed", needs_review=True)
                    return
                if proc.returncode in RECONNECT_CODES:
                    time.sleep(min(5, delay))
            else:
                time.sleep(delay)
            if time.time() - last >= remaining:
                cost += (time.time() - last) * hourly / 3600
                break
            row = instance(number)
            if not row:
                raise RuntimeError("未查到实例，请核对 Vast 状态")
    except (Exception, KeyboardInterrupt) as error:
        record(
            "interrupted",
            reason=type(error).__name__,
            phase=phase,
            last_status=row.get("actual_status") if row else None,
            exit_code=proc.returncode if proc else None,
            needs_review=True,
        )
        raise
    else:
        # Only the two explicit budget/time checks above can break the loop.
        reason = "rent" if rent_seconds <= deadline - now else "duration"
        record("limit_reached", reason=reason, needs_review=True)
        try:
            stop_at_limit(number, attached)
        except (Exception, KeyboardInterrupt) as error:
            record("stop_unconfirmed", reason=reason, error=type(error).__name__, needs_review=True)
            raise
        record("stopped", reason=reason, needs_review=True)
        raise TimeoutError("已达到单机租金或时长上限并停机，请核对磁盘费用")
    finally:
        # SSH is a local child. Its teardown must not hide the original incident.
        try:
            disconnect(proc, relay)
        except (OSError, RuntimeError) as error:
            with suppress(OSError):
                print(f"本机 SSH 清理失败 ({type(error).__name__})", file=sys.stderr)


def worker_payload(cfg, run_id, row, plan, archive, from_hub):
    secrets = {"HF_TOKEN": os.environ["HF_TOKEN"]}
    if cfg["swanlab"].get("transport", "auto") != "ssh":
        secrets["SWANLAB_API_KEY"] = os.environ["SWANLAB_API_KEY"]
    request = {
        "plan": plan,
        "run_id": run_id,
        "storage_repo": cfg["storage"]["repo"],
        "instance_id": row["id"],
        "hourly_usd": rate(row, False),
        "start_date": row["start_date"],
        "machine_id": row.get("machine_id"),
        "attempt": uuid4().hex,
        "from_hub": from_hub,
        "archive_size": len(archive),
        "secrets": secrets,
    }
    return json.dumps(request).encode() + b"\n" + archive
