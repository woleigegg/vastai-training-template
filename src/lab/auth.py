"""Local user credentials. This module never runs on the GPU."""

import argparse
import json
import os
import re
import subprocess
import sys
from getpass import getpass

import keyring
from keyring.errors import NoKeyringError

from .config import vast_cli

KEYS = {"vast": "VAST_API_KEY", "hf": "HF_TOKEN", "swanlab": "SWANLAB_API_KEY"}
NAMES = {"vast": "Vast.ai", "hf": "Hugging Face", "swanlab": "SwanLab"}


def configure(commands):
    auth = commands.add_parser("auth", help="管理本机跨仓库凭证")
    actions = auth.add_subparsers(dest="operation")
    actions.add_parser("status", help="只显示凭证来源")
    login = actions.add_parser("login", help="交互输入并保存到系统凭据库")
    login.add_argument("provider", choices=KEYS, nargs="?")
    logout = actions.add_parser("logout", help="移除指定服务的本机凭证")
    logout.add_argument("provider", choices=KEYS)
    execute = actions.add_parser("exec", help="只向官方 vastai CLI 子进程提供 Vast 凭证")
    execute.add_argument("program", choices=["vastai"])
    execute.add_argument("arguments", nargs=argparse.REMAINDER)


def profile() -> str:
    name = os.getenv("LAB_PROFILE") or "default"
    if not re.fullmatch("[a-zA-Z0-9_-]{1,48}", name):
        raise ValueError("LAB_PROFILE 应为字母、数字、下划线或连字符")
    return name


def target(provider):
    return f"vastai-training-template/{profile()}/{provider}"


def lookup(provider):
    key = KEYS[provider]
    if os.getenv(key):
        return os.environ[key], "environment"
    try:
        value = keyring.get_password(target(provider), key)
    except NoKeyringError:
        return None, "no-keyring"
    if value:
        return value, "keyring"
    return None, "native-unverified" if provider == "vast" else "missing"


def load():
    for provider, key in KEYS.items():
        value, _ = lookup(provider)
        if value:
            os.environ[key] = value


def save(provider):
    key = KEYS[provider]
    value = getpass(f"{NAMES[provider]}  {key} （留空跳过） ").strip()
    if value:
        keyring.set_password(target(provider), key, value)
        print(f"已保存 {NAMES[provider]}")
        if os.getenv(key):
            print(f"当前环境中的 {key} 仍优先使用")


def remove(provider):
    service, key = target(provider), KEYS[provider]
    if keyring.get_password(service, key):
        keyring.delete_password(service, key)


def menu():
    import questionary as q

    def choose(title, options):
        return q.select(
            title,
            choices=[q.Choice(label, value=key) for key, label in options],
            pointer=">",
            instruction="↑ ↓ 选择，Enter 确认",
        ).unsafe_ask()

    while True:
        stored = {p: bool(keyring.get_password(target(p), k)) for p, k in KEYS.items()}
        missing = [p for p, k in KEYS.items() if not stored[p] and not os.getenv(k)]
        options = [("missing", "补齐缺失密钥")] if missing else []
        for provider, key in KEYS.items():
            state = "已保存" if stored[provider] else "未保存"
            if os.getenv(key):
                state += "  当前使用环境变量"
            elif provider == "vast" and not stored[provider]:
                state += "  可沿用官方 CLI 登录"
            options.append((provider, f"{NAMES[provider]:<16}{state}"))
        options.append(("exit", "退出"))
        selected = choose(f"本机凭证  /  {profile()}", options)
        if selected == "exit":
            return
        if selected == "missing":
            for provider in missing:
                save(provider)
        elif not stored[selected]:
            save(selected)
        else:
            action = choose(
                NAMES[selected],
                [("edit", "更新密钥"), ("remove", "删除本机密钥"), ("back", "返回")],
            )
            if action == "edit":
                save(selected)
            elif (
                action == "remove"
                and q.confirm(
                    f"删除 {profile()} 下的 {NAMES[selected]} 凭证？", default=False
                ).unsafe_ask()
            ):
                remove(selected)


def vast_error(stderr: bytes) -> dict | None:
    """Vast CLI 1.15 can report an API failure on stderr and still exit zero."""
    for line in stderr.splitlines():
        try:
            data = json.loads(line)
        except ValueError:
            continue
        if isinstance(data, dict) and (data.get("error") or data.get("success") is False):
            return data
    return None


def handle(args):
    if args.operation is None and sys.stdin.isatty() and sys.stdout.isatty():
        try:
            menu()
        except (KeyboardInterrupt, EOFError):
            print()
        return 0
    if args.operation == "exec":
        env = os.environ.copy()
        for key in KEYS.values():
            env.pop(key, None)
        value, _ = lookup("vast")
        if value:
            env["VAST_API_KEY"] = value
        command = [vast_cli() or args.program, *args.arguments]
        if "--raw" not in args.arguments:
            return subprocess.run(command, env=env, check=False).returncode
        result = subprocess.run(command, env=env, stderr=subprocess.PIPE, check=False)
        if result.stderr:
            sys.stderr.buffer.write(result.stderr)
        return result.returncode or int(bool(vast_error(result.stderr)))
    if args.operation == "login":
        if not sys.stdin.isatty():
            raise ValueError("请在交互式终端中输入凭证")
        for provider in [args.provider] if args.provider else KEYS:
            if args.provider or not lookup(provider)[0]:
                save(provider)
    if args.operation == "logout":
        remove(args.provider)
    sources = {p: lookup(p)[1] for p in KEYS}
    print(json.dumps({"profile": profile(), "sources": sources}, indent=2))
    return 0
