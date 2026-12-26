import argparse
import json
import subprocess
import sys
from pathlib import Path

from dotenv import load_dotenv
from huggingface_hub.errors import HfHubHTTPError
from keyring.errors import KeyringError

from . import auth
from .config import check_id, missing, read_config, source_bundle


def main() -> int:
    parser = argparse.ArgumentParser(prog="lab", description="管理已分配实例上的实验")
    commands = parser.add_subparsers(dest="action", required=True)
    auth.configure(commands)
    task_options = argparse.ArgumentParser(add_help=False)
    task_options.add_argument("--task", metavar="FILE", help="任务 TOML 文件，相对于仓库根目录")
    commands.add_parser("plan", parents=[task_options], help="离线检查配置和本机依赖")
    status = commands.add_parser("status", help="读取本机最近一次调度事件")
    status.add_argument("run_id")
    check = commands.add_parser(
        "check", parents=[task_options], help="校验代码、输入和 Hub 写权限，不启动任务"
    )
    check.add_argument("run_id")
    check.add_argument("--resume", action="store_true")
    for name, help_text in [("run", "在已有实例运行"), ("resume", "从 HF 存档恢复")]:
        sub = commands.add_parser(name, parents=[task_options], help=help_text)
        sub.add_argument("run_id")
        if name == "resume":
            sub.add_argument(
                "--from-hub", action="store_true", help="使用独立工作目录和空缓存，强制从 HF 恢复"
            )
        sub.add_argument("--instance", type=int, required=True, help="已租用的 Vast 实例 ID")
        sub.add_argument(
            "--on-exit",
            choices=["stop", "destroy"],
            required=True,
            help="接管后退出时停止或永久销毁此实例",
        )
    args = parser.parse_args()
    try:
        if args.action == "status":
            path = Path(".lab") / f"{check_id(args.run_id)}.jsonl"
            print(path.read_text(encoding="utf-8").splitlines()[-1])
            return 0
        load_dotenv(".env", interpolate=False)
        if args.action == "auth":
            return auth.handle(args)
        auth.load()
        cfg = read_config(args.task)
        if args.action == "plan":
            result = {
                k: cfg[k] for k in ("task", "job", "compute", "environment", "limits", "storage")
            }
            result["inputs"] = list(cfg["inputs"])
            result["monitor"] = cfg.get("monitor", {})
            result["swanlab"] = {
                "project": cfg["swanlab"]["project"],
                "transport": cfg["swanlab"].get("transport", "auto"),
            }
            result["profile"] = auth.profile()
            result["missing"] = missing(cfg)
            print(json.dumps(result, ensure_ascii=False, indent=2))
            return 0

        from .storage import Store
        from .supervisor import supervise

        run_id = check_id(args.run_id)
        code, archive = source_bundle(cfg)
        resume = args.action == "resume" or getattr(args, "resume", False)
        plan = Store(cfg["storage"]["repo"], run_id).prepare(
            code, cfg["inputs"], resume, task=cfg["task"]
        )
        if args.action == "check":
            print(json.dumps(plan, ensure_ascii=False, indent=2))
        else:
            if args.instance <= 0:
                raise ValueError("实例 ID 必须为正数")
            supervise(
                cfg,
                run_id,
                args.instance,
                plan,
                archive,
                args.on_exit,
                from_hub=getattr(args, "from_hub", False),
            )
        return 0
    except KeyboardInterrupt:
        print("Lab 已中断，请确认实例状态", file=sys.stderr)
        return 130
    except (
        ValueError,
        TypeError,
        KeyError,
        OSError,
        RuntimeError,
        subprocess.SubprocessError,
        HfHubHTTPError,
        KeyringError,
    ) as exc:
        print(f"lab: {exc}", file=sys.stderr)
        if args.action in ("run", "resume"):
            print(f"请核对实例 {args.instance} 的状态与计费", file=sys.stderr)
        return 1
