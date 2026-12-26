# Contributing to Vast Lab

Keep a change focused on one behavior. When reporting a bug, include the operating system, Python version, Lab commit and the smallest command that reproduces it. Redact tokens, account details and SSH addresses. Avoid pasting raw provider responses.

## Check a change

Run these from the repository root with Python 3.11+ and [uv](https://docs.astral.sh/uv/).

```sh
uv sync --locked
uv run ruff format --check src examples
uv run ruff check src examples
uv run lab plan
uv run lab plan --task examples/fashion_mnist.toml
```

These checks need no cloud account or GPU. Missing credentials and an empty default entrypoint are normal on a new checkout. Use `uv lock` when changing dependencies and review the resulting lockfile.

## Where changes belong

| Area | Files |
| --- | --- |
| Controller commands, credentials and cost limits | `src/lab/cli.py`, `auth.py`, `supervisor.py` |
| Task selection and deployed snapshot | `src/lab/config.py`, `bootstrap.py`, `worker.py` |
| Checkpoint and task contracts | `src/lab/storage.py`, `runtime.py` |
| SwanLab and remote hardware | `src/lab/tracking.py`, `relay.py`, `monitor.py` |
| Optional workloads | `examples/` |

Keep task-specific frameworks out of controller imports. When changing recovery behavior, describe the failure you simulated and how you checked the restored state. For a change to a public command or setting, update both [English](README.md) and [简体中文](README.zh-CN.md) documentation.

Do not rent instances, publish artifacts or upload user data as part of CI. Mark paid or destructive steps clearly in any manual reproduction instructions.
