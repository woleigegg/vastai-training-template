"""Worker launched in the selected template environment."""

import json
import os
from importlib import import_module
from pathlib import Path

from .config import check_id, read_config
from .monitor import monitor_hardware
from .runtime import Run
from .storage import Store
from .tracking import worker_tracker


def main():
    plan = json.loads(os.environ.pop("LAB_PLAN"))
    cfg = read_config(plan.get("task"))
    run_id = check_id(os.environ["LAB_RUN_ID"])
    store = Store(cfg["storage"]["repo"], run_id)
    tracker = worker_tracker(cfg, run_id, plan)
    try:
        run = Run(cfg, store, plan, Path(".lab/checkpoints"), tracker)
        module, function = cfg["job"]["entrypoint"].split(":")
        entry = getattr(import_module(module), function)
        print(f"Lab {run_id} | step={run.step} | checkpoint={run.resume_dir}", flush=True)
        with monitor_hardware(tracker, run, cfg.get("monitor", {})):
            run.prepare_inputs()
            entry(run)
            run.flush()
    except BaseException as exc:
        try:
            tracker.finish(state="crashed", error=type(exc).__name__)
        except Exception as tracking_error:  # noqa: BLE001 - preserve the original task error
            exc.add_note(f"SwanLab finish failed: {type(tracking_error).__name__}")
        raise
    tracker.finish()


if __name__ == "__main__":
    main()
