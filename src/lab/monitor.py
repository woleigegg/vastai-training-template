"""Process-local hardware samples in the current SwanLab run's custom charts."""

import logging
import os
import re
import time
from contextlib import contextmanager, suppress
from threading import Event, Thread

from .runtime import Run

logger = logging.getLogger(__name__)
MIB = 1024**2


def _devices(nvml):
    """Use logical slot numbers, including when CUDA_VISIBLE_DEVICES reorders GPUs."""
    visible = os.getenv("CUDA_VISIBLE_DEVICES")
    if visible is None:
        visible = ",".join(map(str, range(nvml.nvmlDeviceGetCount())))
    for slot, token in enumerate(visible.split(",")):
        token = token.strip()
        if not token or token == "-1":
            break
        try:
            if token.isdecimal():
                handle = nvml.nvmlDeviceGetHandleByIndex(int(token))
            else:
                handle = nvml.nvmlDeviceGetHandleByUUID(token)
            name = nvml.nvmlDeviceGetName(handle)
            label = re.sub(r"[^A-Za-z0-9]+", "_", name).strip("_")
            yield slot, label, handle
        except nvml.NVMLError as exc:
            logger.warning("GPU %s 无法采样: %s", slot, exc)


@contextmanager
def _gpu_readers():
    try:
        import pynvml as nvml
    except ImportError:
        logger.warning("缺少 nvidia-ml-py，仅采集 CPU 和内存")
        yield None, []
        return

    try:
        nvml.nvmlInit()
    except nvml.NVMLError as exc:
        logger.warning("NVML 不可用，仅采集 CPU 和内存: %s", exc)
        yield None, []
        return
    try:
        devices = []
        with suppress(nvml.NVMLError):
            devices = list(_devices(nvml))
        yield nvml, devices
    finally:
        nvml.nvmlShutdown()


def _sample_gpu(frame, group, nvml, slot, name, handle):
    common = f"hardware/gpu{slot}"
    device = f"{group}/gpu{slot}_{name}"
    # Power and temperature may be unavailable independently on rented GPUs.
    with suppress(nvml.NVMLError):
        frame[f"{common}_util_pct"] = nvml.nvmlDeviceGetUtilizationRates(handle).gpu
    with suppress(nvml.NVMLError):
        memory = nvml.nvmlDeviceGetMemoryInfo(handle)
        if memory.total:
            frame[f"{common}_vram_pct"] = memory.used * 100 / memory.total
            frame[f"{device}_vram_mib"] = memory.used / MIB
            frame[f"{device}_capacity_mib"] = memory.total / MIB
    with suppress(nvml.NVMLError):
        frame[f"{device}_power_w"] = nvml.nvmlDeviceGetPowerUsage(handle) / 1000
    with suppress(nvml.NVMLError):
        frame[f"{device}_temperature_c"] = nvml.nvmlDeviceGetTemperature(
            handle, nvml.NVML_TEMPERATURE_GPU
        )


def _collect(tracker, run: Run, interval: float, stop: Event):
    import psutil

    machine = os.getenv("LAB_MACHINE_ID", "")
    instance = os.getenv("LAB_INSTANCE_ID", "")
    host = f"M{machine}" if machine else (f"I{instance}" if instance else "local")
    group = f"hardware_{host}"
    identity = {}
    if machine.isdecimal():
        identity["hardware/machine_id"] = int(machine)
    if instance.isdecimal():
        identity["hardware/instance_id"] = int(instance)
    # Let SwanLab use Step. Explicit _relative_time can leave an empty chart in the web UI.
    tracker.define_metric("hardware/*", section_name="Hardware")
    tracker.define_metric(f"{group}/*", section_name=f"Hardware {host}")
    process = psutil.Process()
    initial = previous = psutil.net_io_counters()
    last = time.monotonic()
    with _gpu_readers() as (nvml, devices):
        psutil.cpu_percent()  # Prime the per-thread baseline before the first sample.
        stop.wait(0.1)
        while True:
            ram = psutil.virtual_memory()
            io = psutil.net_io_counters()
            now = time.monotonic()
            frame = {
                **identity,
                "hardware/train_step": run.progress_step,
                "hardware/cpu_pct": psutil.cpu_percent(),
                "hardware/ram_pct": ram.percent,
                "hardware/disk_free_gib": psutil.disk_usage(".").free / 1024**3,
                "hardware/received_gib": (io.bytes_recv - initial.bytes_recv) / 1024**3,
                "hardware/sent_gib": (io.bytes_sent - initial.bytes_sent) / 1024**3,
                f"{group}/process_rss_mib": process.memory_info().rss / MIB,
                f"{group}/ram_capacity_mib": ram.total / MIB,
            }
            if now > last:
                frame["hardware/download_mib_s"] = (
                    (io.bytes_recv - previous.bytes_recv) / MIB / (now - last)
                )
                previous, last = io, now
            for gpu in devices:
                _sample_gpu(frame, group, nvml, *gpu)
            # Let SwanLab advance its resumed counter. Task metrics use explicit steps.
            tracker.log(frame)
            if stop.wait(interval):
                return


@contextmanager
def monitor_hardware(tracker, run: Run, config: dict):
    """Start fresh on every worker, including after cold recovery on a new machine."""
    if not config.get("enabled", True):
        yield
        return
    stop = Event()

    def sample():
        try:
            _collect(tracker, run, config.get("interval_seconds", 5), stop)
        except Exception:
            logger.exception("硬件监控已停止，训练继续")

    thread = Thread(target=sample, name="lab-hardware", daemon=True)
    thread.start()
    try:
        yield
    finally:
        stop.set()
        thread.join(timeout=5)
        if thread.is_alive():
            logger.warning("硬件监控退出超时")
