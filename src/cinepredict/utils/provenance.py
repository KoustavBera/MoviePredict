"""Capture local source identity, hardware, and wall-clock timings."""

import hashlib
import os
import platform
from contextlib import contextmanager
from pathlib import Path
from time import perf_counter


def source_fingerprint() -> str:
    package = Path(__file__).resolve().parents[1]
    digest = hashlib.sha256()
    for path in sorted(package.rglob("*.py")):
        digest.update(path.relative_to(package).as_posix().encode("utf-8") + b"\0")
        digest.update(hashlib.sha256(path.read_bytes()).digest())
    return digest.hexdigest()


def machine() -> dict:
    memory = None
    if hasattr(os, "sysconf"):
        try:
            pages = os.sysconf("SC_PHYS_PAGES")
            page_size = os.sysconf("SC_PAGE_SIZE")
            if pages > 0 and page_size > 0:
                memory = pages * page_size
        except (OSError, ValueError):
            pass
    cpu = platform.processor()
    if not cpu or cpu == platform.machine():
        try:
            with Path("/proc/cpuinfo").open(encoding="utf-8") as stream:
                cpu = next((line.split(":", 1)[1].strip() for line in stream
                            if line.startswith("model name")), cpu)
        except OSError:
            pass
    return {
        "os": platform.platform(), "cpu_architecture": platform.machine(), "cpu_model": cpu or None,
        "logical_cpus": os.cpu_count(), "ram_bytes": memory,
    }


@contextmanager
def timed(timings: dict, stage: str):
    start = perf_counter()
    try:
        yield
    finally:
        timings[stage] = perf_counter() - start
