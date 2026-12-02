"""Apply the documented CPU experiment ceilings on the benchmark host."""

from contextlib import contextmanager
import signal
import sys
from time import perf_counter


def peak_rss_mib():
    try:
        import resource
    except ImportError:
        return None
    size = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return size / (1024**2 if sys.platform == "darwin" else 1024)


@contextmanager
def trial_limits(seconds, rss_mib, record):
    start = perf_counter()
    alarm = seconds is not None and hasattr(signal, "SIGALRM")

    def expired(*_):
        raise TimeoutError(f"Trial exceeded the {seconds}-second wall-time limit")

    if alarm:
        previous = signal.signal(signal.SIGALRM, expired)
        signal.setitimer(signal.ITIMER_REAL, seconds)
    try:
        yield
        if seconds is not None and perf_counter() - start > seconds:
            expired()
        peak = peak_rss_mib() if rss_mib is not None else None
        if peak is not None and peak > rss_mib:
            raise MemoryError(f"Process peak RSS {peak:.1f} MiB exceeded the {rss_mib} MiB limit")
    finally:
        if alarm:
            signal.setitimer(signal.ITIMER_REAL, 0)
            signal.signal(signal.SIGALRM, previous)
        if seconds is not None or rss_mib is not None:
            record["resources"] = {"wall_seconds": perf_counter() - start, "process_peak_rss_mib": peak_rss_mib()}
