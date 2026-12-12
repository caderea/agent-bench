"""Minimal logging: console + <exp>/run.log. Worker processes send records to the main process
through a queue so lines never interleave."""
from __future__ import annotations

import logging
import logging.handlers
import time
from pathlib import Path

FMT = "%(asctime)s %(levelname)-7s %(message)s"
# Libraries whose INFO lines (one per HTTP request, ...) would flood the progress log.
# openai>=3 sends requests through httpx2/httpcore2, which log under their own names.
# scienceworld logs "server running on port" with a bad format string (a "--- Logging error ---"
# traceback per worker) and py4j logs every callback-server start; both are INFO.
NOISY = ("botocore", "boto3", "urllib3", "httpx", "httpcore", "httpx2", "httpcore2", "openai",
         "transformers", "filelock", "scienceworld", "py4j")


def _quiet_noisy() -> None:
    for name in NOISY:
        logging.getLogger(name).setLevel(logging.WARNING)


def setup_main(log_file: Path) -> None:
    root = logging.getLogger()
    for h in list(root.handlers):
        root.removeHandler(h)
    root.setLevel(logging.INFO)
    log_file.parent.mkdir(parents=True, exist_ok=True)
    fmt = logging.Formatter(FMT, "%Y-%m-%d %H:%M:%S")
    for h in (logging.StreamHandler(), logging.FileHandler(log_file, encoding="utf-8")):
        h.setFormatter(fmt)
        root.addHandler(h)
    _quiet_noisy()


class _ToRoot(logging.Handler):
    def emit(self, record):
        for h in logging.getLogger().handlers:
            h.handle(record)


def start_listener(queue) -> logging.handlers.QueueListener:
    lst = logging.handlers.QueueListener(queue, _ToRoot())
    lst.start()
    return lst


def worker_init(queue) -> None:
    """ProcessPoolExecutor initializer: send every record to the main process."""
    root = logging.getLogger()
    for h in list(root.handlers):
        root.removeHandler(h)
    root.addHandler(logging.handlers.QueueHandler(queue))
    root.setLevel(logging.INFO)
    _quiet_noisy()


def fmt_eta(elapsed: float, done: int, total: int) -> str:
    if done >= total:
        return "0s"
    sec = elapsed / max(done, 1) * (total - done)
    return time.strftime("%H:%M:%S", time.gmtime(sec)) if sec < 86400 else f"{sec / 3600:.1f}h"
