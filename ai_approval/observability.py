import logging
import math
import re
import sys
import time
from contextlib import contextmanager
from uuid import uuid4


@contextmanager
def configure_logging(level: str = "INFO"):
    app = logging.getLogger("ai_approval")
    root = logging.getLogger()
    dependencies = [logging.getLogger(name) for name in ("pypdf", "openai", "httpx", "httpcore")]
    saved = {
        logger: (logger.handlers[:], logger.level, logger.propagate, logger.disabled)
        for logger in [root, app, *dependencies]
    }
    handler = logging.StreamHandler(sys.stderr)
    handler.setLevel(level)
    formatter = logging.Formatter(
        "%(asctime)s.%(msecs)03dZ %(levelname)s run_id=%(run_id)s %(name)s %(message)s",
        datefmt="%Y-%m-%dT%H:%M:%S",
        defaults={"run_id": uuid4().hex},
    )
    formatter.converter = time.gmtime
    handler.setFormatter(formatter)
    # SDK/PDF diagnostics can contain bodies, credentials or filenames even at DEBUG.
    root.handlers = [logging.NullHandler()]
    for logger in dependencies:
        logger.handlers = [logging.NullHandler()]
        logger.propagate = False
    app.handlers = [handler]
    app.setLevel(level)
    app.propagate = False
    app.disabled = False
    try:
        yield
    finally:
        for logger, (handlers, old_level, propagate, disabled) in saved.items():
            logger.handlers = handlers
            logger.setLevel(old_level)
            logger.propagate = propagate
            logger.disabled = disabled
        handler.close()


def safe_token(value) -> str:
    if (
        isinstance(value, str)
        and re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.:/-]{0,127}", value)
        and not value.lower().startswith(("sk-", "sess-"))
    ):
        return value
    return "unavailable"


def safe_request_id(value) -> str:
    if isinstance(value, str) and re.fullmatch(r"req_[A-Za-z0-9_-]{1,120}", value):
        return value
    return "unavailable"


def safe_source_id(value) -> str:
    if isinstance(value, str) and re.fullmatch(r"source_[1-9][0-9]*", value):
        return value
    return "unavailable"


def safe_count(value):
    return value if type(value) is int and value >= 0 else "unavailable"


def safe_timeout(value):
    if type(value) in (int, float) and math.isfinite(value) and value > 0:
        return value
    return "unavailable"


def reference_ids(references) -> str:
    return (
        ",".join(f"{safe_source_id(ref.source_id)}:{safe_count(ref.page)}" for ref in references)
        or "none"
    )
