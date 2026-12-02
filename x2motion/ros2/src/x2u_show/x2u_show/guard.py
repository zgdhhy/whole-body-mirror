"""Keep a show process either working or gone, never half alive.

On Humble an exception in any callback leaves ``Executor.spin()`` (MultiThreadedExecutor re-raises it from the
callback's future), so the node stops answering while its process lives on and launch never respawns it.
``spin`` logs a callback's exception and goes on spinning; ``vital`` runs a thread the process cannot do without
(the executor, the compute end's loop, the robot's clock) and exits the process (``EXIT_CODE``, so launch's
``respawn`` starts it again) when that thread ends while the process is not stopping.

No policy_arena import here: tests use it with rclpy alone.
"""

from __future__ import annotations

import os
import sys
import threading
import time
import traceback
from collections.abc import Callable

from rclpy.executors import ExternalShutdownException, ShutdownException

EXIT_CODE = 3
REPEAT_S = 10.0  # the same callback error is logged with its traceback once, then counted this often


class _Errors:
    def __init__(self, logger):
        self.logger = logger
        self.seen: dict[str, list] = {}  # key -> [count since last log, last log time]

    def __call__(self, exc: BaseException) -> None:
        key = f"{type(exc).__name__}: {exc}"
        now = time.monotonic()
        entry = self.seen.get(key)
        if entry is None:
            if len(self.seen) > 100:
                self.seen.clear()
            self.seen[key] = [0, now]
            text = "".join(traceback.format_exception(type(exc), exc, exc.__traceback__))
            self.logger.error(f"a callback raised (the node goes on): {text.rstrip()}")
            return
        entry[0] += 1
        if now - entry[1] >= REPEAT_S:
            self.logger.error(f"a callback raised {entry[0]} more time(s) in {now - entry[1]:.0f} s: {key}")
            entry[:] = [0, now]


def spin(executor, logger) -> None:
    """``executor.spin()`` that survives exceptions in callbacks (logged); returns when the executor or its context
    is shut down."""
    errors = _Errors(logger)
    while executor.context.ok() and not getattr(executor, "_is_shutdown", False):
        try:
            executor.spin_once(timeout_sec=0.5)
        except (ExternalShutdownException, ShutdownException):
            return
        except Exception as exc:  # noqa: BLE001  a callback's: the entity is ready again (rclpy re-arms it)
            errors(exc)


def vital(target: Callable[[], None], name: str, logger, stopping: Callable[[], bool],
          exit_fn: Callable[[int], None] = os._exit) -> threading.Thread:
    """A started daemon thread running ``target``; when it returns or raises while ``stopping()`` is false, the
    process exits with ``EXIT_CODE`` (``os._exit``: the other threads may hold locks a clean exit would wait on)."""

    def run() -> None:
        try:
            target()
        except BaseException as exc:  # noqa: BLE001
            if stopping():
                return
            text = "".join(traceback.format_exception(type(exc), exc, exc.__traceback__)).rstrip()
            why = f"raised: {text}"
        else:
            if stopping():
                return
            why = "ended"
        try:
            logger.fatal(f"{name} {why}; exiting ({EXIT_CODE}) so launch starts this process again")
        except Exception:  # noqa: BLE001  the logger may be gone with the context
            print(f"[x2u_show] {name} {why}; exiting ({EXIT_CODE})", file=sys.stderr, flush=True)
        sys.stderr.flush()
        exit_fn(EXIT_CODE)

    thread = threading.Thread(target=run, name=name, daemon=True)
    thread.start()
    return thread
