"""Runs an app's orchestrator in a child process with the queues and stop event the apps use."""

# Standard library imports
from dataclasses import dataclass

from multiprocessing import (
    Manager as multiprocessing_Manager,
    Process as multiprocessing_Process,
)

from queue import Empty

from time import perf_counter

from typing import (
    Any,
    Callable,
    Optional,
)

# Library imports
from commonCore.status import (
    COMPLETED_STATUS,
    ERROR_STATUS,
)

FRAMES_QUEUE_SIZE = 50
POLL_SECONDS      = 0.05


@dataclass(frozen=True)
class RunQueues:
    # The three objects every orchestrator receives; apps map them to their own argument names.
    status: Any
    frames: Any
    stop:   Any


@dataclass(frozen=True)
class RunResult:
    final_status: str  # "Completed", "Error ..." or "" when the process ended without a result
    elapsed:      float

    @property
    def completed(self) -> bool:
        return self.final_status.startswith(COMPLETED_STATUS)


def run_to_completion(
        target:       Callable[..., None],
        build_kwargs: Callable[[RunQueues], dict],
        on_tick:      Optional[Callable[[int, float, str], None]] = None,
        ) -> RunResult:

    """Runs `target(**build_kwargs(queues))` in a process until it reports a final status; `on_tick(pid, seconds, status)` is called on every poll."""

    manager = multiprocessing_Manager()
    queues  = RunQueues(manager.Queue(maxsize=1), manager.Queue(maxsize=FRAMES_QUEUE_SIZE), manager.Event())
    process = multiprocessing_Process(target = target, kwargs = build_kwargs(queues))

    start = perf_counter()
    process.start()
    final_status = ""
    try:
        while True:
            try:
                status = queues.status.get(timeout = POLL_SECONDS)
            except Empty:
                status = ""
            if on_tick is not None: on_tick(process.pid, perf_counter() - start, status)
            if status.startswith((COMPLETED_STATUS, ERROR_STATUS)):
                final_status = status
                break
            if not status and not process.is_alive(): break
    finally:
        elapsed = perf_counter() - start
        process.join(timeout = 30)
        if process.is_alive(): process.kill()
        manager.shutdown()

    return RunResult(final_status, elapsed)
