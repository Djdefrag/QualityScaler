"""Ordered, memory-bounded staged pipeline and worker processes for streaming video frames."""

# Standard library imports
from typing import (
    Any,
    Callable,
    Iterable,
    Iterator,
)

from threading import (
    Event as thread_Event,
    Semaphore,
    Thread,
)

from queue import (
    Empty,
    Queue as thread_Queue,
)

from multiprocessing import (
    Process as multiprocessing_Process,
    Pipe    as multiprocessing_Pipe,
)

# Third-party library imports
from cv2 import setNumThreads as opencv_setNumThreads


class WorkerFailure:
    # Carries a worker's exception across a queue or a pipe.
    def __init__(self, exception: Exception) -> None:
        self.exception = exception

def process_in_order(
        stages:        list[list[Callable[[Any], Any]]],
        items:         Iterable[Any],
        max_in_flight: int,
        should_stop:   Callable[[], bool],
        ) -> Iterator[Any]:

    """Passes items through stages of worker threads and yields the results in input order, with bounded memory."""

    free_slots  = Semaphore(max_in_flight)
    abort_event = thread_Event()

    # queues[s] feeds stage s; the last one collects (index, result | WorkerFailure) and (None, total).
    queues = [thread_Queue() for _ in range(len(stages) + 1)]
    finished_q = queues[-1]

    def acquire_slot() -> bool:
        while not abort_event.is_set():
            if free_slots.acquire(timeout = 0.1): return True
        return False

    def read_items() -> None:
        index = 0
        try:
            iterator = iter(items)
            while True:
                # The slot is taken before reading, so no decoded item exists beyond max_in_flight
                if not acquire_slot(): return
                try:
                    item = next(iterator)
                except StopIteration:
                    free_slots.release()
                    break
                queues[0].put((index, item))
                index += 1
            finished_q.put((None, index))
        except Exception as exception:
            finished_q.put((index, WorkerFailure(exception)))

    def work(process: Callable[[Any], Any], source_q: thread_Queue, target_q: thread_Queue) -> None:
        while not abort_event.is_set():
            try:
                index, value = source_q.get(timeout = 0.1)
            except Empty:
                continue

            try:
                result = process(value)
            except Exception as exception:
                finished_q.put((index, WorkerFailure(exception)))
                return
            target_q.put((index, result))

    threads = [Thread(target = read_items, daemon = True)]
    for stage_index, stage_workers in enumerate(stages):
        for process in stage_workers:
            threads.append(Thread(target = work, args = (process, queues[stage_index], queues[stage_index + 1]), daemon = True))
    for thread in threads: thread.start()

    try:
        ready_results = {}
        next_index    = 0
        total_items   = None

        while total_items is None or next_index < total_items:
            if should_stop(): return

            try:
                index, value = finished_q.get(timeout = 0.1)
            except Empty:
                continue

            if isinstance(value, WorkerFailure): raise value.exception
            if index is None:
                total_items = value
                continue

            ready_results[index] = value
            while next_index in ready_results:
                yield ready_results.pop(next_index)
                free_slots.release()
                next_index += 1

    finally:
        abort_event.set()
        for thread in threads: thread.join(timeout = 30)

def worker_process_main(connection: Any, factory: Callable[..., Any], factory_arguments: dict, method_name: str) -> None:
    # DirectML is not thread-safe in one process, so each extra AI worker is a separate process.
    opencv_setNumThreads(1)
    method = getattr(factory(**factory_arguments), method_name)

    while True:
        try:
            call_arguments = connection.recv()
        except (EOFError, OSError):
            return  # the parent is gone

        if call_arguments is None: return
        try:
            result = method(*call_arguments)
        except Exception as exception:
            result = WorkerFailure(RuntimeError(str(exception)))

        try:
            connection.send(result)
        except OSError:
            return  # the parent is gone

class WorkerProcess:

    """Runs `factory(**factory_arguments).<method_name>(...)` in a child process; calling it blocks until the result comes back."""

    def __init__(self, factory: Callable[..., Any], factory_arguments: dict, method_name: str = "AI_orchestration") -> None:
        self.connection, child_connection = multiprocessing_Pipe()
        self.process = multiprocessing_Process(target = worker_process_main, args = (child_connection, factory, factory_arguments, method_name), daemon = True)
        self.process.start()
        child_connection.close()

    def __call__(self, *call_arguments: Any) -> Any:
        try:
            self.connection.send(call_arguments)
            result = self.connection.recv()
        except (EOFError, OSError) as exception:
            raise RuntimeError("A worker process stopped unexpectedly") from exception

        if isinstance(result, WorkerFailure): raise result.exception
        return result

    def close(self) -> None:
        try:
            self.connection.send(None)
        except (OSError, ValueError):
            pass
        self.process.join(timeout = 10)
        if self.process.is_alive(): self.process.kill()
        self.connection.close()
