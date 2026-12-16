"""Tests of the ordered, memory-bounded staged pipeline used by the in-memory video path."""

from random import random as random_float
from threading import active_count as threading_active_count
from time import (
    perf_counter,
    sleep,
)
from unittest import TestCase

from commonCore.pipeline import (
    WorkerProcess,
    process_in_order,
)


def never_stop() -> bool:
    return False


def slow(function):
    def run(value):
        sleep(0.01)
        return function(value)
    return run


class Multiplier:
    """Worker-process target: module level so that it can be pickled."""

    def __init__(self, factor: int) -> None:
        self.factor = factor

    def AI_orchestration(self, first: int, second: int) -> list[int]:
        if first < 0: raise ValueError("negative input")
        return [first * self.factor, second * self.factor]


class WorkerProcessTests(TestCase):

    def test_arguments_and_results_cross_the_process_boundary(self) -> None:
        worker = WorkerProcess(Multiplier, {"factor": 3})
        try:
            self.assertEqual(worker(2, 5), [6, 15])
            self.assertEqual(worker(4, 1), [12, 3])
        finally:
            worker.close()

    def test_worker_error_reaches_the_caller_and_the_worker_keeps_working(self) -> None:
        worker = WorkerProcess(Multiplier, {"factor": 2})
        try:
            with self.assertRaisesRegex(RuntimeError, "negative input"):
                worker(-1, 0)
            self.assertEqual(worker(1, 1), [2, 2])
        finally:
            worker.close()

    def test_closing_ends_the_process(self) -> None:
        worker = WorkerProcess(Multiplier, {"factor": 1})
        process = worker.process
        worker.close()
        self.assertFalse(process.is_alive())


class OrderTests(TestCase):

    def test_results_keep_the_input_order_with_several_workers(self) -> None:
        def double(value):
            sleep(random_float() * 0.005)
            return value * 2

        def increment(value):
            sleep(random_float() * 0.005)
            return value + 1

        result = list(process_in_order([[double] * 4, [increment] * 3], range(120), 10, never_stop))
        self.assertEqual(result, [value * 2 + 1 for value in range(120)])

    def test_empty_source_and_a_single_slot_complete(self) -> None:
        self.assertEqual(list(process_in_order([[lambda value: value]], iter([]), 4, never_stop)), [])
        self.assertEqual(list(process_in_order([[lambda value: value]], range(20), 1, never_stop)), list(range(20)))


class MemoryTests(TestCase):

    def test_the_reader_never_runs_far_ahead_of_a_slow_consumer(self) -> None:
        produced = []

        def source():
            for value in range(60):
                produced.append(value)
                yield value

        max_ahead = 0
        for consumed, _ in enumerate(process_in_order([[lambda value: value]], source(), 5, never_stop), start=1):
            sleep(0.005)
            max_ahead = max(max_ahead, len(produced) - consumed)
        self.assertLessEqual(max_ahead, 5)


class ErrorTests(TestCase):

    def test_worker_error_reaches_the_caller_and_stops_the_threads(self) -> None:
        threads_before = threading_active_count()

        def fail_on_seven(value):
            if value == 7: raise ValueError("bad frame 7")
            return value

        with self.assertRaisesRegex(ValueError, "bad frame 7"):
            list(process_in_order([[fail_on_seven] * 2], range(50), 6, never_stop))
        sleep(0.3)
        self.assertEqual(threading_active_count(), threads_before)

    def test_source_error_reaches_the_caller(self) -> None:
        def broken_source():
            yield 1
            yield 2
            raise OSError("decode error")

        with self.assertRaisesRegex(OSError, "decode error"):
            list(process_in_order([[lambda value: value]], broken_source(), 4, never_stop))


class StopTests(TestCase):

    def test_closing_the_generator_stops_everything_quickly(self) -> None:
        threads_before = threading_active_count()
        generator = process_in_order([[slow(lambda value: value)] * 2], iter(range(10 ** 9)), 8, never_stop)
        self.assertEqual((next(generator), next(generator)), (0, 1))
        start = perf_counter()
        generator.close()
        self.assertLess(perf_counter() - start, 1.0)
        self.assertEqual(threading_active_count(), threads_before)

    def test_should_stop_ends_the_stream(self) -> None:
        stop = {"requested": False}
        generator = process_in_order([[slow(lambda value: value)]], iter(range(10 ** 9)), 4, lambda: stop["requested"])
        for count, _ in enumerate(generator):
            if count == 10: stop["requested"] = True
        self.assertLess(count, 40)
