"""Tests of the process runner: status relay, completion, errors and stop, with a real child process (slow)."""

from os import _exit as os_exit
from threading import Event
from time import sleep
from unittest import TestCase
from unittest.mock import patch

from commonCore.process_runner import (
    FRAMES_QUEUE_MAX_SIZE,
    ProcessRunner,
    RunnerHooks,
    RunnerTexts,
    get_frames_queue_size,
)
from commonCore.status import (
    COMPLETED_STATUS,
    ERROR_STATUS,
    write_process_status,
)
from commonTest.support import slow_test

WAIT_SECONDS = 20


def complete_after_two_files(status_queue, frames_queue, stop_event, label: str) -> None:
    # The queue holds one status and the watcher sleeps between reads, so each one is given time to be read.
    for file_number in (1, 2):
        write_process_status(status_queue, f"{file_number}. {label}")
        sleep(2)
    write_process_status(status_queue, COMPLETED_STATUS)


def fail(status_queue, frames_queue, stop_event) -> None:
    write_process_status(status_queue, f"{ERROR_STATUS} boom")


def run_until_stopped(status_queue, frames_queue, stop_event) -> None:
    write_process_status(status_queue, "1. Working")
    sleep(60)


def crash(status_queue, frames_queue, stop_event) -> None:
    os_exit(3)


class ImmediateWindow:
    """Stands in for the Tk window: runs the scheduled callbacks at once."""

    def after(self, delay: int, callback) -> None:
        callback()


@slow_test
class RunnerTests(TestCase):

    def setUp(self) -> None:
        self.events: list[tuple] = []
        self.finished = Event()
        hooks = RunnerHooks(
            set_message=lambda text: self.events.append(("message", text)),
            restore_idle_ui=lambda: (self.events.append(("idle",)), self.finished.set()),
            highlight_file=lambda number: self.events.append(("highlight", number)),
            show_error=lambda text: self.events.append(("error", text)),
            on_completed=lambda: self.events.append(("completed",)),
            on_file_change=lambda: self.events.append(("file change",)),
        )
        self.runner = ProcessRunner(ImmediateWindow(), "Test", "logo.png", RunnerTexts(stopped="Stopped", error="Failed"), hooks)
        self.addCleanup(self.runner.manager.shutdown)

    def wait_for_idle(self) -> None:
        self.assertTrue(self.finished.wait(WAIT_SECONDS), self.events)

    def test_completion_relays_progress_and_clears_the_process(self) -> None:
        with patch("commonCore.process_runner.show_notification") as notification:
            self.runner.start(complete_after_two_files, ("Working",))
            self.assertTrue(self.runner.is_running)
            self.wait_for_idle()
        self.assertFalse(self.runner.is_running)
        self.assertEqual([event for event in self.events if event[0] in ("highlight", "file change")], [("highlight", 1), ("file change",), ("highlight", 2)])
        self.assertEqual([event[0] for event in self.events if event[0] in ("completed", "idle")], ["completed", "idle"])
        self.assertIn(("message", "All files completed! :)"), self.events)
        notification.assert_called_once()

    def test_error_status_shows_the_error_text(self) -> None:
        self.runner.start(fail, ())
        self.wait_for_idle()
        self.assertIn(("message", "Failed"), self.events)
        self.assertIn(("error", "boom"), self.events)
        self.assertFalse(self.runner.is_running)

    def test_a_crashed_child_is_reported_as_an_error(self) -> None:
        self.runner.start(crash, ())
        self.wait_for_idle()
        self.assertIn(("message", "Failed"), self.events)
        self.assertTrue(any(event[0] == "error" and "exit code 3" in event[1] for event in self.events), self.events)
        self.assertFalse(self.runner.is_running)

    def test_stop_kills_the_child_and_restores_the_ui(self) -> None:
        self.runner.start(run_until_stopped, ())
        sleep(2)
        self.runner.stop_in_background()
        self.wait_for_idle()
        self.assertIn(("message", "Stopped"), self.events)
        self.assertFalse(self.runner.is_running)


class QueueSizeTests(TestCase):

    def test_size_grows_with_the_free_ram(self) -> None:
        sizes = []
        for free_gb in (4, 12, 24, 48, 128):
            with patch("commonCore.process_runner.psutil_virtual_memory") as memory:
                memory.return_value.available = free_gb * 1024 ** 3
                sizes.append(get_frames_queue_size())
        self.assertEqual(sizes, [30, 50, 100, 150, FRAMES_QUEUE_MAX_SIZE])
