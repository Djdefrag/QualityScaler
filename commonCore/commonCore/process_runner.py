"""Runs a processing orchestrator in a child process and relays its status messages to the UI."""

# Standard library imports
from dataclasses import dataclass

from multiprocessing import (
    Manager as multiprocessing_Manager,
    Process as multiprocessing_Process,
)

from threading import (
    Lock,
    Thread,
)

from queue import Empty

from time import sleep

from typing import (
    Any,
    Callable,
    Optional,
)

# Third-party library imports
from psutil import virtual_memory as psutil_virtual_memory

# Library imports
from .status import (
    CLOSE_APP_STATUS,
    COMPLETED_STATUS,
    ERROR_STATUS,
    STOP_STATUS,
    write_process_status,
)

from .system import (
    allow_sleep,
    kill_process_tree,
    prevent_sleep,
    show_notification,
)

# Frames queue size by free RAM: frames can be well over 100MB each, so an unbounded per-GB multiplier is unsafe.
FRAMES_QUEUE_SIZES = ((8, 30), (16, 50), (32, 100), (64, 150))  # (free RAM in GB below, queue size)
FRAMES_QUEUE_MAX_SIZE = 200
STOP_GRACE_SECONDS    = 5  # time the orchestrator gets to clean up before its process tree is killed


def get_frames_queue_size() -> int:
    free_ram_gb = psutil_virtual_memory().available / (1024 ** 3)
    for ram_limit_gb, queue_size in FRAMES_QUEUE_SIZES:
        if free_ram_gb < ram_limit_gb: return queue_size
    return FRAMES_QUEUE_MAX_SIZE


@dataclass(frozen=True)
class RunnerTexts:
    stopped: str
    error: str
    completed: str = "All files completed! :)"


@dataclass(frozen=True)
class RunnerHooks:
    """Callbacks of the app; all run on the UI thread (through `window.after`) except `on_completed`."""

    set_message: Callable[[str], None]
    restore_idle_ui: Callable[[], None]
    highlight_file: Callable[[int], None]  # 1-based number of the file being processed
    show_error: Callable[[str], None]
    on_completed: Callable[[], None]
    on_file_change: Optional[Callable[[], None]] = None  # a new file started after the previous one


class ProcessRunner:
    """Owns the child process, its queues and stop event, and the thread that follows its status."""

    def __init__(self, window: Any, app_name: str, logo_path: str, texts: RunnerTexts, hooks: RunnerHooks) -> None:
        self.window = window
        self.app_name = app_name
        self.logo_path = logo_path
        self.texts = texts
        self.hooks = hooks
        self.manager = multiprocessing_Manager()
        self.status_queue = self.manager.Queue(maxsize=1)
        self.frames_queue = self.manager.Queue(maxsize=get_frames_queue_size())
        self.stop_event = self.manager.Event()
        self.process: Optional[multiprocessing_Process] = None
        self._stop_lock = Lock()
        self._closing = False

    @property
    def is_running(self) -> bool:
        return self.process is not None

    def start(self, orchestrator: Callable, arguments: tuple) -> None:
        # The orchestrator receives (status queue, frames queue, stop event) followed by the app arguments.
        self.stop_event.clear()
        self._drain(self.status_queue)
        self._drain(self.frames_queue)

        self.process = multiprocessing_Process(target=orchestrator, args=(self.status_queue, self.frames_queue, self.stop_event, *arguments))
        self.process.start()

        Thread(target=self._follow_status, daemon=True).start()

    def stop(self) -> None:
        self.stop_event.set()

        # The orchestrator cleans up after itself on stop; the tree is killed only if it does not exit in time.
        with self._stop_lock:
            process, self.process = self.process, None
        if process is not None:
            process.join(timeout=STOP_GRACE_SECONDS)
            if process.is_alive(): kill_process_tree(process)

        self._drain(self.frames_queue)

        if not self._closing: write_process_status(self.status_queue, STOP_STATUS)
        self.stop_event.clear()

    def stop_in_background(self) -> None:
        # Stopping waits for the process and must not freeze the window.
        Thread(target=self.stop, daemon=True).start()

    def close(self) -> None:
        # Stops the process, then ends the status thread.
        self._closing = True
        self.stop()
        write_process_status(self.status_queue, CLOSE_APP_STATUS)

    def _drain(self, queue: Any) -> None:
        try:
            while not queue.empty(): queue.get_nowait()
        except Exception as e:
            print(f"[{self.app_name}] Warning clearing a process queue: {e}")

    def _show_message(self, message: str) -> None:
        self.window.after(0, lambda: self.hooks.set_message(message))

    def _next_status(self) -> Optional[str]:
        # Waits for a message; a process that died without reporting is turned into an error.
        while not self._closing:
            try:
                return self.status_queue.get(timeout=1)
            except Empty:
                process = self.process
                if process is not None and not process.is_alive():
                    return f"{ERROR_STATUS} The process ended unexpectedly (exit code {process.exitcode})"
        return None

    def _follow_status(self) -> None:
        # Runs in a worker thread: Tk widgets must only be touched through window.after.
        prevent_sleep()  # the sleep state is per thread: it must be set and cleared by the same one
        try:
            self._follow_status_loop()
        except Exception as e:
            print(f"[{self.app_name}] Warning: status follower stopped: {e}")
            try:
                self.window.after(0, self.hooks.restore_idle_ui)
            except Exception:
                pass
        finally:
            allow_sleep()

    def _follow_status_loop(self) -> None:
        hooks = self.hooks
        sleep(1)

        last_file_number = 0

        while True:
            actual_step = self._next_status()

            if actual_step is None or actual_step == CLOSE_APP_STATUS: break

            elif actual_step == STOP_STATUS:
                self._show_message(self.texts.stopped)
                self.window.after(0, hooks.restore_idle_ui)
                break

            elif actual_step == COMPLETED_STATUS:
                allow_sleep()
                self._show_message(self.texts.completed)
                hooks.on_completed()
                self.stop()
                self.window.after(0, hooks.restore_idle_ui)
                show_notification(self.app_name, self.texts.completed, self.logo_path)
                break

            elif actual_step.startswith(ERROR_STATUS):
                allow_sleep()
                self._show_message(self.texts.error)
                error_to_show = actual_step[len(ERROR_STATUS):].strip()
                self.window.after(0, lambda text = error_to_show: hooks.show_error(text))
                self.stop()
                self.window.after(0, hooks.restore_idle_ui)
                break

            else:
                self._show_message(actual_step)
                try:
                    file_number = int(actual_step.split('.')[0])
                except ValueError:
                    pass
                else:
                    if hooks.on_file_change is not None and last_file_number not in (0, file_number): self.window.after(0, hooks.on_file_change)
                    last_file_number = file_number
                    self.window.after(0, lambda number = file_number: hooks.highlight_file(number))

            sleep(0.25)
