"""Status messages exchanged between a processing process and the UI."""

# Standard library imports
from multiprocessing import Queue as multiprocessing_Queue

from queue import (
    Empty,
    Full,
)


COMPLETED_STATUS = "Completed"
ERROR_STATUS     = "Error"
STOP_STATUS      = "Stop"
CLOSE_APP_STATUS = "CloseApp"


def write_process_status(process_status_q: multiprocessing_Queue, step: str) -> None:
    # The queue keeps only the latest message; non-blocking calls cannot hang when the reader empties it concurrently.
    for _ in range(3):
        try:
            while True: process_status_q.get_nowait()
        except Empty:
            pass
        try:
            process_status_q.put_nowait(f"{step}")
            return
        except Full:
            continue
