"""Windows power, notification, work folder and process helpers."""

# Standard library imports
import sys

from multiprocessing import Process as multiprocessing_Process

from os import makedirs as os_makedirs

from os.path import (
    exists as os_path_exists,
    join   as os_path_join,
)

from shutil import rmtree as remove_directory

if sys.platform == "win32":
    from winotify import Notification as winotify_Notification
    from win32api import SetFileAttributes as win32_SetFileAttributes
    from win32con import (
        FILE_ATTRIBUTE_NOT_CONTENT_INDEXED as win32_FILE_ATTRIBUTE_NOT_CONTENT_INDEXED,
        FILE_ATTRIBUTE_SYSTEM              as win32_FILE_ATTRIBUTE_SYSTEM,
        FILE_ATTRIBUTE_HIDDEN              as win32_FILE_ATTRIBUTE_HIDDEN,
    )

# Third-party library imports
from psutil import (
    Error         as psutil_Error,
    NoSuchProcess as psutil_NoSuchProcess,
    Process       as psutil_Process,
)


def create_work_directory(directory: str) -> None:
    # Fresh folder for thousands of temporary frames, hidden from Windows search indexing.
    if os_path_exists(directory): remove_directory(directory)
    os_makedirs(directory, mode=0o777)
    if sys.platform != "win32": return

    desktop_ini = os_path_join(directory, "desktop.ini")
    attributes  = win32_FILE_ATTRIBUTE_NOT_CONTENT_INDEXED
    try:
        with open(desktop_ini, "w", encoding="utf-8") as ini_file: ini_file.write("[.ShellClassInfo]\nNoIndexing=1\n")
        win32_SetFileAttributes(desktop_ini, win32_FILE_ATTRIBUTE_HIDDEN)
        attributes |= win32_FILE_ATTRIBUTE_SYSTEM  # makes Windows read desktop.ini
    except Exception as e:
        print(f"[commonCore] Warning: could not hide the work folder files: {e}")

    # SetFileAttributes replaces the attributes, so every flag is set with a single call
    try:
        win32_SetFileAttributes(directory, attributes)
    except Exception as e:
        print(f"[commonCore] Warning: could not exclude the folder from indexing: {e}")


def prevent_sleep() -> None:
    # Keep Windows from sleeping while a batch is running (doesn't force the display to stay on).
    if sys.platform != "win32": return
    import ctypes
    try:
        ES_CONTINUOUS      = 0x80000000
        ES_SYSTEM_REQUIRED = 0x00000001
        ctypes.windll.kernel32.SetThreadExecutionState(ES_CONTINUOUS | ES_SYSTEM_REQUIRED)
    except Exception as e:
        print(f"[commonCore] Warning: could not prevent system sleep: {e}")

def allow_sleep() -> None:
    if sys.platform != "win32": return
    import ctypes
    try:
        ES_CONTINUOUS = 0x80000000
        ctypes.windll.kernel32.SetThreadExecutionState(ES_CONTINUOUS)
    except Exception as e:
        print(f"[commonCore] Warning: could not restore system sleep state: {e}")

def show_notification(app_name: str, message: str, icon_path: str) -> None:
    # Windows toast so the user gets pinged even if the app isn't in focus.
    if sys.platform != "win32": return
    try:
        winotify_Notification(app_id = app_name, title = app_name, msg = message, icon = icon_path).show()
    except Exception as e:
        print(f"[commonCore] Warning: could not show system notification: {e}")

def kill_process_tree(process: multiprocessing_Process) -> None:
    # kill() alone leaves the process's children (AI workers, FFMPEG) running.
    try:
        children = psutil_Process(process.pid).children(recursive = True)
    except psutil_Error:
        children = []

    for child in children:
        try: child.kill()
        except psutil_NoSuchProcess: pass
        except psutil_Error as e: print(f"[commonCore] Warning: could not kill process {child.pid}: {e}")
    process.kill()
    process.join(timeout = 5)
