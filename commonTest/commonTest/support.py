"""Fixtures shared by the tests: international paths, a status queue, the opt-in switch for slow tests and FFmpeg lookup."""

# Standard library imports
from os import environ as os_environ

from os.path import (
    abspath as os_path_abspath,
    dirname as os_path_dirname,
    exists  as os_path_exists,
    join    as os_path_join,
)

from queue import Empty

from tempfile import TemporaryDirectory

from typing import Optional

from unittest import skipUnless

# Folder name with accents, CJK, emoji and an apostrophe: every path in the apps must survive it.
INTERNATIONAL_FOLDER_NAME = "Prova àè 日本語 😀 D'Angelo"

SLOW_TESTS_VARIABLE  = "COMMONTEST_SLOW"
FFMPEG_PATH_VARIABLE = "FFMPEG_PATH"
SIBLING_APPS         = ("QualityScaler", "FluidFrames")

# Real-model tests (GPU, seconds each) run only when asked: set COMMONTEST_SLOW=1.
slow_test = skipUnless(os_environ.get(SLOW_TESTS_VARIABLE) == "1", f"set {SLOW_TESTS_VARIABLE}=1 to run the real-model tests")


class InternationalTemporaryDirectory(TemporaryDirectory):
    """Temporary directory whose name contains international characters."""

    def __init__(self) -> None:
        super().__init__(suffix=INTERNATIONAL_FOLDER_NAME)


class FakeStatusQueue:
    """Single-slot status queue like the apps', without multiprocessing."""

    def __init__(self) -> None:
        self.items: list[str] = []

    def empty(self) -> bool:
        return not self.items

    def get(self, timeout: Optional[float] = None) -> str:
        return self.get_nowait()

    def get_nowait(self) -> str:
        if not self.items: raise Empty
        return self.items.pop(0)

    def put(self, item: str) -> None:
        self.items.append(item)

    def put_nowait(self, item: str) -> None:
        self.put(item)

    def last(self) -> str:
        return self.items[-1] if self.items else ""


def find_ffmpeg() -> Optional[str]:
    # FFMPEG_PATH, or the ffmpeg.exe bundled by a sibling app (Dev\<App>\Assets), or None.
    configured = os_environ.get(FFMPEG_PATH_VARIABLE)
    if configured and os_path_exists(configured): return configured

    projects_folder = os_path_dirname(os_path_dirname(os_path_dirname(os_path_abspath(__file__))))
    for app_folder in SIBLING_APPS:
        candidate = os_path_join(projects_folder, app_folder, "Assets", "ffmpeg.exe")
        if os_path_exists(candidate): return candidate
    return None
