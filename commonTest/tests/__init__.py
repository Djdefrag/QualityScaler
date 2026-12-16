"""Tests of the shared libraries (commonCore) and of commonTest itself: run `python -m unittest discover -s tests -t .` from the project folder."""

# Importing commonTest puts the sibling commonCore project on the import path.
from commonTest import common_core_project_path as COMMON_CORE_PROJECT_PATH

__all__ = ["COMMON_CORE_PROJECT_PATH"]
