"""Test and benchmark tools shared by the apps: fixtures, fakes, clips, contract tests, orchestrator runner and benchmark runner. Nothing here imports an app."""

import sys

from os.path import (
    abspath as os_path_abspath,
    dirname as os_path_dirname,
    join    as os_path_join,
)

# commonTest uses commonCore: make the sibling project importable when running from source.
common_core_project_path = os_path_join(os_path_dirname(os_path_dirname(os_path_dirname(os_path_abspath(__file__)))), "commonCore")
if common_core_project_path not in sys.path: sys.path.insert(0, common_core_project_path)
