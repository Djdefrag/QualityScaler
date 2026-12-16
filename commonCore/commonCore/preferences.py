"""Reading and writing the user preference file (UTF-8 JSON)."""

# Standard library imports
from json import (
    load  as json_load,
    dumps as json_dumps,
)

from os import replace as os_replace

from os.path import exists as os_path_exists

from typing import (
    Callable,
    Optional,
    Sequence,
)


def preference_setter(preferences: object, name: str) -> Callable[[str], None]:
    # Setter for menus whose only effect is storing the chosen option.
    def set_option(selected_option: str) -> None: setattr(preferences, name, selected_option)
    return set_option

def parse_whole_number(value: object) -> Optional[int]:
    # Whole number typed by the user ("50", "50.0"); None when it is not a number.
    try:
        return int(float(str(value)))
    except (ValueError, OverflowError):
        return None

def read_preferences_file(file_path: str) -> Optional[dict]:
    # None when the file is missing or corrupted, so the app falls back to its defaults.
    if not os_path_exists(file_path): return None

    try:
        with open(file_path, "r", encoding="utf-8-sig") as json_file:
            json_data = json_load(json_file)
        if not isinstance(json_data, dict): raise ValueError("not a JSON object")
    except Exception as e:
        print(f"[commonCore] Preference file is corrupted ({e}), using the default values")
        return None

    return json_data

def write_preferences_file(file_path: str, preferences: dict) -> None:
    # Written to a temporary file first so an interrupted save never leaves a truncated preference file.
    temporary_path = f"{file_path}.tmp"
    with open(temporary_path, "w", encoding="utf-8") as preference_file:
        preference_file.write(json_dumps(preferences))
    os_replace(temporary_path, file_path)

def saved_option(preferences: dict, key: str, options: Sequence[str], default: str, separator: str = "----") -> str:
    # Values that are no longer valid menu entries fall back to the default.
    value = preferences.get(key, default)
    return value if value in options and value != separator else default
