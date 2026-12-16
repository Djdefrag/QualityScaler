"""Contract tests: behaviour every app must have, written once. Mix them into a TestCase and fill in the hooks."""

# Standard library imports
from contextlib import redirect_stdout

from io import StringIO

from json import dump as json_dump

from os.path import join as os_path_join

from unittest.mock import patch

# Library imports
from .support import InternationalTemporaryDirectory


class PreferencesContract:

    """Loading and saving the user preferences. Hooks: the preferences module (with `load_user_preferences`, `save_user_preferences` and
    `USER_PREFERENCE_PATH`), the preferences class, `customized_values` (non-default attributes), `invalid_json` (raw entries that are
    no longer valid menu values) with the `invalid_attributes` that must then fall back to their defaults, and `path_attribute`."""

    preferences_module = None
    preferences_class  = None
    customized_values: dict = {}
    invalid_json: dict = {}
    invalid_attributes: tuple = ()
    path_attribute = "output_path"

    def setUp(self) -> None:
        self.folder = InternationalTemporaryDirectory()
        self.addCleanup(self.folder.cleanup)
        self.path = os_path_join(self.folder.name, "preferences.json")
        patcher = patch.object(self.preferences_module, "USER_PREFERENCE_PATH", self.path)
        patcher.start()
        self.addCleanup(patcher.stop)

    def load(self):
        with redirect_stdout(StringIO()):  # a corrupted file prints a warning
            return self.preferences_module.load_user_preferences()

    def write_json(self, data: dict) -> None:
        with open(self.path, "w", encoding="utf-8") as preference_file: json_dump(data, preference_file)

    def test_missing_file_gives_the_defaults(self) -> None:
        self.assertEqual(self.load(), self.preferences_class())

    def test_save_and_load_round_trip(self) -> None:
        saved = self.preferences_class(**self.customized_values)
        self.assertNotEqual(saved, self.preferences_class())
        self.preferences_module.save_user_preferences(saved)
        self.assertEqual(self.load(), saved)

    def test_international_paths_survive(self) -> None:
        saved = self.preferences_class(**{self.path_attribute: os_path_join(self.folder.name, "Çıktı 出力 😀")})
        self.preferences_module.save_user_preferences(saved)
        self.assertEqual(getattr(self.load(), self.path_attribute), getattr(saved, self.path_attribute))

    def test_corrupted_or_unexpected_json_gives_the_defaults(self) -> None:
        for content in ("{not json", "[1, 2, 3]", ""):
            with open(self.path, "w", encoding="utf-8") as preference_file: preference_file.write(content)
            self.assertEqual(self.load(), self.preferences_class(), content)

    def test_values_that_are_no_longer_valid_fall_back_to_the_default(self) -> None:
        self.write_json(self.invalid_json)
        loaded, defaults = self.load(), self.preferences_class()
        for attribute in self.invalid_attributes:
            self.assertEqual(getattr(loaded, attribute), getattr(defaults, attribute), attribute)
