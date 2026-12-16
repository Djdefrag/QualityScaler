"""Tests of the shared media helpers and of the preference file helpers."""

from contextlib import redirect_stdout
from io import StringIO
from os.path import (
    exists as os_path_exists,
    isdir  as os_path_isdir,
    join   as os_path_join,
)
from types import SimpleNamespace
from unittest import TestCase

import numpy

from commonCore.media import (
    calculate_time_to_complete_video,
    delete_file,
    image_read,
    image_write,
    resize_video_frame_to_target,
    sanitize_fps,
)
from commonCore.preferences import (
    parse_whole_number,
    preference_setter,
    read_preferences_file,
    saved_option,
    write_preferences_file,
)
from commonCore.system import create_work_directory

from commonTest.support import InternationalTemporaryDirectory


class NumbersTests(TestCase):

    def test_invalid_frame_rates_fall_back_to_30(self) -> None:
        for invalid in (0, -5, None, float("nan")):
            self.assertEqual(sanitize_fps(invalid), 30.0)
        self.assertEqual(sanitize_fps(23.976), 23.976)

    def test_time_left_format(self) -> None:
        self.assertEqual(calculate_time_to_complete_video(1, 59), "59s")
        self.assertEqual(calculate_time_to_complete_video(1, 3661), "01h01m01s")
        self.assertEqual(calculate_time_to_complete_video(1, 0), "")

    def test_time_left_never_shows_sixty_seconds(self) -> None:
        self.assertNotIn("60s", calculate_time_to_complete_video(0.5, 119))


class ImageFileTests(TestCase):

    def setUp(self) -> None:
        self.folder = InternationalTemporaryDirectory()
        self.addCleanup(self.folder.cleanup)
        self.image = numpy.random.default_rng(1).integers(0, 256, (12, 20, 3), dtype=numpy.uint8)

    def test_png_round_trip_in_an_international_folder(self) -> None:
        path = os_path_join(self.folder.name, "foto àè 日本語 😀.png")
        image_write(path, self.image, ".png")
        numpy.testing.assert_array_equal(image_read(path), self.image)

    def test_video_resize_returns_contiguous_bgr_at_target_size(self) -> None:
        gray_frame = numpy.arange(16, dtype=numpy.uint8).reshape((4, 4))
        resized_frame = resize_video_frame_to_target(gray_frame, 8, 8)
        self.assertEqual(resized_frame.shape, (8, 8, 3))
        self.assertTrue(resized_frame.flags.c_contiguous)
        self.assertTrue(numpy.array_equal(resized_frame[:, :, 0], resized_frame[:, :, 1]))

    def test_format_comes_from_the_file_name_when_no_extension_is_given(self) -> None:
        path = os_path_join(self.folder.name, "frame.png")
        image_write(path, self.image)
        numpy.testing.assert_array_equal(image_read(path), self.image)

    def test_explicit_extension_wins_over_the_file_name(self) -> None:
        path = os_path_join(self.folder.name, "frame.dat")
        image_write(path, self.image, ".png")
        numpy.testing.assert_array_equal(image_read(path), self.image)

    def test_delete_file_ignores_missing_files(self) -> None:
        path = os_path_join(self.folder.name, "gone.png")
        delete_file(path)
        image_write(path, self.image)
        delete_file(path)
        delete_file(path)


class WorkDirectoryTests(TestCase):

    def test_folder_is_recreated_empty_even_with_international_names(self) -> None:
        with InternationalTemporaryDirectory() as parent:
            folder = os_path_join(parent, "frames àè 日本語 😀")
            create_work_directory(folder)
            image_write(os_path_join(folder, "old.png"), numpy.zeros((4, 4, 3), numpy.uint8))
            create_work_directory(folder)
            self.assertFalse(os_path_exists(os_path_join(folder, "old.png")))
            self.assertTrue(os_path_isdir(folder))


class PreferencesFileTests(TestCase):

    def setUp(self) -> None:
        self.folder = InternationalTemporaryDirectory()
        self.addCleanup(self.folder.cleanup)
        self.path = os_path_join(self.folder.name, "preferences.json")

    def test_missing_file_gives_none(self) -> None:
        self.assertIsNone(read_preferences_file(self.path))

    def test_write_then_read_keeps_international_text(self) -> None:
        preferences = {"output": os_path_join(self.folder.name, "Çıktı 出力 😀"), "zoom": "125%"}
        write_preferences_file(self.path, preferences)
        self.assertEqual(read_preferences_file(self.path), preferences)

    def test_corrupted_or_unexpected_json_gives_none(self) -> None:
        for content in ("{not json", "[1, 2, 3]", ""):
            with open(self.path, "w", encoding="utf-8") as preference_file: preference_file.write(content)
            with redirect_stdout(StringIO()):
                self.assertIsNone(read_preferences_file(self.path), content)

    def test_saved_option_accepts_only_current_menu_entries(self) -> None:
        options = ["50%", "100%", "----", "150%"]
        self.assertEqual(saved_option({"zoom": "150%"}, "zoom", options, "100%"), "150%")
        self.assertEqual(saved_option({"zoom": "999%"}, "zoom", options, "100%"), "100%")
        self.assertEqual(saved_option({"zoom": "----"}, "zoom", options, "100%"), "100%")
        self.assertEqual(saved_option({}, "zoom", options, "100%"), "100%")

    def test_whole_number_accepts_decimals_and_rejects_text(self) -> None:
        self.assertEqual(parse_whole_number("50"), 50)
        self.assertEqual(parse_whole_number(" 12.9 "), 12)
        for value in ("", "abc", "nan", "inf", None):
            self.assertIsNone(parse_whole_number(value), value)

    def test_preference_setter_stores_the_option(self) -> None:
        preferences = SimpleNamespace(video_codec="x264")
        preference_setter(preferences, "video_codec")("h264_nvenc")
        self.assertEqual(preferences.video_codec, "h264_nvenc")
