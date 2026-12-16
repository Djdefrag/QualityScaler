"""Tests of commonTest itself: the shared test kit, the orchestrator runner and the benchmark helpers."""

from contextlib import redirect_stdout
from io import StringIO
from os import listdir as os_listdir
from os.path import join as os_path_join
from shutil import copyfile
from time import sleep
from types import SimpleNamespace
from unittest import (
    TestCase,
    skipUnless,
)
from dataclasses import dataclass

from commonCore.preferences import (
    read_preferences_file,
    saved_option,
    write_preferences_file,
)
from commonCore.status import write_process_status
from commonTest.benchmark import (
    IN_MEMORY,
    ON_DISK,
    BenchmarkApp,
    PipelineCase,
    parse_case,
    probe_video,
    run_pipelines,
)
from commonTest.clips import (
    create_source_clip,
    describe_video,
)
from commonTest.contracts import PreferencesContract
from commonTest.runner import run_to_completion
from commonTest.support import (
    InternationalTemporaryDirectory,
    find_ffmpeg,
)

FFMPEG_EXE_PATH = find_ffmpeg()


def report_orchestrator(process_status_q, video_frames_and_info_q, event_stop, messages) -> None:
    # Module level so that it can be pickled by the child process.
    for message in messages:
        write_process_status(process_status_q, message)
        sleep(0.2)

def copy_clip_orchestrator(process_status_q, video_frames_and_info_q, event_stop, source, output_folder) -> None:
    write_process_status(process_status_q, "1. Upscaling video 50%")
    sleep(0.2)
    copyfile(source, os_path_join(output_folder, "result.mp4"))
    write_process_status(process_status_q, "Completed")


class RunnerTests(TestCase):

    def run_messages(self, messages: list[str], on_tick=None):
        return run_to_completion(report_orchestrator, lambda queues: dict(process_status_q=queues.status, video_frames_and_info_q=queues.frames, event_stop=queues.stop, messages=messages), on_tick)

    def test_completed_run(self) -> None:
        seen = []
        result = self.run_messages(["1. Upscaling video", "Completed"], lambda pid, seconds, status: seen.append(status))
        self.assertTrue(result.completed)
        self.assertEqual(result.final_status, "Completed")
        self.assertIn("1. Upscaling video", seen)
        self.assertGreater(result.elapsed, 0)

    def test_error_run_keeps_the_message(self) -> None:
        result = self.run_messages(["Error disk full"])
        self.assertFalse(result.completed)
        self.assertEqual(result.final_status, "Error disk full")

    def test_a_process_that_ends_without_a_result(self) -> None:
        result = self.run_messages([])
        self.assertFalse(result.completed)
        self.assertEqual(result.final_status, "")


class BenchmarkHelperTests(TestCase):

    def test_case_names(self) -> None:
        self.assertEqual(parse_case("disk:x264", "h264_nvenc"), PipelineCase(ON_DISK, 1, "x264"))
        self.assertEqual(parse_case("mem4:hw", "h264_nvenc"), PipelineCase(IN_MEMORY, 4, "h264_nvenc"))
        self.assertEqual(parse_case("disk2:x265", "h264_nvenc"), PipelineCase(ON_DISK, 2, "x265"))

    def test_invalid_case_name(self) -> None:
        for invalid in ("cloud:hw", "mem:", "disk"):
            with self.assertRaises(ValueError): parse_case(invalid, "h264_nvenc")


@skipUnless(FFMPEG_EXE_PATH is not None, "ffmpeg.exe not found")
class ClipAndBenchmarkTests(TestCase):

    @classmethod
    def setUpClass(cls) -> None:
        cls.folder = InternationalTemporaryDirectory()
        cls.addClassCleanup(cls.folder.cleanup)
        cls.clip = create_source_clip(FFMPEG_EXE_PATH, cls.folder.name, seconds=1, size="64x64")

    def test_source_clip_has_video_audio_and_subtitles(self) -> None:
        summary = describe_video(FFMPEG_EXE_PATH, self.clip)
        self.assertEqual(summary.frames, 24)
        self.assertTrue(summary.has_audio)
        self.assertTrue(summary.has_subtitles)
        self.assertEqual(probe_video(self.clip)[2], "64x64")

    def test_pipeline_report_lists_every_case_and_the_quality_comparison(self) -> None:
        app = BenchmarkApp(
            orchestrator=copy_clip_orchestrator, ffmpeg_path=FFMPEG_EXE_PATH, hardware_codec="h264_nvenc",
            build_kwargs=lambda case, folder, queues: dict(process_status_q=queues.status, video_frames_and_info_q=queues.frames, event_stop=queues.stop, source=self.clip, output_folder=folder),
        )
        report = StringIO()
        with redirect_stdout(report):
            run_pipelines(app, self.clip, ["disk:hw", "mem2:hw"])
        text = report.getvalue()
        self.assertIn("disk:hw", text)
        self.assertIn("mem2:hw", text)
        self.assertIn("PSNR", text)
        self.assertEqual(os_listdir(self.folder.name).count("result.mp4"), 0)


@dataclass
class FakePreferences:
    zoom:        str = "100%"
    output_path: str = "same"

ZOOMS = ["50%", "100%", "----", "150%"]
fake_preferences_module = SimpleNamespace(USER_PREFERENCE_PATH="")

def load_fake_preferences() -> FakePreferences:
    data = read_preferences_file(fake_preferences_module.USER_PREFERENCE_PATH)
    if data is None: return FakePreferences()
    return FakePreferences(saved_option(data, "default_zoom", ZOOMS, "100%"), data.get("default_output_path", "same"))

def save_fake_preferences(preferences: FakePreferences) -> None:
    write_preferences_file(fake_preferences_module.USER_PREFERENCE_PATH, {"default_zoom": preferences.zoom, "default_output_path": preferences.output_path})

fake_preferences_module.load_user_preferences = load_fake_preferences
fake_preferences_module.save_user_preferences = save_fake_preferences


class PreferencesContractSelfTest(PreferencesContract, TestCase):
    # A correct implementation passes the contract: this proves that the hooks and tests work.
    preferences_module = fake_preferences_module
    preferences_class = FakePreferences
    customized_values = {"zoom": "150%"}
    invalid_json = {"default_zoom": "999%"}
    invalid_attributes = ("zoom",)
