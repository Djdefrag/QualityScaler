"""Tests of the FFmpeg argument builders, output parsing and (when an ffmpeg.exe is found) real encodes."""

import sys
from io import BytesIO
from os.path import join as os_path_join
from queue import Queue as thread_Queue
from subprocess import (
    Popen as subprocess_Popen,
    run   as subprocess_run,
)
from threading import Event as threading_Event
from unittest import (
    TestCase,
    skipUnless,
)

from commonCore.ffmpeg_tools import (
    SUBTITLE_STREAM_PATTERN,
    VIDEO_QUALITY_ARGUMENTS,
    codecs_with_fallback,
    count_ffmpeg_frames,
    create_ffmpeg_error_lines,
    format_ffmpeg_error,
    get_subtitle_arguments,
    get_subtitle_streams,
    get_subprocess_startupinfo,
    get_video_output_arguments,
    run_ffmpeg_with_rawvideo_progress,
    start_ffmpeg_error_reader,
    stop_ffmpeg_process,
)
from commonTest.clips import (
    create_source_clip,
    run_ffmpeg,
)
from commonTest.support import (
    InternationalTemporaryDirectory,
    find_ffmpeg,
)

FFMPEG_EXE_PATH = find_ffmpeg()

FFMPEG_SUMMARY = """
  Stream #0:0(und): Video: h264 (High), yuv420p, 64x64, 10 fps
  Stream #0:1(eng): Audio: aac (LC), 44100 Hz, mono
  Stream #0:2(eng): Subtitle: subrip (default)
  Stream #0:3[0x1100](fra): Subtitle: hdmv_pgs_subtitle
  Stream #0:4: Subtitle: mov_text (tx3g / 0x67337874), 0 kb/s
"""


def arguments_after(arguments: list[str], flag: str) -> str:
    return arguments[arguments.index(flag) + 1]


class SubtitleTests(TestCase):

    def test_stream_pattern_reads_index_and_codec(self) -> None:
        self.assertEqual(SUBTITLE_STREAM_PATTERN.findall(FFMPEG_SUMMARY), [("2", "subrip"), ("3", "hdmv_pgs_subtitle"), ("4", "mov_text")])

    def test_mkv_keeps_every_subtitle_and_turns_mov_text_into_srt(self) -> None:
        arguments = get_subtitle_arguments([("2", "subrip"), ("3", "hdmv_pgs_subtitle"), ("4", "mov_text")], "out.mkv")
        self.assertEqual(arguments.count("-map"), 3)
        self.assertEqual([arguments_after(arguments, f"-c:s:{position}") for position in range(3)], ["copy", "copy", "srt"])

    def test_mp4_and_mov_keep_only_text_subtitles(self) -> None:
        for extension in (".mp4", ".MOV"):
            arguments = get_subtitle_arguments([("2", "subrip"), ("3", "hdmv_pgs_subtitle")], "out" + extension)
            self.assertEqual(arguments, ["-map", "1:2", "-c:s", "mov_text"], extension)

    def test_no_compatible_subtitles_gives_no_arguments(self) -> None:
        self.assertEqual(get_subtitle_arguments([("3", "hdmv_pgs_subtitle")], "out.mp4"), [])
        self.assertEqual(get_subtitle_arguments([], "out.mkv"), [])

    def test_avi_has_no_subtitles(self) -> None:
        self.assertEqual(get_subtitle_arguments([("2", "subrip")], "out.avi"), [])


class OutputArgumentsTests(TestCase):

    def build(self, codec: str, output_path: str, fps: float = 30.0, **options) -> list[str]:
        return get_video_output_arguments(codec, fps, output_path, [], **options)

    def test_every_codec_has_quality_arguments(self) -> None:
        for codec in ("libx264", "libx265"):
            self.assertIn(codec, VIDEO_QUALITY_ARGUMENTS)
        for encoder in ("nvenc", "amf", "qsv"):
            for family in ("h264", "hevc"):
                self.assertIn(f"{family}_{encoder}", VIDEO_QUALITY_ARGUMENTS)

    def test_quality_is_constant_and_there_is_no_fixed_bitrate(self) -> None:
        arguments = self.build("libx264", "out.mp4")
        self.assertEqual(arguments_after(arguments, "-crf"), "18")
        self.assertNotIn("50000k", arguments)

    def test_mp4_and_mov_get_faststart_and_hevc_gets_the_apple_tag(self) -> None:
        self.assertIn("+faststart", self.build("libx264", "out.mp4"))
        self.assertNotIn("-tag:v", self.build("libx264", "out.mov"))
        for codec in ("libx265", "hevc_nvenc", "hevc_amf", "hevc_qsv"):
            self.assertEqual(arguments_after(self.build(codec, "out.mp4"), "-tag:v"), "hvc1", codec)

    def test_mkv_and_avi_have_no_container_specific_arguments(self) -> None:
        for extension in (".mkv", ".avi"):
            arguments = self.build("libx265", "out" + extension)
            self.assertNotIn("+faststart", arguments)
            self.assertNotIn("-tag:v", arguments)

    def test_gop_is_an_integer_of_at_least_one(self) -> None:
        self.assertEqual(arguments_after(self.build("libx264", "out.mp4", 29.97), "-g"), "30")
        self.assertEqual(arguments_after(self.build("libx264", "out.mp4", 0), "-g"), "1")

    def test_unknown_codec_still_builds_valid_arguments(self) -> None:
        self.assertEqual(arguments_after(self.build("mystery", "out.mkv"), "-c:v"), "mystery")

    def test_source_audio_and_subtitles_are_mapped_unless_they_are_dropped(self) -> None:
        streams = [("2", "subrip")]
        kept = get_video_output_arguments("libx264", 30, "out.mkv", streams)
        self.assertIn("1:a?", kept)
        self.assertIn("1:2", kept)
        self.assertEqual(arguments_after(kept, "-c:a"), "copy")
        dropped = get_video_output_arguments("libx264", 30, "out.mkv", streams, keep_source_streams=False)
        self.assertIn("-an", dropped)
        self.assertNotIn("1:a?", dropped)
        self.assertNotIn("1:2", dropped)


class OutputParsingTests(TestCase):

    def test_frame_counter_keeps_the_latest_valid_value(self) -> None:
        counter = [0]
        count_ffmpeg_frames(BytesIO(b"frame=5\nfps=30\nframe=abc\nframe=12\n"), counter)
        self.assertEqual(counter[0], 12)

    def test_error_reader_keeps_only_the_last_lines_and_survives_bad_bytes(self) -> None:
        lines = create_ffmpeg_error_lines()
        stream = BytesIO(b"\n".join([f"line {number}".encode() for number in range(20)] + [b"bad \xff\xfe byte", b"", b"last"]))
        start_ffmpeg_error_reader(stream, lines).join(timeout=5)
        self.assertEqual(len(lines), 8)
        self.assertEqual(lines[-1], "last")
        self.assertIn("bad", lines[-2])

    def test_error_message_includes_code_and_details(self) -> None:
        self.assertEqual(format_ffmpeg_error("Encoding failed", 1, ["boom", "bang"]), "Encoding failed (exit code 1):\nboom\nbang")
        self.assertEqual(format_ffmpeg_error("Encoding failed", None, []), "Encoding failed")


class CodecFallbackTests(TestCase):

    def test_hardware_codec_falls_back_to_x264(self) -> None:
        self.assertEqual(codecs_with_fallback("h264_nvenc"), ["h264_nvenc", "libx264"])

    def test_x264_has_no_second_attempt(self) -> None:
        self.assertEqual(codecs_with_fallback("libx264"), ["libx264"])


class StopProcessTests(TestCase):

    def test_running_process_is_stopped_and_a_finished_one_is_left_alone(self) -> None:
        process = subprocess_Popen([sys.executable, "-c", "import time; time.sleep(60)"])
        stop_ffmpeg_process(process)
        self.assertIsNotNone(process.poll())
        stop_ffmpeg_process(process)


@skipUnless(FFMPEG_EXE_PATH is not None, "ffmpeg.exe not found")
class RealEncodeTests(TestCase):
    """Encodes a short clip with a real FFmpeg to check that the arguments are accepted."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.folder = InternationalTemporaryDirectory()
        cls.addClassCleanup(cls.folder.cleanup)
        cls.source = create_source_clip(FFMPEG_EXE_PATH, cls.folder.name, seconds=1, size="64x64")

    def encode(self, codec: str, extension: str, **options) -> str:
        output_path = os_path_join(self.folder.name, f"out {codec} D'Angelo{extension}")
        arguments = get_video_output_arguments(codec, 10, output_path, get_subtitle_streams(FFMPEG_EXE_PATH, self.source), **options)
        run_ffmpeg(FFMPEG_EXE_PATH, ["-f", "lavfi", "-i", "testsrc=size=64x64:rate=10", "-i", self.source, "-t", "1", *arguments, output_path])
        return subprocess_run([FFMPEG_EXE_PATH, "-hide_banner", "-i", output_path], capture_output=True).stderr.decode("utf-8", errors="replace")

    def test_source_subtitles_are_detected(self) -> None:
        self.assertEqual([codec for _, codec in get_subtitle_streams(FFMPEG_EXE_PATH, self.source)], ["subrip"])

    def test_software_codecs_keep_audio_and_subtitles_where_the_container_allows_it(self) -> None:
        for codec in ("libx264", "libx265"):
            for extension, subtitle_codec in ((".mp4", "mov_text"), (".mkv", "subrip"), (".mov", "mov_text"), (".avi", None)):
                summary = self.encode(codec, extension)
                self.assertIn("Audio:", summary, (codec, extension))
                self.assertIn(f"Subtitle: {subtitle_codec}" if subtitle_codec else "Video:", summary, (codec, extension))
                if subtitle_codec is None: self.assertNotIn("Subtitle:", summary, (codec, extension))

    def test_dropping_the_source_streams_gives_a_video_only_file(self) -> None:
        summary = self.encode("libx264", ".mp4", keep_source_streams=False)
        self.assertIn("Video:", summary)
        self.assertNotIn("Audio:", summary)
        self.assertNotIn("Subtitle:", summary)

    def test_rawvideo_pipe_encodes_frames_and_keeps_source_streams(self) -> None:
        output_path = os_path_join(self.folder.name, "rawvideo output.mp4")
        command = [
            FFMPEG_EXE_PATH,
            "-y",
            "-loglevel", "error",
            "-progress", "pipe:1",
            "-nostats",
            "-f", "rawvideo",
            "-pix_fmt", "bgr24",
            "-s:v", "64x64",
            "-r", "24",
            "-i", "pipe:0",
            "-i", self.source,
            *get_video_output_arguments("libx264", 24, output_path, get_subtitle_streams(FFMPEG_EXE_PATH, self.source)),
            "-vf", "format=yuv420p",
            output_path,
        ]
        frame_counter = [0]
        ffmpeg_process = run_ffmpeg_with_rawvideo_progress(
            command,
            [bytes(64 * 64 * 3)] * 24,
            frame_counter,
            create_ffmpeg_error_lines(),
            24,
            "Encoding test video",
            thread_Queue(),
            threading_Event(),
            get_subprocess_startupinfo(),
        )

        self.assertIsNotNone(ffmpeg_process)
        self.assertEqual(ffmpeg_process.returncode, 0)
        self.assertEqual(frame_counter[0], 24)
        summary = subprocess_run([FFMPEG_EXE_PATH, "-hide_banner", "-i", output_path], capture_output=True).stderr.decode("utf-8", errors="replace")
        self.assertIn("Audio:", summary)
        self.assertIn("Subtitle: mov_text", summary)
