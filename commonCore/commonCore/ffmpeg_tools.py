"""FFmpeg process, progress and encoding argument helpers."""

# Standard library imports
import sys

from time import sleep

from timeit import default_timer as timer

from typing import (
    Any,
    Iterable,
    Optional,
)

from threading import Thread

from collections import deque

from re import compile as re_compile

from multiprocessing import (
    Queue as multiprocessing_Queue,
    Event as multiprocessing_Event,
)

from os.path import splitext as os_path_splitext

from subprocess import (
    Popen                as subprocess_Popen,
    PIPE                 as subprocess_PIPE,
    DEVNULL              as subprocess_DEVNULL,
    STARTF_USESHOWWINDOW as subprocess_STARTF_USESHOWWINDOW,
    STARTUPINFO          as subprocess_STARTUPINFO,
    TimeoutExpired       as subprocess_TimeoutExpired,
)

# Third-party library imports
from psutil import (
    Error               as psutil_Error,
    Process             as psutil_Process,
    IDLE_PRIORITY_CLASS as psutil_IDLE_PRIORITY_CLASS,
)

# Library imports
from .media import calculate_time_to_complete_video

from .status import write_process_status


def get_subprocess_startupinfo() -> Optional[subprocess_STARTUPINFO]:
    # Hide the child process (FFMPEG) console window on Windows; None elsewhere.
    if sys.platform != "win32":
        return None
    startupinfo = subprocess_STARTUPINFO()
    startupinfo.dwFlags |= subprocess_STARTF_USESHOWWINDOW
    return startupinfo

def codecs_with_fallback(codec: str) -> list[str]:
    # The chosen encoder first, then software x264: hardware encoders can be missing or fail on some inputs.
    return [codec] if codec == "libx264" else [codec, "libx264"]

def lower_process_priority(pid: int) -> None:
    # Idle priority is optional: the process may have already exited or refuse the change.
    try: psutil_Process(pid).nice(psutil_IDLE_PRIORITY_CLASS)
    except psutil_Error: pass

def stop_ffmpeg_process(ffmpeg_process: subprocess_Popen) -> None:
    # Asks FFmpeg to stop and kills it when it does not obey in time.
    if ffmpeg_process.poll() is not None: return
    ffmpeg_process.terminate()
    try:
        ffmpeg_process.wait(timeout = 10)
    except subprocess_TimeoutExpired:
        ffmpeg_process.kill()
        try: ffmpeg_process.wait(timeout = 5)
        except subprocess_TimeoutExpired: pass

VIDEO_QUALITY_ARGUMENTS = {
    "libx264":    ["-preset", "medium", "-crf", "18"],
    "libx265":    ["-preset", "medium", "-crf", "20"],
    "h264_nvenc": ["-preset", "p5", "-rc", "vbr", "-cq", "19", "-b:v", "0"],
    "hevc_nvenc": ["-preset", "p5", "-rc", "vbr", "-cq", "21", "-b:v", "0"],
    "h264_amf":   ["-rc", "cqp", "-qp_i", "18", "-qp_p", "20"],
    "hevc_amf":   ["-rc", "cqp", "-qp_i", "20", "-qp_p", "22"],
    "h264_qsv":   ["-global_quality", "20"],
    "hevc_qsv":   ["-global_quality", "22"],
}
TEXT_SUBTITLE_CODECS = { "ass", "mov_text", "ssa", "subrip", "text", "webvtt" }
SUBTITLE_STREAM_PATTERN = re_compile(r"Stream #\d+:(\d+)(?:\[[^\]]+\])?(?:\([^)]+\))?: Subtitle: ([^\s,]+)")
SUBTITLE_PROBE_TIMEOUT_SECONDS = 30

def get_subtitle_streams(ffmpeg_path: str, video_path: str) -> list[tuple[str, str]]:
    # Reads subtitle stream indexes and codecs from FFmpeg's input summary.
    probe_process = subprocess_Popen(
        [str(ffmpeg_path), "-hide_banner", "-i", video_path],
        stdin       = subprocess_DEVNULL,
        stdout      = subprocess_DEVNULL,
        stderr      = subprocess_PIPE,
        startupinfo = get_subprocess_startupinfo(),
    )
    try:
        _, stderr = probe_process.communicate(timeout = SUBTITLE_PROBE_TIMEOUT_SECONDS)
    except subprocess_TimeoutExpired:
        probe_process.kill()
        probe_process.communicate()
        return []
    return SUBTITLE_STREAM_PATTERN.findall(stderr.decode("utf-8", errors = "replace"))

def get_subtitle_arguments(subtitle_streams: list[tuple[str, str]], output_path: str) -> list[str]:
    # Maps only subtitles supported by the output container (the source video is FFmpeg input 1).
    output_extension = os_path_splitext(output_path)[1].lower()
    if output_extension not in (".mkv", ".mp4", ".mov"): return []

    if output_extension == ".mkv":
        # MKV cannot store mov_text, so MP4/MOV text subtitles are converted to SRT while the other codecs are copied.
        mapping = [argument for index, _ in subtitle_streams for argument in ("-map", f"1:{index}")]
        codecs  = [argument for position, (_, codec) in enumerate(subtitle_streams) for argument in (f"-c:s:{position}", "srt" if codec == "mov_text" else "copy")]
        return mapping + codecs

    subtitle_indexes = [index for index, codec in subtitle_streams if codec in TEXT_SUBTITLE_CODECS]
    if not subtitle_indexes: return []
    return [argument for index in subtitle_indexes for argument in ("-map", f"1:{index}")] + ["-c:s", "mov_text"]

def get_video_output_arguments(
        codec:               str,
        video_fps:           float,
        output_path:         str,
        subtitle_streams:    Optional[list[tuple[str, str]]],
        keep_source_streams: bool = True,
        ) -> list[str]:

    # Builds stream mapping, codec quality and container arguments; audio and subtitles come from the source video (input 1).
    # Without source streams (e.g. slowmotion) audio and subtitles are dropped: they would no longer match the video duration.
    arguments = ["-map", "0:v:0"]
    if keep_source_streams: arguments.extend(["-map", "1:a?", *get_subtitle_arguments(subtitle_streams or [], output_path)])
    arguments.extend([
        "-c:v", codec,
        *VIDEO_QUALITY_ARGUMENTS.get(codec, []),
        "-g",   str(max(1, round(video_fps))),
    ])
    arguments.extend(["-c:a", "copy"] if keep_source_streams else ["-an"])
    if os_path_splitext(output_path)[1].lower() in (".mp4", ".mov"):
        arguments.extend(["-movflags", "+faststart"])
        if codec.startswith("hevc") or codec == "libx265": arguments.extend(["-tag:v", "hvc1"])
    return arguments

def count_ffmpeg_frames(stdout, counter: list) -> None:
    # FFMPEG -progress writes "frame=N" lines; keep the latest count in counter[0].
    for raw_line in stdout:
        line = raw_line.decode("utf-8", errors = "replace").strip()
        if line.startswith("frame="):
            try: counter[0] = int(line.split("=", 1)[1])
            except ValueError: pass

FFMPEG_ERROR_LINES_NUMBER = 8

def create_ffmpeg_error_lines() -> deque[str]:
    return deque(maxlen = FFMPEG_ERROR_LINES_NUMBER)

def start_ffmpeg_error_reader(stderr: Any, error_lines: deque[str]) -> Thread:
    # Drains stderr so FFmpeg cannot block, keeping only the latest lines for error messages.
    def read_errors() -> None:
        for raw_line in stderr:
            line = raw_line.decode("utf-8", errors = "replace").strip()
            if line: error_lines.append(line)

    error_thread = Thread(target = read_errors, daemon = True)
    error_thread.start()
    return error_thread

def format_ffmpeg_error(message: str, return_code: Optional[int], error_lines: Iterable[str]) -> str:
    details = "\n".join(error_lines)
    message = f"{message} (exit code {return_code})" if return_code is not None else message
    return f"{message}:\n{details}" if details else message

def run_ffmpeg_with_progress(
        command:          list[str],
        frame_counter:    list[int],
        error_lines:      deque[str],
        total_frames:     int,
        status_prefix:    str,
        process_status_q: multiprocessing_Queue,
        event_stop:       multiprocessing_Event, # type: ignore
        startupinfo:      Optional[subprocess_STARTUPINFO],
        idle_priority:    bool = False,
        ) -> Optional[subprocess_Popen]:
    # Runs FFMPEG reporting "<status_prefix> N%"; returns the process, or None if stopped early.
    ffmpeg_process = subprocess_Popen(
        command,
        stdin       = subprocess_DEVNULL,
        stdout      = subprocess_PIPE,
        stderr      = subprocess_PIPE,
        startupinfo = startupinfo
    )
    progress_thread = None
    error_thread    = None

    try:
        if idle_priority: lower_process_priority(ffmpeg_process.pid)

        progress_thread = Thread(target = count_ffmpeg_frames, args = (ffmpeg_process.stdout, frame_counter), daemon = True)
        progress_thread.start()
        error_thread = start_ffmpeg_error_reader(ffmpeg_process.stderr, error_lines)
        start_time       = timer()
        last_status_time = 0.0

        while ffmpeg_process.poll() is None:
            if event_stop.is_set():
                stop_ffmpeg_process(ffmpeg_process)
                return None

            now = timer()
            if now - last_status_time >= 1.0:
                last_status_time = now
                percent = min(int((frame_counter[0] / total_frames) * 100), 100) if total_frames > 0 else 0
                status  = f"{status_prefix} {percent}%"

                # ETA from the speed measured so far in this FFmpeg run, shown once its start-up no longer weighs on the average
                if total_frames > frame_counter[0] >= total_frames * 0.05 and frame_counter[0] > 0:
                    time_left = calculate_time_to_complete_video((now - start_time) / frame_counter[0], total_frames - frame_counter[0])
                    if time_left: status += f" ({time_left})"
                write_process_status(process_status_q, status)
            sleep(0.1)

        progress_thread.join(timeout=5)
        error_thread.join(timeout=5)
        return ffmpeg_process
    finally:
        stop_ffmpeg_process(ffmpeg_process)
        if progress_thread is not None: progress_thread.join(timeout=5)
        if error_thread is not None: error_thread.join(timeout=5)
        if ffmpeg_process.stdout is not None: ffmpeg_process.stdout.close()
        if ffmpeg_process.stderr is not None: ffmpeg_process.stderr.close()

def run_ffmpeg_with_rawvideo_progress(
        command:          list[str],
        frame_data:       Iterable[Any],
        frame_counter:    list[int],
        error_lines:      deque[str],
        total_frames:     int,
        status_prefix:    str,
        process_status_q: multiprocessing_Queue,
        event_stop:       multiprocessing_Event, # type: ignore
        startupinfo:      Optional[subprocess_STARTUPINFO],
        idle_priority:    bool = False,
        ) -> Optional[subprocess_Popen]:
    # Streams raw frame bytes through stdin while reporting encoding progress and honoring stop requests.
    ffmpeg_process = subprocess_Popen(
        command,
        stdin       = subprocess_PIPE,
        stdout      = subprocess_PIPE,
        stderr      = subprocess_PIPE,
        startupinfo = startupinfo,
    )
    progress_thread = None
    error_thread = None

    try:
        if idle_priority: lower_process_priority(ffmpeg_process.pid)
        if ffmpeg_process.stdin is None or ffmpeg_process.stdout is None or ffmpeg_process.stderr is None:
            raise RuntimeError("FFmpeg encoder pipes were not created")
        progress_thread = Thread(target=count_ffmpeg_frames, args=(ffmpeg_process.stdout, frame_counter), daemon=True)
        progress_thread.start()
        error_thread = start_ffmpeg_error_reader(ffmpeg_process.stderr, error_lines)
        start_time = timer()
        last_status_time = start_time

        def report_progress(now: float) -> None:
            encoded_frames = frame_counter[0]
            percent = min(int(encoded_frames * 100 / total_frames), 100) if total_frames > 0 else 0
            status = f"{status_prefix} {percent}%"
            if total_frames > encoded_frames >= total_frames * 0.05 and encoded_frames > 0:
                time_left = calculate_time_to_complete_video((now - start_time) / encoded_frames, total_frames - encoded_frames)
                if time_left: status += f" ({time_left})"
            write_process_status(process_status_q, status)

        for data in frame_data:
            if event_stop.is_set():
                stop_ffmpeg_process(ffmpeg_process)
                return None
            try:
                ffmpeg_process.stdin.write(data)
            except OSError as exception:
                raise RuntimeError(format_ffmpeg_error(
                    "FFmpeg encoder stopped while receiving frames",
                    ffmpeg_process.poll(),
                    error_lines,
                )) from exception

            now = timer()
            if now - last_status_time >= 1.0:
                last_status_time = now
                report_progress(now)

        if event_stop.is_set():
            stop_ffmpeg_process(ffmpeg_process)
            return None
        try:
            ffmpeg_process.stdin.close()
        except OSError as exception:
            raise RuntimeError(format_ffmpeg_error(
                "FFmpeg encoder stopped while receiving frames",
                ffmpeg_process.poll(),
                error_lines,
            )) from exception

        while ffmpeg_process.poll() is None:
            if event_stop.is_set():
                stop_ffmpeg_process(ffmpeg_process)
                return None
            now = timer()
            if now - last_status_time >= 1.0:
                last_status_time = now
                report_progress(now)
            sleep(0.1)

        progress_thread.join(timeout=5)
        error_thread.join(timeout=5)
        return ffmpeg_process
    finally:
        if ffmpeg_process.stdin is not None and not ffmpeg_process.stdin.closed:
            try: ffmpeg_process.stdin.close()
            except OSError: pass
        stop_ffmpeg_process(ffmpeg_process)
        if progress_thread is not None: progress_thread.join(timeout=5)
        if error_thread is not None: error_thread.join(timeout=5)
        if ffmpeg_process.stdout is not None: ffmpeg_process.stdout.close()
        if ffmpeg_process.stderr is not None: ffmpeg_process.stderr.close()
