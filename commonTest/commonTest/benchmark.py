"""Benchmark runner shared by the apps: each app supplies a small adapter, the measures and the report are common."""

# Standard library imports
from dataclasses import dataclass

from os import (
    makedirs as os_makedirs,
    scandir  as os_scandir,
    walk     as os_walk,
)

from os.path import (
    getsize  as os_path_getsize,
    join     as os_path_join,
    splitext as os_path_splitext,
)

from re import search as re_search

from shutil import rmtree as remove_directory

from subprocess import run as subprocess_run

from tempfile import mkdtemp

from typing import (
    Callable,
    Sequence,
)

# Third-party library imports
import psutil

from cv2 import (
    CAP_PROP_FPS,
    CAP_PROP_FRAME_COUNT,
    CAP_PROP_FRAME_HEIGHT,
    CAP_PROP_FRAME_WIDTH,
    VideoCapture as opencv_VideoCapture,
)

# Library imports
from commonCore.media import sanitize_fps

from .runner import (
    RunQueues,
    run_to_completion,
)

SAMPLE_SECONDS = 0.5
PHASE_KEYWORDS = (("Extracting", "extract"), ("Upscaling", "process"), ("generation", "process"), ("Finalizing", "process"), ("Encoding", "encode"), ("Removing", "cleanup"))
ON_DISK        = "On disk"
IN_MEMORY      = "In-memory"


@dataclass(frozen=True)
class PipelineCase:
    pipeline: str  # ON_DISK or IN_MEMORY, as the apps name their video pipelines
    workers:  int
    codec:    str

@dataclass(frozen=True)
class BenchmarkApp:
    orchestrator:     Callable[..., None]
    ffmpeg_path:      str
    hardware_codec:   str
    build_kwargs:     Callable[[PipelineCase, str, RunQueues], dict]  # (case, output folder, queues) -> orchestrator arguments
    output_extension: str = ".mp4"


def parse_case(case: str, hardware_codec: str) -> PipelineCase:
    # "mem4:hw" -> in-memory, 4 AI workers, hardware encoder; "disk:x264" -> on disk, 1 worker, x264.
    pipeline, codec = case.split(":")
    match = re_search(r"^(disk|mem)(\d*)$", pipeline)
    if match is None or not codec: raise ValueError(f"Invalid case '{case}': use disk|mem, optionally followed by the AI workers number, then :hw|x264|x265")
    return PipelineCase(IN_MEMORY if match.group(1) == "mem" else ON_DISK, int(match.group(2) or 1), hardware_codec if codec == "hw" else codec)

def probe_video(video_path: str) -> tuple[int, float, str]:
    # Frames number, frame rate and "WIDTHxHEIGHT".
    capture = opencv_VideoCapture(video_path)
    frames, fps = int(capture.get(CAP_PROP_FRAME_COUNT)), sanitize_fps(capture.get(CAP_PROP_FPS))
    resolution = f"{round(capture.get(CAP_PROP_FRAME_WIDTH))}x{round(capture.get(CAP_PROP_FRAME_HEIGHT))}"
    capture.release()
    return frames, fps, resolution

def read_frames(video_path: str, count: int) -> list:
    capture, frames = opencv_VideoCapture(video_path), []
    while len(frames) < count:
        has_frame, frame = capture.read()
        if not has_frame: break
        frames.append(frame)
    capture.release()
    return frames

def trim_video(ffmpeg_path: str, video_path: str, seconds: float, folder: str) -> str:
    trimmed = os_path_join(folder, "trimmed.mp4")
    subprocess_run([ffmpeg_path, "-y", "-loglevel", "error", "-i", video_path, "-t", str(seconds), "-c", "copy", trimmed], check=True, timeout=120)
    return trimmed

def process_tree_memory_mb(process_id: int) -> float:
    try:
        root = psutil.Process(process_id)
        processes = [root, *root.children(recursive=True)]
    except psutil.Error:
        return 0.0
    total = 0
    for process in processes:
        try: total += process.memory_info().rss
        except psutil.Error: pass
    return total / (1024 ** 2)

def folder_size_mb(folder: str) -> float:
    total = 0
    for root, _, files in os_walk(folder):
        for name in files:
            try: total += os_path_getsize(os_path_join(root, name))
            except OSError: pass
    return total / (1024 ** 2)

def find_video_output(folder: str, extension: str) -> str:
    videos = [entry.path for entry in os_scandir(folder) if entry.is_file() and os_path_splitext(entry.name)[1].lower() == extension and ".partial" not in entry.name]
    return videos[0] if videos else ""

def measure_psnr(ffmpeg_path: str, first_video: str, second_video: str) -> str:
    result = subprocess_run([ffmpeg_path, "-hide_banner", "-i", first_video, "-i", second_video, "-lavfi", "[0:v][1:v]psnr", "-f", "null", "-"], capture_output=True, timeout=600)
    match = re_search(r"average:([\d.]+|inf)", result.stderr.decode("utf-8", errors="replace"))
    return f"{float(match.group(1)):.1f} dB" if match else "n/a"

def print_table(headers: list[str], rows: list[list[str]]) -> None:
    widths = [max(len(str(cell)) for cell in column) for column in zip(headers, *rows)]
    for line in (headers, *rows):
        print("  ".join(str(cell).ljust(width) for cell, width in zip(line, widths)).rstrip())


def measure_pipeline_case(app: BenchmarkApp, case: PipelineCase, output_folder: str) -> dict:
    # Runs one case and records phases (from the status messages), peak RAM of the process tree and peak disk use of the output folder.
    phase_starts: list[tuple[str, float]] = []
    peaks = {"memory": 0.0, "disk": 0.0, "next_sample": 0.0}

    def on_tick(process_id: int, seconds: float, status: str) -> None:
        for keyword, phase in PHASE_KEYWORDS:
            if keyword in status and (not phase_starts or phase_starts[-1][0] != phase): phase_starts.append((phase, seconds))
        if seconds >= peaks["next_sample"]:
            peaks["memory"] = max(peaks["memory"], process_tree_memory_mb(process_id))
            peaks["disk"] = max(peaks["disk"], folder_size_mb(output_folder))
            peaks["next_sample"] = seconds + SAMPLE_SECONDS

    result = run_to_completion(app.orchestrator, lambda queues: app.build_kwargs(case, output_folder, queues), on_tick)
    if not result.completed: raise RuntimeError(f"{case.pipeline} case failed: {result.final_status or 'the process ended without a result'}")

    phases: dict[str, float] = {}
    for index, (phase, begin) in enumerate(phase_starts):
        end = phase_starts[index + 1][1] if index + 1 < len(phase_starts) else result.elapsed
        phases[phase] = phases.get(phase, 0.0) + end - begin
    return {"elapsed": result.elapsed, "phases": phases, "peak_memory": peaks["memory"], "peak_disk": peaks["disk"]}

def run_pipelines(app: BenchmarkApp, video_path: str, case_names: Sequence[str]) -> None:
    # Prints one row per case (speed in source frames per second, RAM, disk, output size) and the PSNR of on-disk vs in-memory outputs.
    frames, fps, resolution = probe_video(video_path)
    print(f"Video: {video_path} ({resolution}, {frames} frames, {fps:.2f} fps)\n")

    workspace = mkdtemp(prefix="benchmark_")
    rows, outputs = [], {}
    try:
        for name in case_names:
            name = name.strip()
            case = parse_case(name, app.hardware_codec)
            output_folder = os_path_join(workspace, name.replace(":", "_"))
            os_makedirs(output_folder)
            print(f"Running {name} ({case.pipeline}, {case.workers} AI worker(s), {case.codec})...", flush=True)
            result = measure_pipeline_case(app, case, output_folder)
            output = find_video_output(output_folder, app.output_extension)
            outputs[(case.pipeline, case.codec)] = output
            phases = " / ".join(f"{phase} {seconds:.0f}s" for phase, seconds in result["phases"].items())
            output_size = f"{os_path_getsize(output) / (1024 ** 2):.1f}" if output else "n/a"
            rows.append([name, f"{result['elapsed']:.1f}", f"{frames / result['elapsed']:.1f}", f"{result['peak_memory']:.0f}", f"{result['peak_disk']:.0f}", output_size, phases])
        print()
        print_table(["case", "total s", "source fps", "peak RAM MB", "peak disk MB", "output MB", "phases"], rows)

        pairs = [(codec, outputs.get((ON_DISK, codec)), outputs.get((IN_MEMORY, codec))) for codec in sorted({codec for _, codec in outputs})]
        if any(disk and memory for _, disk, memory in pairs):
            print("\nOn-disk output (frames saved as JPEG) vs in-memory output, same codec:")
            for codec, disk, memory in pairs:
                if disk and memory: print(f"  {codec}: PSNR {measure_psnr(app.ffmpeg_path, disk, memory)}")
    finally:
        remove_directory(workspace, ignore_errors=True)
