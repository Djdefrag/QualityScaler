"""Source clips and output inspection for the real-model tests."""

# Standard library imports
from dataclasses import dataclass

from os.path import join as os_path_join

from subprocess import run as subprocess_run

DEFAULT_CLIP_SIZE    = "640x360"
DEFAULT_CLIP_FPS     = 24
DEFAULT_CLIP_SECONDS = 3
SUBTITLE_TEXT        = "1\n00:00:00,000 --> 00:00:02,500\nCiao 日本語\n"


@dataclass(frozen=True)
class VideoSummary:
    frames:        int
    has_audio:     bool
    has_subtitles: bool


def run_ffmpeg(ffmpeg_path: str, arguments: list[str]) -> str:
    # stderr of a successful run (FFmpeg prints stream information there); a failure raises with that text.
    result = subprocess_run([ffmpeg_path, "-y", "-hide_banner", *arguments], capture_output=True, timeout=300)
    output = result.stderr.decode("utf-8", errors="replace")
    if result.returncode != 0: raise AssertionError(output)
    return output

def create_source_clip(ffmpeg_path: str, folder: str, seconds: int = DEFAULT_CLIP_SECONDS, size: str = DEFAULT_CLIP_SIZE) -> str:
    # MKV with a test pattern, a sine audio track and an SRT subtitle (name with accents/CJK/apostrophe), so every stream type is exercised.
    subtitles = os_path_join(folder, "sub.srt")
    with open(subtitles, "w", encoding="utf-8") as subtitles_file: subtitles_file.write(SUBTITLE_TEXT)
    clip_path = os_path_join(folder, "sorgente àè 日本語 D'Angelo.mkv")
    run_ffmpeg(ffmpeg_path, [
        "-f", "lavfi", "-i", f"testsrc=size={size}:rate={DEFAULT_CLIP_FPS}",
        "-f", "lavfi", "-i", f"sine=d={seconds}",
        "-i", subtitles,
        "-t", str(seconds), "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac", "-c:s", "srt", clip_path,
    ])
    return clip_path

def describe_video(ffmpeg_path: str, video_path: str) -> VideoSummary:
    summary = subprocess_run([ffmpeg_path, "-hide_banner", "-i", video_path], capture_output=True).stderr.decode("utf-8", errors="replace")
    decoded = subprocess_run([ffmpeg_path, "-v", "error", "-i", video_path, "-map", "0:v:0", "-f", "framemd5", "-"], capture_output=True)
    frames = [line for line in decoded.stdout.decode("utf-8", errors="replace").splitlines() if line and not line.startswith("#")]
    return VideoSummary(len(frames), "Audio:" in summary, "Subtitle:" in summary)
