# commonCore

Non-UI building blocks shared by the media-processing apps (QualityScaler, FluidFrames). Nothing here knows about a specific app: each app passes in its own paths, names and options. The UI counterpart is `commonUI`.

| Module | Purpose |
| --- | --- |
| `status` | Status messages between a processing process and the UI: `COMPLETED_STATUS`, `ERROR_STATUS`, `STOP_STATUS`, `CLOSE_APP_STATUS`, `write_process_status` (single-slot queue, never blocks) |
| `system` | `prevent_sleep` / `allow_sleep`, `show_notification(app_name, message, icon_path)` (Windows toast), `kill_process_tree`, `create_work_directory` (fresh temporary frame folder, hidden from Windows indexing) |
| `gpu` | `GPU`: DXGI adapter detection with short names, dedicated VRAM (rounded), DirectML `device_id`, hardware encoder for the vendor |
| `media` | `image_read` / `image_write` (any path, also accents/CJK/emoji), `delete_file`, `get_image_resolution`, `resize_video_frame_to_target` (BGR `uint8`, OpenCV `INTER_LINEAR`), `sanitize_fps`, `get_video_fps`, `calculate_time_to_complete_video` |
| `ffmpeg_tools` | Quality arguments per encoder (`VIDEO_QUALITY_ARGUMENTS`), `get_subtitle_streams` + `get_subtitle_arguments` + `get_video_output_arguments` (pure builders), progress and error helpers, `run_ffmpeg_with_progress`, `run_ffmpeg_with_rawvideo_progress` (bounded frame streaming to stdin), `codecs_with_fallback` (chosen encoder, then x264) and `stop_ffmpeg_process` (terminate, then kill) |
| `pipeline` | `process_in_order` (ordered, memory-bounded staged threads) and `WorkerProcess` (a worker in a child process, needed because DirectML is not thread-safe) |
| `preferences` | `read_preferences_file` / `write_preferences_file` (UTF-8 JSON), `saved_option` (ignore values that are no longer menu entries), `preference_setter` (menu callback that only stores the option) and `parse_whole_number` (text typed by the user to int or `None`) |
| `process_runner` | `ProcessRunner`: runs the app's orchestrator in a child process with its status/frames queues and stop event, follows the status messages in a thread and calls the app through `RunnerHooks` (UI work goes through `window.after`); `RunnerTexts` for the messages, `get_frames_queue_size` sizes the frames queue by free RAM. The orchestrator receives `(status_queue, frames_queue, stop_event, *arguments)` |

Tests and benchmarks of these modules, and the tools to test an app, live in the sibling project `commonTest`.

## Using it from an app

The app adds the sibling project to the import path at the top of its main file, before the library imports (QualityScaler and FluidFrames do it in `QualityScaler.py` / `FluidFrames.py`, so it also covers tests, benchmarks and spawned worker processes), lists it in `.vscode/settings.json` (`extraPaths`) and passes `--paths <...>\commonCore` to PyInstaller:

```text
Dev\
  commonCore\
    commonCore\
  QualityScaler\
  FluidFrames\
```

```python
from commonCore.ffmpeg_tools import get_subtitle_streams, get_video_output_arguments

streams   = get_subtitle_streams(ffmpeg_path, video_path)                 # probes the source once
arguments = get_video_output_arguments("libx265", fps, output_path, streams)
# Without source audio/subtitles (e.g. slowmotion): keep_source_streams=False
```

Conventions the shared code relies on:

- The source video is FFmpeg **input 1** (input 0 is the processed video), so audio and subtitles are mapped from `1:`.
- `WorkerProcess(factory, arguments)` builds `factory(**arguments)` in the child and calls its `AI_orchestration(*args)` method; `factory` must be a top-level class so it can be pickled (Windows spawn).
- Every text file, JSON and process output uses explicit UTF-8 (`errors="replace"` for FFmpeg output).

## Tests

The tests of this library are in `commonTest\tests` (run `python -m unittest discover -s tests -t .` from `commonTest`), together with the tools every app uses to test itself.

## Development

Install with `python -m pip install -e .` (needs `numpy`, `opencv-python-headless`, `psutil`, and `winotify` on Windows).
