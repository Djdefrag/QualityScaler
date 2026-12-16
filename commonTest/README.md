# commonTest

Test and benchmark tools shared by the media-processing apps (QualityScaler, FluidFrames), plus the tests of the shared libraries. Like `commonUI` and `commonCore` it knows nothing about a specific app: each app keeps the tests of its own logic and passes in thin adapters. It depends on `commonCore`.

| Module | Purpose |
| --- | --- |
| `support` | International temporary folder (accents, CJK, emoji, apostrophe), `FakeStatusQueue`, `slow_test` (real-model tests run only with `COMMONTEST_SLOW=1`), `find_ffmpeg` |
| `fakes` | `FakeInferenceSession` (nearest-neighbour ONNX session) and `nearest_upscale` (the reference result) |
| `clips` | `create_source_clip` (video + audio + subtitles, name with international characters), `describe_video` (frames, audio, subtitles), `run_ffmpeg` |
| `contracts` | `PreferencesContract`: behaviour every app's preference loading must have, written once |
| `runner` | `run_to_completion(target, build_kwargs, on_tick)`: runs an app's orchestrator in a child process with the status queue, frames queue and stop event the apps use |
| `benchmark` | `BenchmarkApp` (adapter written by each app), `run_pipelines` (On disk vs In-memory: time, source fps, peak RAM and disk, phases, output size, PSNR), `read_frames`, `trim_video`, `print_table` |

```text
Dev\
  commonUI\        components of the interface
  commonCore\      processing building blocks
  commonTest\      tools to test and benchmark them (and tests of the libraries)
  QualityScaler\   tests\  benchmarks\   (only its own tests and adapters)
  FluidFrames\     tests\  benchmarks\
```

## Adding the tests and the benchmark to an app

1. **Hook the libraries.** The app's main file (`QualityScaler.py`, `FluidFrames.py`) adds `..\commonCore` and `..\commonUI` to `sys.path` before importing them (copy that block), and `tests/__init__.py` adds `..\commonTest` (copy it too); add the folders to `.vscode/settings.json` (`extraPaths`). The tests import the app's symbols from its main file, and mocks must patch that file's namespace. The tests are not bundled by PyInstaller.
2. **Preferences contract.** Mix `commonTest.contracts.PreferencesContract` into a `TestCase` and fill in the hooks: the module, the class, `customized_values`, `invalid_json`, `invalid_attributes`. Round trip, corrupted file, outdated menu values and international paths are checked for free (`FluidFrames\tests\test_preferences.py` is about 15 lines).
3. **Smoke test (opt-in).** `create_source_clip` builds the clip, `run_to_completion` runs the app's orchestrator in a process, `describe_video` returns frames/audio/subtitles to assert on. Decorate the class with `slow_test`. See `QualityScaler\tests\test_smoke.py`.
4. **Benchmark adapter.** Build a `BenchmarkApp(orchestrator, ffmpeg_path, hardware_codec, build_kwargs)` where `build_kwargs(case, output_folder, queues)` returns the orchestrator's arguments, and call `run_pipelines(app, video, ["disk:hw", "mem4:hw", ...])` (cases: `disk`/`mem` + AI workers + `:hw`, `:x264` or `:x265`). See `FluidFrames\benchmarks\benchmark_video.py` (about 70 lines).

The tests of an app's own logic (AI engine, naming, validation, tasks) stay in the app: this library never imports an app.

## Running

```text
cd commonTest;  python -m unittest discover -s tests -t .          # tests of commonCore and of the tools
cd <App>;       python -m unittest discover -s tests -t .          # fast tests of the app
cd <App>;       $env:COMMONTEST_SLOW="1"; python -m unittest tests.test_smoke -v   # real model, GPU
cd <App>;       python benchmarks\benchmark_video.py ... --video <file>             # heavy, on request
```

The tests that really encode a clip need an `ffmpeg.exe` (`FFMPEG_PATH`, or a sibling app's `Assets`) and are skipped otherwise.

## Development

Install with `python -m pip install -e .` (needs `commonCore`, `numpy`, `opencv-python-headless`, `psutil`).
