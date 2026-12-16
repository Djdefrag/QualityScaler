"""QualityScaler application, processing pipeline and user interface."""

import sys
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import (
    dataclass,
    field,
)
from functools import lru_cache
from itertools import (
    chain,
    repeat,
)
from multiprocessing import (
    Event as multiprocessing_Event,
    Pool as multiprocessing_Pool,
    Queue as multiprocessing_Queue,
    freeze_support as multiprocessing_freeze_support,
)
from os import (
    devnull as os_devnull,
    getpid as os_getpid,
    listdir as os_listdir,
    makedirs as os_makedirs,
    remove as os_remove,
    replace as os_replace,
    sep as os_separator,
    stat as os_stat,
)
from os.path import (
    abspath as os_path_abspath,
    basename as os_path_basename,
    dirname as os_path_dirname,
    exists as os_path_exists,
    expanduser as os_path_expanduser,
    join as os_path_join,
    splitext as os_path_splitext,
)
from queue import (
    Empty,
    Full,
)
from shutil import (
    disk_usage as shutil_disk_usage,
    rmtree as remove_directory,
)
from subprocess import (
    DEVNULL as subprocess_DEVNULL,
    PIPE as subprocess_PIPE,
    Popen as subprocess_Popen,
)
from threading import Thread
from time import sleep
from timeit import default_timer as timer
from tkinter import StringVar
from typing import (
    Any,
    Callable,
    Iterator,
    Optional,
    Protocol,
    Sequence,
)

_project_root = os_path_dirname(os_path_abspath(__file__))
_projects_root = os_path_dirname(_project_root)
for _shared_library in ("commonCore", "commonUI"):
    for _shared_path in (
        os_path_join(_projects_root, _shared_library),
        os_path_join(_project_root, _shared_library),
    ):
        if os_path_exists(_shared_path) and _shared_path not in sys.path:
            sys.path.insert(0, _shared_path)

from cv2 import (
    CAP_PROP_FPS,
    CAP_PROP_FRAME_COUNT,
    CAP_PROP_FRAME_HEIGHT,
    CAP_PROP_FRAME_WIDTH,
    COLOR_BGR2RGB,
    COLOR_BGR2RGBA,
    COLOR_GRAY2RGB,
    COLOR_RGB2GRAY,
    CV_8U,
    INTER_AREA,
    INTER_CUBIC,
    INTER_LINEAR,
    VideoCapture as opencv_VideoCapture,
    addWeighted as opencv_addWeighted,
    cvtColor as opencv_cvtColor,
    resize as opencv_resize,
    setNumThreads as opencv_setNumThreads,
    GaussianBlur as opencv_GaussianBlur,
)
from customtkinter import filedialog
from natsort import natsorted
from numpy import (
    array_split as numpy_array_split,
    ascontiguousarray as numpy_ascontiguousarray,
    arange as numpy_arange,
    clip as numpy_clip,
    expand_dims as numpy_expand_dims,
    float32,
    max as numpy_max,
    maximum as numpy_maximum,
    mean as numpy_mean,
    ndarray as numpy_ndarray,
    ones as numpy_ones,
    pad as numpy_pad,
    repeat as numpy_repeat,
    squeeze as numpy_squeeze,
    transpose as numpy_transpose,
    uint8,
    uint16,
    zeros as numpy_zeros,
)
from onnxruntime import (
    ExecutionMode as onnxruntime_ExecutionMode,
    GraphOptimizationLevel as onnxruntime_GraphOptimizationLevel,
    InferenceSession as onnxruntime_InferenceSession,
    SessionOptions as onnxruntime_SessionOptions,
    get_available_providers as onnxruntime_get_available_providers,
    get_version_string as onnxruntime_get_version_string,
)
from PIL.Image import (
    Image,
    fromarray,
)
from psutil import (
    IDLE_PRIORITY_CLASS as psutil_IDLE_PRIORITY_CLASS,
    Process as psutil_Process,
    virtual_memory as psutil_virtual_memory,
)

from commonCore.ffmpeg_tools import (
    codecs_with_fallback,
    create_ffmpeg_error_lines,
    format_ffmpeg_error,
    get_subprocess_startupinfo,
    get_subtitle_streams,
    get_video_output_arguments,
    run_ffmpeg_with_progress,
    run_ffmpeg_with_rawvideo_progress,
    start_ffmpeg_error_reader,
    stop_ffmpeg_process,
)
from commonCore.gpu import GPU
from commonCore.media import (
    calculate_time_to_complete_video,
    delete_file,
    get_image_resolution,
    get_video_fps,
    image_read,
    image_write,
    resize_video_frame_to_target,
    sanitize_fps,
)
from commonCore.pipeline import (
    WorkerProcess,
    process_in_order,
)
from commonCore.preferences import (
    parse_whole_number,
    preference_setter,
    read_preferences_file,
    saved_option,
    write_preferences_file,
)
from commonCore.process_runner import (
    ProcessRunner,
    RunnerHooks,
    RunnerTexts,
)
from commonCore.status import (
    COMPLETED_STATUS,
    ERROR_STATUS,
    write_process_status,
)
from commonCore.system import create_work_directory
from commonUI import (
    EmptyStateGroup,
    FileCardInfo,
    FileCardStatus,
    FileWidget,
    InfoContent,
    InfoItem,
    InfoSection,
    PipelineRow,
    ToolIconFiles,
    ToolWindow,
    ToolWindowActions,
    ToolWindowContext,
    ToolWindowIcons,
    ToolWindowOptions,
    ToolWindowPreferences,
    ToolWindowState,
    ToolWindowTexts,
    apply_app_zoom,
    create_window,
    initialize_customtkinter,
    load_tool_icons,
)


def find_by_relative_path(relative_path: str) -> str:
    # Resolves bundled resources from the app root.
    base_path = getattr(sys, '_MEIPASS', os_path_dirname(os_path_abspath(__file__)))
    return os_path_join(base_path, relative_path)


app_name   = "QualityScaler"
version    = "2026.5"
githubme   = "https://github.com/Djdefrag/QualityScaler/releases"
telegramme = "https://linktr.ee/j3ngystudio"

VRAM_model_usage = {
    'TinySRx4':        0.32,
    'LVAx2':           2,
    'RealESR_Gx4':     2.5,
    'RealESR_Ax4':     2.5,
    'BSRGANx2':        0.8,
    'BSRGANx4':        0.75,
    'RealESRGANx4':    0.75,
    'MSharpx4':        1.5,
    'IRCNN_Mx1':       4,
    'IRCNN_Lx1':       4,
}

MENU_LIST_SEPARATOR = [ "----" ]
LVA_models        = [ "LVAx2"                     ]
TinySR_models     = [ "TinySRx4"                  ]
RealESR_models    = [ "RealESR_Gx4", "RealESR_Ax4" ]
BSRGAN_models     = [ "BSRGANx2",    "BSRGANx4"    ]
RealESRGAN_models = [ "RealESRGANx4"               ]
MSharp_models     = [ "MSharpx4"                   ]
IRCNN_models      = [ "IRCNN_Mx1",   "IRCNN_Lx1"   ]

AI_models_list = ( 
    LVA_models          + MENU_LIST_SEPARATOR +
    RealESR_models      + MENU_LIST_SEPARATOR + 
    BSRGAN_models       + MENU_LIST_SEPARATOR +
    RealESRGAN_models   + MENU_LIST_SEPARATOR +
    MSharp_models       + MENU_LIST_SEPARATOR +
    IRCNN_models
    + MENU_LIST_SEPARATOR + TinySR_models
)

TINYSR_MODEL_NAME = "TinySRx4"
TINYSR_MODEL_SCALE = 4
TINYSR_LATENT_SCALING_FACTOR = 1.0
TINYSR_INPUT_TILE_LIMIT = 128
TINYSR_TRANSFORMER_TILE_SIZE = 64
TINYSR_TRANSFORMER_TILE_OVERLAP = 8
ONNXRUNTIME_LOG_SEVERITY_ERROR = 3

zoom_option_list       = [ "50%", "75%", "100%", "125%", "150%", "175%" ]
app_theme_list         = [ "System", "Light", "Dark" ]
AI_multithreading_list = [ "OFF", "2 threads", "4 threads", "6 threads", "8 threads"]
sharpening_list        = [ "OFF", "Low", "High" ]
gpus_list              = [ "No GPU found" ]  # placeholder default, replaced at runtime by the detected GPUs
keep_frames_list       = [ "OFF", "ON" ]
image_extension_list   = [ ".png", ".jpg", ".bmp", ".tiff" ]
video_extension_list   = [ ".mp4", ".mkv", ".avi", ".mov" ]
video_pipeline_list    = [ "On disk", "In-memory" ]
video_codec_list = [ 
    "x264",       "x265",       MENU_LIST_SEPARATOR[0],
    "h264_nvenc", "hevc_nvenc", MENU_LIST_SEPARATOR[0],
    "h264_amf",   "hevc_amf",   MENU_LIST_SEPARATOR[0],
    "h264_qsv",   "hevc_qsv",
    ]

OUTPUT_PATH_CODED    = "Same path as input files"
DOCUMENT_PATH        = os_path_join(os_path_expanduser('~'), 'Documents')
USER_PREFERENCE_PATH = find_by_relative_path(f"{DOCUMENT_PATH}{os_separator}{app_name}_{version}_userpreference.json")
FFMPEG_EXE_PATH      = find_by_relative_path(f"Assets{os_separator}ffmpeg.exe")
LOGO_PNG_PATH        = find_by_relative_path(f"Assets{os_separator}logo.png")


MIN_FREE_DISK_SPACE_GB = 2
RESIZE_FACTOR_RANGE    = (10, 200, 1)
VRAM_LIMITER_RANGE     = (1, 32, 1)  # maximum used only when no GPU is detected


@dataclass
class UserPreferences:
    app_zoom:             str = "100%"
    app_theme:            str = app_theme_list[0]
    ai_model:             str = AI_models_list[0]
    ai_multithreading:    str = AI_multithreading_list[0]
    gpu:                  str = gpus_list[0]
    keep_frames:          bool = True
    image_extension:      str = image_extension_list[0]
    video_extension:      str = video_extension_list[0]
    video_codec:          str = video_codec_list[0]
    sharpening:           str = sharpening_list[1]
    output_path:          str = OUTPUT_PATH_CODED
    input_resize_factor:  str = "50"
    output_resize_factor: str = "100"
    vram_limiter:         str = "4"
    video_pipeline:       str = video_pipeline_list[0]


@dataclass
class ProcessingConfig:
    selected_file_list:         list[str]
    selected_output_path:       str
    selected_AI_model:          str
    selected_AI_multithreading: int
    input_resize_factor:        float
    output_resize_factor:       float
    selected_gpu:               str
    tiles_resolution:           int
    selected_sharpening_amount: float
    selected_keep_frames:       bool
    selected_image_extension:   str
    selected_video_extension:   str
    selected_video_codec:       str
    selected_video_pipeline:    str


supported_file_extensions = [
    '.jpg', '.jpeg', '.png', '.webp', '.bmp', '.tif', '.tiff',
    '.mp4', '.webm', '.mkv', '.flv', '.gif', '.m4v', '.avi', '.mov',
    '.qt', '.3gp', '.mpg', '.mpeg', '.vob'
]

supported_video_extensions = [
    '.mp4', '.webm', '.mkv', '.flv', '.gif', '.m4v', '.avi', '.mov',
    '.qt', '.3gp', '.mpg', '.mpeg', '.vob'
]

_supported_video_extensions_set = set(supported_video_extensions)


def build_name_suffix(selected_AI_model: str, input_resize_factor: float, output_resize_factor: float, selected_sharpening_amount: float) -> str:

    suffix  = f"_{selected_AI_model}"
    suffix += f"_InputR-{round(input_resize_factor * 100)}"
    suffix += f"_OutputR-{round(output_resize_factor * 100)}"

    match selected_sharpening_amount:
        case 0.4: suffix += "_Sharpening-Low"
        case 0.6: suffix += "_Sharpening-High"

    return suffix

def build_output_path_base(source_path: str, selected_output_path: str) -> str:
    # Output path without suffix/extension: next to the source file, or inside the chosen folder.
    if selected_output_path == OUTPUT_PATH_CODED:
        base, _ = os_path_splitext(source_path)
        return base
    base, _ = os_path_splitext(os_path_basename(source_path))
    return f"{selected_output_path}{os_separator}{base}"


def check_if_file_is_video(file: str) -> bool:
    return os_path_splitext(file)[1].lower() in _supported_video_extensions_set

def prepare_output_image_filename(
        image_path:                 str, 
        selected_output_path:       str,
        selected_AI_model:          str, 
        input_resize_factor:        float, 
        output_resize_factor:       float,
        selected_image_extension:   str,
        selected_sharpening_amount: float
        ) -> str:
        
    output_path  = build_output_path_base(image_path, selected_output_path)
    output_path += build_name_suffix(selected_AI_model, input_resize_factor, output_resize_factor, selected_sharpening_amount)
    output_path += selected_image_extension

    return output_path


def get_image_mode(image: numpy_ndarray) -> str:
    shape = image.shape
    if len(shape) == 2:                      return "Grayscale"
    elif len(shape) == 3 and shape[2] == 3:  return "RGB"
    elif len(shape) == 3 and shape[2] == 4:  return "RGBA"

def resize_with_factor(image: numpy_ndarray, factor: float, interpolation: int) -> numpy_ndarray:
    # Resize by a scale factor, forcing even width/height (required by video encoders).
    height, width = get_image_resolution(image)
    new_width  = int(width  * factor)
    new_height = int(height * factor)
    if new_width  % 2 != 0: new_width  += 1
    if new_height % 2 != 0: new_height += 1
    return opencv_resize(image, (new_width, new_height), interpolation = interpolation)

def resize_with_output_factor(image: numpy_ndarray, output_resize_factor: float) -> numpy_ndarray:
    return resize_with_factor(image, output_resize_factor, INTER_LINEAR)

def convert_to_output_depth(image: numpy_ndarray, file_extension: str) -> numpy_ndarray:
    # 16-bit results are kept only by PNG and TIFF: the other formats are 8-bit and would saturate to white.
    if image.dtype == uint16 and file_extension.lower() not in (".png", ".tif", ".tiff"):
        return (image >> 8).astype(uint8)
    return image

def sharpen_and_save(target_path: str, upscaled_image: numpy_ndarray, amount: float, file_extension: str = ".jpg") -> None:
    # Unsharp mask on the AI output only, so source noise cannot leak back in.
    try:
        blurred = opencv_GaussianBlur(upscaled_image, (0, 0), sigmaX = 1.2)
        result  = opencv_addWeighted(upscaled_image, 1 + amount, blurred, -amount, 0)
        image_write(target_path, result, file_extension)

    except Exception as exception:
        print(f"[{app_name}] AI sharpening failed, saving unsharpened upscaled image: {exception}")
        image_write(target_path, upscaled_image, file_extension)


def get_available_AI_providers() -> list[str]:
    # Execution providers exposed by the installed ONNX Runtime build.
    try:
        return list(onnxruntime_get_available_providers())
    except Exception:
        return []

def is_directml_available() -> bool:
    return any("Dml" in provider or "DirectML" in provider for provider in get_available_AI_providers())

def get_AI_providers() -> list[str]:
    # Prefer DirectML (GPU); fall back to CPU when DirectML is not available.
    return ["DmlExecutionProvider"] if is_directml_available() else ["CPUExecutionProvider"]

def get_AI_engine_info() -> str:
    # Human-readable engine label, e.g. "AI engine 1.x.y + DirectML".
    try:
        AI_engine_version = onnxruntime_get_version_string()
        AI_provider_name  = "DirectML" if is_directml_available() else "CPU"
        return f"AI engine {AI_engine_version} + {AI_provider_name}"
    except Exception:
        return ""


def get_model_upscale_factor(selected_AI_model: str) -> int:
    # Upscale factor encoded in the model name (e.g. "BSRGANx4" -> 4).
    if   "x1" in selected_AI_model: return 1
    elif "x2" in selected_AI_model: return 2
    elif "x3" in selected_AI_model: return 3
    elif "x4" in selected_AI_model: return 4
    else:                           return 1

class AI_upscale:

    # CLASS INIT FUNCTIONS

    def __init__(
            self, 
            selected_AI_model:   str, 
            selected_gpu:        str, 
            input_resize_factor: float,
            tiles_resolution:    int,
            pin_video_shape:     bool = False,
        ):
        
        # Passed variables
        self.selected_AI_model   = selected_AI_model
        self.selected_gpu        = selected_gpu
        self.input_resize_factor = input_resize_factor
        self.tinysr_transformer_tile_size = TINYSR_TRANSFORMER_TILE_SIZE
        self.tiles_resolution    = min(tiles_resolution, TINYSR_INPUT_TILE_LIMIT) if selected_AI_model == TINYSR_MODEL_NAME else tiles_resolution
        self.pin_video_shape     = pin_video_shape

        # Calculated variables
        self.selected_AI_model_path = find_by_relative_path(f"AI-onnx{os_separator}{self.selected_AI_model}_fp16.onnx")
        self.upscale_factor         = get_model_upscale_factor(self.selected_AI_model)

        # Variable assigned later 
        self.inferenceSession = None
        self.input_name       = None
        self.onnx_input       = None
        self.tinysr_sessions  = None

    def _create_inferenceSession(
            self,
            model_path: str,
            dimension_overrides: Optional[dict[str, int]] = None,
            log_severity_level: Optional[int] = None,
        ) -> onnxruntime_InferenceSession:

        providers = get_AI_providers()

        # Only DirectML takes options; provider_options must match providers 1:1.
        provider_options = []
        for provider in providers:
            if provider == "DmlExecutionProvider":
                # selected_gpu is already resolved to a DirectML device_id ("0", "1", ...) or "Auto"
                if self.selected_gpu == "Auto":
                    provider_options.append({"performance_preference": "high_performance"})
                else:
                    provider_options.append({"device_id": str(self.selected_gpu)})
            else:
                provider_options.append({})

        sess_options                          = onnxruntime_SessionOptions()
        sess_options.enable_profiling         = False
        sess_options.intra_op_num_threads     = 1
        sess_options.graph_optimization_level = onnxruntime_GraphOptimizationLevel.ORT_ENABLE_ALL
        if log_severity_level is not None:
            sess_options.log_severity_level = log_severity_level
        if "DmlExecutionProvider" in providers:
            sess_options.enable_mem_pattern = False
            sess_options.execution_mode     = onnxruntime_ExecutionMode.ORT_SEQUENTIAL
        for dimension_name, dimension_size in (dimension_overrides or {}).items():
            sess_options.add_free_dimension_override_by_name(dimension_name, dimension_size)

        inference_session = onnxruntime_InferenceSession(
            path_or_bytes    = model_path,
            sess_options     = sess_options,
            providers        = providers,
            provider_options = provider_options,
        )

        return inference_session

    def _load_inferenceSession(self, input_shape: Optional[tuple[int, int]] = None) -> onnxruntime_InferenceSession:
        dimension_overrides = None
        if input_shape is not None:
            dimension_overrides = {"height": input_shape[0], "width": input_shape[1]}
        return self._create_inferenceSession(self.selected_AI_model_path, dimension_overrides)

    def _load_tinysr_sessions(
            self,
            input_shape: Optional[tuple[int, int]] = None,
        ) -> dict[str, tuple[onnxruntime_InferenceSession, str, str]]:
        process_height = process_width = None
        if input_shape is not None:
            process_height = ((input_shape[0] + 1) // 2 * 2) * TINYSR_MODEL_SCALE
            process_width = ((input_shape[1] + 1) // 2 * 2) * TINYSR_MODEL_SCALE

        model_paths = {
            "encoder": "tinysr_vae_encoder_fp16.onnx",
            "transformer": "tinysr_transformer_int8.onnx",
            "decoder": "tinysr_vae_decoder_fp16.onnx",
        }
        dimension_overrides = {
            "encoder": {"height": process_height, "width": process_width}
            if process_height is not None and process_width is not None else None,
            "transformer": {
                "latent_height": self.tinysr_transformer_tile_size,
                "latent_width": self.tinysr_transformer_tile_size,
            },
            "decoder": {
                "latent_height": process_height // 8,
                "latent_width": process_width // 8,
            } if process_height is not None and process_width is not None else None,
        }
        sessions = {}
        for component, file_name in model_paths.items():
            model_path = find_by_relative_path(os_path_join("AI-onnx", file_name))
            log_severity_level = ONNXRUNTIME_LOG_SEVERITY_ERROR if component == "transformer" else None
            session = self._create_inferenceSession(
                model_path,
                dimension_overrides[component],
                log_severity_level,
            )
            sessions[component] = (
                session,
                session.get_inputs()[0].name,
                session.get_outputs()[0].name,
            )
        return sessions

    # INTERNAL CLASS FUNCTIONS

    def calculate_target_resolution(self, image: numpy_ndarray) -> tuple:
        height, width = get_image_resolution(image)
        target_height = height * self.upscale_factor
        target_width  = width  * self.upscale_factor

        return target_height, target_width

    def resize_with_input_factor(self, image: numpy_ndarray) -> numpy_ndarray:
        interpolation = INTER_AREA if self.input_resize_factor < 1 else INTER_LINEAR
        return resize_with_factor(image, self.input_resize_factor, interpolation)



    # TILLING FUNCTIONS

    def image_need_tilling(self, image: numpy_ndarray) -> bool:
        height, width = get_image_resolution(image)
        return (height * width) > (self.tiles_resolution * self.tiles_resolution)

    def calculate_tiles_number(self, image: numpy_ndarray) -> tuple:
        
        height, width = get_image_resolution(image)

        tiles_x = (width  + self.tiles_resolution - 1) // self.tiles_resolution
        tiles_y = (height + self.tiles_resolution - 1) // self.tiles_resolution

        return tiles_x, tiles_y
    

    # AI CLASS FUNCTIONS

    def normalize_image(self, image: numpy_ndarray, original_dtype) -> tuple:
        # Integer sources have a fixed range, so tiles of one image always share it and no max() scan is needed.
        if original_dtype == uint8:
            max_range = 255.0
        elif original_dtype == uint16:
            max_range = 65535.0
        else:
            max_val   = numpy_max(image)
            max_range = 65535.0 if max_val > 256 else 255.0
        image /= max_range

        return image, max_range
    
    def preprocess_image(self, image: numpy_ndarray) -> numpy_ndarray:
        image = numpy_ascontiguousarray(numpy_transpose(image, (2, 0, 1)))
        image = numpy_expand_dims(image, axis=0)

        return image

    def onnxruntime_inference(self, image: numpy_ndarray) -> numpy_ndarray:
        self.onnx_input[self.input_name] = image
        return self.inferenceSession.run(None, self.onnx_input)[0]

    def postprocess_output(self, onnx_output: numpy_ndarray) -> numpy_ndarray:
        onnx_output = numpy_squeeze(onnx_output, axis=0)
        onnx_output = numpy_clip(onnx_output, 0, 1)
        onnx_output = numpy_transpose(onnx_output, (1, 2, 0))

        return onnx_output

    def de_normalize_image(self, onnx_output: numpy_ndarray, max_range: int) -> numpy_ndarray:    
        onnx_output *= max_range
        return onnx_output.astype(uint8) if max_range == 255 else onnx_output.astype(uint16)

    def run_model(self, image: numpy_ndarray) -> numpy_ndarray:
        # Three-channel float image in, upscaled and clipped image out.
        if self.selected_AI_model == TINYSR_MODEL_NAME:
            return self.run_tinysr(image)
        return self.postprocess_output(self.onnxruntime_inference(self.preprocess_image(image)))

    def _run_tinysr_transformer(self, latents: numpy_ndarray) -> numpy_ndarray:
        session, input_name, output_name = self.tinysr_sessions["transformer"]
        tile_size = self.tinysr_transformer_tile_size
        overlap = TINYSR_TRANSFORMER_TILE_OVERLAP
        height, width = latents.shape[-2:]
        padded_height = max(height, tile_size)
        padded_width = max(width, tile_size)
        padded_latents = numpy_pad(
            latents,
            ((0, 0), (0, 0), (0, padded_height - height), (0, padded_width - width)),
            mode="edge",
        )
        noise_sum = numpy_zeros(padded_latents.shape, dtype=float32)
        weights = numpy_zeros((1, 1, padded_height, padded_width), dtype=float32)
        weight_y = self._tile_feather_weights(tile_size, overlap)
        weight_x = self._tile_feather_weights(tile_size, overlap)
        tile_weights = (weight_y[:, None] * weight_x[None, :])[None, None, :, :]

        def tile_starts(size: int) -> list[int]:
            if size <= tile_size:
                return [0]
            starts = list(range(0, size - tile_size + 1, tile_size - overlap))
            final_start = size - tile_size
            if starts[-1] != final_start:
                starts.append(final_start)
            return starts

        for y in tile_starts(padded_height):
            for x in tile_starts(padded_width):
                tile = numpy_ascontiguousarray(
                    padded_latents[:, :, y : y + tile_size, x : x + tile_size]
                )
                noise = session.run([output_name], {input_name: tile})[0]
                if noise.shape != tile.shape:
                    raise ValueError(
                        f"TinySR transformer output shape {noise.shape} "
                        f"does not match input shape {tile.shape}"
                    )
                noise_sum[:, :, y : y + tile_size, x : x + tile_size] += noise * tile_weights
                weights[:, :, y : y + tile_size, x : x + tile_size] += tile_weights

        numpy_maximum(weights, 1e-6, out=weights)
        return (noise_sum / weights)[:, :, :height, :width]

    def run_tinysr(self, image: numpy_ndarray) -> numpy_ndarray:
        height, width = image.shape[:2]
        even_height = (height + 1) // 2 * 2
        even_width = (width + 1) // 2 * 2
        padded_image = numpy_pad(
            image,
            ((0, even_height - height), (0, even_width - width), (0, 0)),
            mode="edge",
        )
        process_height = even_height * TINYSR_MODEL_SCALE
        process_width = even_width * TINYSR_MODEL_SCALE
        model_input = opencv_resize(
            padded_image,
            (process_width, process_height),
            interpolation=INTER_CUBIC,
        )
        model_input = numpy_clip(model_input, 0, 1) * 2 - 1
        model_input = numpy_ascontiguousarray(
            numpy_expand_dims(numpy_transpose(model_input, (2, 0, 1)), axis=0),
            dtype=float32,
        )

        encoder, encoder_input, encoder_output = self.tinysr_sessions["encoder"]
        latents = encoder.run([encoder_output], {encoder_input: model_input})[0]
        noise = self._run_tinysr_transformer(latents * TINYSR_LATENT_SCALING_FACTOR)
        output_latents = (latents - noise) / TINYSR_LATENT_SCALING_FACTOR

        decoder, decoder_input, decoder_output = self.tinysr_sessions["decoder"]
        decoded = decoder.run([decoder_output], {decoder_input: output_latents})[0]
        if decoded.shape[-2:] != (process_height, process_width):
            raise ValueError(
                f"TinySR decoder output shape {decoded.shape[-2:]} "
                f"does not match expected shape {(process_height, process_width)}"
            )
        output = numpy_clip(decoded[0] * 0.5 + 0.5, 0, 1)
        output = numpy_transpose(output, (1, 2, 0))
        return output[: height * TINYSR_MODEL_SCALE, : width * TINYSR_MODEL_SCALE]

    def AI_upscale(self, image: numpy_ndarray) -> numpy_ndarray:
        original_dtype = image.dtype
        image          = image.astype(float32, copy=False)
        image_mode     = get_image_mode(image)
        image, norm_range = self.normalize_image(image, original_dtype)

        match image_mode:
            case "RGB":
                if self.selected_AI_model == TINYSR_MODEL_NAME:
                    image = opencv_cvtColor(image, COLOR_BGR2RGB)
                    output = opencv_cvtColor(self.run_model(image), COLOR_BGR2RGB)
                    return self.de_normalize_image(output, norm_range)
                return self.de_normalize_image(self.run_model(image), norm_range)
            
            case "RGBA":
                alpha = image[:, :, 3]
                image = image[:, :, :3]
                image = opencv_cvtColor(image, COLOR_BGR2RGB)

                image = image.astype(float32)
                alpha = alpha.astype(float32)

                # Image
                onnx_output_image = self.run_model(image)
                onnx_output_image = opencv_cvtColor(onnx_output_image, COLOR_BGR2RGBA)

                # Alpha
                alpha = numpy_expand_dims(alpha, axis=-1)
                alpha = numpy_repeat(alpha, 3, axis=-1)
                onnx_output_alpha = self.run_model(alpha)
                onnx_output_alpha = opencv_cvtColor(onnx_output_alpha, COLOR_RGB2GRAY)

                # Fusion Image + Alpha
                onnx_output_image[:, :, 3] = onnx_output_alpha
                return self.de_normalize_image(onnx_output_image, norm_range)
            
            case "Grayscale":
                image = opencv_cvtColor(image, COLOR_GRAY2RGB)
                output_image = opencv_cvtColor(self.run_model(image), COLOR_RGB2GRAY)
                return self.de_normalize_image(output_image, norm_range)

            case _:
                raise ValueError(f"Unsupported image shape: {image.shape}")

    def _tile_feather_weights(self, length: int, ramp: int) -> numpy_ndarray:
        # Linear 0->1 ramp at both ends so overlapping tiles blend without a visible seam.
        weights = numpy_ones(length, dtype = float32)
        r       = min(ramp, length // 2)  # r <= length//2 keeps the two ramps from overlapping
        if r > 0:
            edge               = numpy_arange(1, r + 1, dtype = float32) / (r + 1)
            weights[:r]        = edge
            weights[length-r:] = edge[::-1]
        return weights

    def AI_upscale_with_tilling(self, image: numpy_ndarray) -> numpy_ndarray:
        OVERLAP = 16

        tiles_x, tiles_y      = self.calculate_tiles_number(image)
        img_height, img_width = get_image_resolution(image)
        t_height, t_width     = self.calculate_target_resolution(image)
        uf                    = self.upscale_factor
        ramp                  = OVERLAP * uf

        tile_w = img_width  // tiles_x
        tile_h = img_height // tiles_y

        # Pad with reflect so every tile has OVERLAP pixels of context on each side
        pad_cfg = ((OVERLAP, OVERLAP), (OVERLAP, OVERLAP), (0, 0)) if len(image.shape) == 3 else ((OVERLAP, OVERLAP), (OVERLAP, OVERLAP))
        padded  = numpy_pad(image, pad_cfg, mode = 'reflect')

        image_mode = get_image_mode(image)
        channels   = 1 if image_mode == "Grayscale" else (4 if image_mode == "RGBA" else 3)

        # Accumulators padded by the ramp so every tile writes fully in-bounds.
        accumulator = numpy_zeros((t_height + 2*ramp, t_width + 2*ramp, channels), dtype = float32)
        weights     = numpy_zeros((t_height + 2*ramp, t_width + 2*ramp, 1),        dtype = float32)

        output_dtype = None
        for ty in range(tiles_y):
            for tx in range(tiles_x):
                cx0 = tx * tile_w
                cy0 = ty * tile_h
                cx1 = img_width  if tx == tiles_x - 1 else (tx + 1) * tile_w
                cy1 = img_height if ty == tiles_y - 1 else (ty + 1) * tile_h

                # Tile = core + OVERLAP on every side, taken from the reflect-padded image
                tile          = padded[cy0 : cy1 + 2*OVERLAP, cx0 : cx1 + 2*OVERLAP]
                upscaled_tile = self.AI_upscale(tile)
                output_dtype  = upscaled_tile.dtype
                if upscaled_tile.ndim == 2:
                    upscaled_tile = upscaled_tile[:, :, None]

                th, tw = upscaled_tile.shape[0], upscaled_tile.shape[1]

                # Feather mask: fades to 0 at the tile edges so neighbours blend in the overlap
                wy   = self._tile_feather_weights(th, ramp)
                wx   = self._tile_feather_weights(tw, ramp)
                mask = (wy[:, None] * wx[None, :])[:, :, None]

                # Top-left position inside the padded accumulator (always >= 0)
                y0 = cy0 * uf
                x0 = cx0 * uf

                accumulator[y0 : y0 + th, x0 : x0 + tw] += upscaled_tile.astype(float32) * mask
                weights[y0 : y0 + th, x0 : x0 + tw]     += mask

        # Remove the padding, normalize the blend, round, and cast back to uint8
        accumulator = accumulator[ramp : ramp + t_height, ramp : ramp + t_width]
        weights     = weights[ramp : ramp + t_height, ramp : ramp + t_width]
        numpy_maximum(weights, 1e-6, out = weights)
        blended = accumulator / weights + 0.5

        if image_mode == "Grayscale":
            return blended[:, :, 0].astype(output_dtype)
        return blended.astype(output_dtype)


    # PUBLIC FUNCTION

    def AI_orchestration(self, image: numpy_ndarray) -> numpy_ndarray:
        resized_image = self.resize_with_input_factor(image)
        needs_tilling = self.image_need_tilling(resized_image)

        if self.selected_AI_model == TINYSR_MODEL_NAME:
            if self.tinysr_sessions is None:
                input_shape = get_image_resolution(resized_image) if self.pin_video_shape and not needs_tilling else None
                self.tinysr_sessions = self._load_tinysr_sessions(input_shape)
        elif self.inferenceSession is None:
                input_shape = get_image_resolution(resized_image) if self.pin_video_shape and not needs_tilling else None
                self.inferenceSession = self._load_inferenceSession(input_shape)
                self.input_name       = self.inferenceSession.get_inputs()[0].name
                self.onnx_input       = { self.input_name: None }

        if needs_tilling:
            upscaled_image = self.AI_upscale_with_tilling(resized_image)
        else:
            upscaled_image = self.AI_upscale(resized_image)

        return upscaled_image


def load_user_preferences() -> UserPreferences:
    json_data = read_preferences_file(USER_PREFERENCE_PATH)
    if json_data is None: return UserPreferences()

    def option(key: str, options: list[str], default: str) -> str:
        return saved_option(json_data, key, options, default, MENU_LIST_SEPARATOR[0])

    if json_data.get("default_video_pipeline") == "Extract frames": json_data["default_video_pipeline"] = "On disk"

    return UserPreferences(
        app_zoom             = option("default_app_zoom",          zoom_option_list,       "100%"),
        app_theme            = option("default_app_theme",         app_theme_list,         app_theme_list[0]),
        ai_model             = option("default_AI_model",          AI_models_list,         AI_models_list[0]),
        ai_multithreading    = option("default_AI_multithreading", AI_multithreading_list, AI_multithreading_list[0]),
        gpu                  = json_data.get("default_gpu",                  gpus_list[0]),
        keep_frames          = json_data.get("default_keep_frames",          keep_frames_list[1]) == "ON",
        image_extension      = option("default_image_extension",   image_extension_list,   image_extension_list[0]),
        video_extension      = option("default_video_extension",   video_extension_list,   video_extension_list[0]),
        video_codec          = option("default_video_codec",       video_codec_list,       video_codec_list[0]),
        video_pipeline       = option("default_video_pipeline",    video_pipeline_list,    video_pipeline_list[0]),
        sharpening           = option("default_sharpening",        sharpening_list,        sharpening_list[1]),
        output_path          = json_data.get("default_output_path",          OUTPUT_PATH_CODED),
        input_resize_factor  = json_data.get("default_input_resize_factor",  str(50)),
        output_resize_factor = json_data.get("default_output_resize_factor", str(100)),
        vram_limiter         = json_data.get("default_VRAM_limiter",         str(4)),
    )


def save_user_preferences(preferences: UserPreferences) -> None:
    write_preferences_file(USER_PREFERENCE_PATH, {
        "default_app_zoom":             preferences.app_zoom,
        "default_app_theme":            preferences.app_theme,
        "default_AI_model":             preferences.ai_model,
        "default_AI_multithreading":    preferences.ai_multithreading,
        "default_gpu":                  preferences.gpu,
        "default_keep_frames":          "ON" if preferences.keep_frames else "OFF",
        "default_image_extension":      preferences.image_extension,
        "default_video_extension":      preferences.video_extension,
        "default_video_codec":          preferences.video_codec,
        "default_video_pipeline":       preferences.video_pipeline,
        "default_sharpening":           preferences.sharpening,
        "default_output_path":          preferences.output_path,
        "default_input_resize_factor":  preferences.input_resize_factor,
        "default_output_resize_factor": preferences.output_resize_factor,
        "default_VRAM_limiter":         preferences.vram_limiter,
    })


class VideoUpscaleTask:

    def __init__(
            self, 
            video_path:                 str,
            selected_output_path:       str,
            selected_AI_model:          str,
            selected_AI_multithreading: int, 
            selected_gpu:               str,
            tiles_resolution:           int,
            input_resize_factor:        float,
            output_resize_factor:       float,
            selected_sharpening_amount: float,
            selected_video_extension:   str,
            selected_video_codec:       str,
            ) -> None:
        
        # Passed variables
        self.video_path                 = video_path
        self.selected_output_path       = selected_output_path
        self.selected_AI_model          = selected_AI_model
        self.selected_AI_multithreading = selected_AI_multithreading
        self.selected_gpu               = selected_gpu
        self.tiles_resolution           = tiles_resolution
        self.input_resize_factor        = input_resize_factor
        self.output_resize_factor       = output_resize_factor
        self.selected_sharpening_amount = selected_sharpening_amount
        self.selected_video_codec       = selected_video_codec
        self.selected_video_extension   = selected_video_extension

        # Calculated variables

        # Upscale factor
        self.upscale_factor = get_model_upscale_factor(selected_AI_model)
        
        # 1. Target directory and video output path
        self.name_suffix       = build_name_suffix(selected_AI_model, input_resize_factor, output_resize_factor, selected_sharpening_amount)
        self.target_directory  = build_output_path_base(video_path, selected_output_path) + self.name_suffix
        self.video_output_path = self.target_directory + selected_video_extension

        # 2. FFMPEG encoding infos
        self.video_fps            = get_video_fps(self.video_path)
        self.effective_codec      = {"x264": "libx264", "x265": "libx265"}.get(self.selected_video_codec, self.selected_video_codec)

        # Variable calculated later
        self.extracted_frames_paths  = None
        self.extracted_frames_number = None
        self.upscaled_frame_paths    = None
        self.original_width          = None
        self.original_height         = None
        self.AI_input_height         = None
        self.AI_input_width          = None
        self.target_height           = None
        self.target_width            = None
        self.optimal_threads_number  = None
        self.frames_paths_to_upscale = None
        self.frames_chunks_list      = None
        self.upscaled_frames_counter = None
        self.encode_time_estimate    = 0.0  # seconds, added to the upscaling ETA so it covers the final encoding

    def _complete_init(self, extracted_frames_paths: list[str]):
        
        # Passed variables
        self.extracted_frames_paths = extracted_frames_paths

        # Calculated variables
        
        # 1. Number of extracted frames
        self.extracted_frames_number = len(self.extracted_frames_paths)

        # 2. Original video resolution / AI input resolution / video output resolution
        self.original_height, self.original_width = self._get_video_resolution(image_read(self.extracted_frames_paths[0]))

        self.AI_input_height, self.AI_input_width = self._calculate_input_resolution(
            original_height     = self.original_height,
            original_width      = self.original_width,
            input_resize_factor = self.input_resize_factor
        )
        self.target_height, self.target_width = self._calculate_output_resolution(
            AI_input_height      = self.AI_input_height,
            AI_input_width       = self.AI_input_width,
            upscale_factor       = self.upscale_factor,
            output_resize_factor = self.output_resize_factor
        )

        # 3. Upscaled frames paths
        self.upscaled_frame_paths = [self._prepare_output_video_frame_filename(path) for path in self.extracted_frames_paths]

        # 4. Optimal threads number
        self.optimal_threads_number = self._calculate_optimal_threads_number(
            tiles_resolution           = self.tiles_resolution,
            selected_AI_multithreading = self.selected_AI_multithreading
        )

        # 5. Already upscaled filter
        self.frames_paths_to_upscale = [
            (i, o) for i, o in zip(self.extracted_frames_paths, self.upscaled_frame_paths) 
            if not os_path_exists(o)
        ]
        
        # 6. Frames paths chuncks
        self.frames_chunks_list = [
            list(c) for c in numpy_array_split(self.frames_paths_to_upscale, self.optimal_threads_number)
        ]

        # 7. Already upscaled counter
        self.upscaled_frames_counter = self.extracted_frames_number - len(self.frames_paths_to_upscale)



    # Functions to calculate video file names

    def _prepare_output_video_frame_filename(self, frame_path: str) -> str:
        return os_path_splitext(frame_path)[0] + self.name_suffix + ".jpg"



    # Functions to calculate resolutions

    def _get_video_resolution(self, frame: numpy_ndarray) -> tuple[int, int]:
        return frame.shape[0], frame.shape[1]

    def _calculate_input_resolution(self, original_height: int, original_width: int, input_resize_factor: float) -> tuple[int, int]:
        
        aspect_ratio    = original_width / original_height
        AI_input_width  = round((original_width * input_resize_factor) / 2) * 2
        AI_input_height = round((AI_input_width / aspect_ratio) / 2) * 2

        return AI_input_height, AI_input_width
    
    def _calculate_output_resolution(self, AI_input_height: int, AI_input_width: int, upscale_factor: int, output_resize_factor: float) -> tuple[int, int]:

        aspect_ratio  = AI_input_width / AI_input_height
        target_width  = round((AI_input_width * upscale_factor * output_resize_factor) / 2) * 2
        target_height = round((target_width / aspect_ratio) / 2) * 2

        return target_height, target_width


    # Functions to calculate optimal threads number

    def _calculate_optimal_threads_number(self, tiles_resolution: int, selected_AI_multithreading: int) -> int:
        if self.selected_AI_model == TINYSR_MODEL_NAME:
            return max(1, selected_AI_multithreading)
        
        # 1 Calculate resized frame pixels

        AI_input_pixels_number = self.AI_input_height * self.AI_input_width
        # 2. Calculate max supported pixels
        max_supported_pixels                = tiles_resolution * tiles_resolution
        max_supported_frames_simultaneously = int(max_supported_pixels // AI_input_pixels_number)

        # 3. Calculate the suitable number of threads to use
        optimal_threads_number = min(max_supported_frames_simultaneously, selected_AI_multithreading)
        if optimal_threads_number <= 0: optimal_threads_number = 1

        return optimal_threads_number


def upscale_video_frames_async(video_frames_and_info_q: multiprocessing_Queue, event_stop_upscale_process: multiprocessing_Event, video_upscale_task: VideoUpscaleTask, frame_chunk: list[tuple[str, str]]) -> None: # type: ignore
    
    psutil_Process(os_getpid()).nice(psutil_IDLE_PRIORITY_CLASS)

    opencv_setNumThreads(1)

    AI_instance = AI_upscale(
        selected_AI_model   = video_upscale_task.selected_AI_model, 
        selected_gpu        = video_upscale_task.selected_gpu, 
        input_resize_factor = video_upscale_task.input_resize_factor, 
        tiles_resolution    = video_upscale_task.tiles_resolution,
        pin_video_shape     = True,
    )
    for input_path, output_path in frame_chunk:
        
        if event_stop_upscale_process.is_set(): break

        start_timer = timer()
                
        # Upscale frame
        starting_frame = image_read(input_path)
        upscaled_frame = AI_instance.AI_orchestration(starting_frame)

        # Calculate processing time
        end_timer       = timer()
        processing_time = round((end_timer - start_timer), 3)

        # Add things in queue, giving up if a stop arrives while the queue is full
        while True:
            try:
                video_frames_and_info_q.put_nowait(
                    {
                        "upscaled_frame":      upscaled_frame,
                        "upscaled_frame_path": output_path,
                        "processing_time":     processing_time
                    }
                )
                break
            except Full:
                if event_stop_upscale_process.is_set(): return
                sleep(0.1)


def encode_upscaled_video_with_ffmpeg(
        process_status_q: multiprocessing_Queue,
        event_stop_upscale_process: multiprocessing_Event,
        file_number: int,
        video_upscale_task: VideoUpscaleTask,
        ) -> None:
    frame_paths = [path for path in video_upscale_task.upscaled_frame_paths if os_path_exists(path)]
    total_frames = len(frame_paths)
    if total_frames == 0: raise RuntimeError("No upscaled frames available for video encoding")
    missing_frames = len(video_upscale_task.upscaled_frame_paths) - total_frames
    if missing_frames > 0: raise RuntimeError(f"{missing_frames} upscaled frames are missing: encoding would drop them and desynchronize the audio")
    encoded_frame_count = [0]
    startupinfo = get_subprocess_startupinfo()
    subtitle_streams = get_subtitle_streams(FFMPEG_EXE_PATH, str(video_upscale_task.video_path))

    for current_codec in codecs_with_fallback(video_upscale_task.effective_codec):
        encoded_frame_count[0] = 0
        error_lines = create_ffmpeg_error_lines()

        try:
            encoding_command = [
                str(FFMPEG_EXE_PATH),
                "-y",
                "-loglevel",   "error",
                "-progress",   "pipe:1",
                "-nostats",
                "-f",          "rawvideo",
                "-pix_fmt",    "bgr24",
                "-s:v",        f"{video_upscale_task.target_width}x{video_upscale_task.target_height}",
                "-r",          str(video_upscale_task.video_fps),
                "-i",          "pipe:0",
                "-i",          str(video_upscale_task.video_path),
                *get_video_output_arguments(
                    str(current_codec),
                    video_upscale_task.video_fps,
                    str(video_upscale_task.video_output_path),
                    subtitle_streams,
                ),
                "-vf",         "format=yuv420p",
                "-color_range","tv",
                str(video_upscale_task.video_output_path),
            ]

            frame_data = (
            memoryview(resize_video_frame_to_target(
                image_read(frame_path),
                video_upscale_task.target_width,
                video_upscale_task.target_height,
            )).cast("B")
            for frame_path in frame_paths
            )
            ffmpeg_process = run_ffmpeg_with_rawvideo_progress(
            command=encoding_command,
            frame_data=frame_data,
            frame_counter=encoded_frame_count,
            error_lines=error_lines,
            total_frames=total_frames,
            status_prefix=f"{file_number}. Encoding upscaled video",
            process_status_q=process_status_q,
            event_stop=event_stop_upscale_process,
            startupinfo=startupinfo,
            idle_priority=True,
            )
            if ffmpeg_process is None: return
            if ffmpeg_process.returncode != 0:
                raise RuntimeError(format_ffmpeg_error(f"FFmpeg encoder {current_codec} failed", ffmpeg_process.returncode, error_lines))
            break

        except Exception as exception:
            if current_codec != "libx264":
                write_process_status(process_status_q, f"{file_number}. Encoding upscaled video (x264 fallback)")
                delete_file(video_upscale_task.video_output_path)
                continue
            raise RuntimeError(f"Video encoding failed with all codecs: {exception}") from exception


def upscale_video_on_disk(
        process_status_q:           multiprocessing_Queue,
        video_frames_and_info_q:    multiprocessing_Queue,
        event_stop_upscale_process: multiprocessing_Event, # type: ignore
        video_path:                 str, 
        file_number:                int,
        selected_output_path:       str,
        selected_AI_model:          str,
        selected_sharpening_amount: float,
        selected_AI_multithreading: int,
        selected_gpu:               str,
        input_resize_factor:        float,
        output_resize_factor:       float,
        tiles_resolution:           int, 
        selected_video_extension:   str,
        selected_video_codec:       str,
        selected_keep_frames:       bool,
        ) -> None:
    
    # Internal functions

    def get_frames_for_resume(target_directory: str, selected_AI_model: str) -> list[str]:

        if not os_path_exists(target_directory): return []
        directory_files      = os_listdir(target_directory)
        upscaled_frames_path = [f for f in directory_files if selected_AI_model in f and not f.endswith(".partial")]
        if len(upscaled_frames_path) <= 1: return []
        original_frames_path = [f for f in directory_files if f.endswith('.jpg') and selected_AI_model not in f]

        return natsorted([os_path_join(target_directory, f) for f in original_frames_path])

    def extract_video_frames(
            process_status_q:           multiprocessing_Queue,
            event_stop_upscale_process: multiprocessing_Event, # type: ignore
            file_number:                int,
            target_directory:           str,
            video_path:                 str,
            ) -> list[str]:

        extracted_frame_count = [0]

        # 1. Get total number of frames and fps
        video_capture       = opencv_VideoCapture(video_path)
        video_frames_number = int(video_capture.get(CAP_PROP_FRAME_COUNT))
        video_fps           = sanitize_fps(video_capture.get(CAP_PROP_FPS))
        video_capture.release()

        # 2. Create directory to extract frames
        create_work_directory(target_directory)

        # 3. FFMPEG extraction command (-progress pipe:1 reports "frame=N" lines, -nostats silences stderr)
        output_pattern = os_path_join(target_directory, "frame_%03d.jpg")
        extraction_command = [
            FFMPEG_EXE_PATH,
            "-y",
            "-loglevel",   "error",
            "-progress",   "pipe:1",
            "-nostats",
            "-threads",    "0",
            "-err_detect", "ignore_err",
            "-hwaccel",    "auto",
            "-i",          video_path,
            "-vf",         f"fps={video_fps}",
            "-an",
            "-qscale:v",   "3",
            output_pattern
        ]

        # 4. Execute FFMPEG command
        error_lines    = create_ffmpeg_error_lines()
        ffmpeg_process = run_ffmpeg_with_progress(
            command          = extraction_command,
            frame_counter    = extracted_frame_count,
            error_lines      = error_lines,
            total_frames     = video_frames_number,
            status_prefix    = f"{file_number}. Extracting video frames",
            process_status_q = process_status_q,
            event_stop       = event_stop_upscale_process,
            startupinfo      = get_subprocess_startupinfo(),
            idle_priority    = True,
        )
        if ffmpeg_process is None: return []

        # 5. Get extracted frames paths and return
        extracted_files = [
            os_path_join(target_directory, f)
            for f in natsorted(os_listdir(target_directory))
            if f.endswith(".jpg") and f.startswith("frame_")
        ]
        if not extracted_files: raise RuntimeError(format_ffmpeg_error("Frame extraction failed", ffmpeg_process.returncode, error_lines))

        return extracted_files

    def update_video_process_status(
            process_status_q:        multiprocessing_Queue, 
            file_number:             int,
            upscaled_count:          int,
            extracted_frames_number: int,
            average_processing_time: float,
            encode_time_estimate:    float
            ) -> None:

        # The ETA covers the upscaling still to do plus the final encoding
        frames_left  = extracted_frames_number - upscaled_count
        seconds_left = average_processing_time * frames_left + encode_time_estimate
        time_left    = calculate_time_to_complete_video(seconds_left, 1)

        if time_left != "":
            percent = int((upscaled_count / extracted_frames_number) * 100)
            write_process_status(process_status_q, f"{file_number}. Upscaling video {percent}% ({time_left})")

    def manage_upscaled_frames_save_on_disk(
            process_status_q:                multiprocessing_Queue,
            video_frames_and_info_q:         multiprocessing_Queue,
            event_stop_upscale_process:      multiprocessing_Event, # type: ignore
            event_stop_upscaled_save_thread: multiprocessing_Event, # type: ignore
            file_number:                     int,
            video_upscale_task:              VideoUpscaleTask,
            ) -> None:

        opencv_setNumThreads(1)

        def _internal_save_frame(upscaled_frame: numpy_ndarray, upscaled_frame_path: str, selected_sharpening_amount: float) -> None:

            # Written under a temporary name: a frame interrupted by a stop must not be taken for finished on resume
            temporary_frame_path = f"{upscaled_frame_path}.partial"
            if selected_sharpening_amount > 0:
                sharpen_and_save(temporary_frame_path, upscaled_frame, selected_sharpening_amount)
            else:
                image_write(temporary_frame_path, upscaled_frame, ".jpg", jpeg_quality=90)
            os_replace(temporary_frame_path, upscaled_frame_path)


        # Main
        current_upscaled_count = video_upscale_task.upscaled_frames_counter
        UPDATE_STATUS_TIMER    = 3.0
        processing_times_list  = []
        last_update_time       = timer()

        with ThreadPoolExecutor(max_workers=4) as executor:
            threads_set = set()

            while True:
                if event_stop_upscale_process.is_set(): break

                if event_stop_upscaled_save_thread.is_set() and video_frames_and_info_q.empty(): break

                try:
                    item = video_frames_and_info_q.get_nowait()
                    current_upscaled_count += 1
                except Empty:
                    sleep(0.1)
                    continue

                upscaled_frame      = item["upscaled_frame"]
                upscaled_frame_path = item["upscaled_frame_path"]
                processing_time     = item["processing_time"]

                processing_times_list.append(processing_time/video_upscale_task.optimal_threads_number)

                threads_set.add(
                    executor.submit(
                        _internal_save_frame,
                        upscaled_frame,
                        upscaled_frame_path,
                        video_upscale_task.selected_sharpening_amount
                    )
                )

                now = timer()
                if now - last_update_time >= UPDATE_STATUS_TIMER:
                    last_update_time = now

                    done_threads = {t for t in threads_set if t.done()}
                    threads_set -= done_threads
                    for t in done_threads: t.result()  # a failed save (e.g. disk full) must not go unnoticed

                    if processing_times_list:
                        update_video_process_status(
                            process_status_q        = process_status_q,
                            file_number             = file_number,
                            upscaled_count          = current_upscaled_count,
                            extracted_frames_number = video_upscale_task.extracted_frames_number,
                            average_processing_time = numpy_mean(processing_times_list),
                            encode_time_estimate    = video_upscale_task.encode_time_estimate
                        )
                        processing_times_list = []

            for t in threads_set: t.result()

    def upscale_video_frames(
            process_status_q:           multiprocessing_Queue,
            video_frames_and_info_q:    multiprocessing_Queue,
            event_stop_upscale_process: multiprocessing_Event, # type: ignore
            file_number:                int,
            video_upscale_task:         VideoUpscaleTask
            ) -> None:

        event_stop_upscaled_save_thread = multiprocessing_Event()
        
        if not video_upscale_task.frames_paths_to_upscale: # 2. NO frames to upscale - set event save thread to close and exit
            write_process_status(process_status_q, f"{file_number}. All frames already upscaled!")
            event_stop_upscaled_save_thread.set()
            return
        else: # 3. If there are frames to upscale - start thread to save upscaled frames on disk
            save_errors = []

            def run_save_thread() -> None:
                # A failing save thread stops the workers, otherwise they would wait forever on the full queue
                try:
                    manage_upscaled_frames_save_on_disk(
                        process_status_q,
                        video_frames_and_info_q,
                        event_stop_upscale_process,
                        event_stop_upscaled_save_thread,
                        file_number,
                        video_upscale_task
                    )
                except Exception as exception:
                    save_errors.append(exception)
                    event_stop_upscale_process.set()

            save_thread = Thread(target = run_save_thread)
            save_thread.start()
            
            # 4. Start upscale process
            write_process_status(process_status_q, f"{file_number}. Upscaling video ({video_upscale_task.optimal_threads_number} threads)")
            try:
                with multiprocessing_Pool(video_upscale_task.optimal_threads_number) as pool:
                    pool.starmap(
                        upscale_video_frames_async,
                        zip(
                            repeat(video_frames_and_info_q),
                            repeat(event_stop_upscale_process),
                            repeat(video_upscale_task),
                            video_upscale_task.frames_chunks_list,
                        )
                    )
            finally:
                # 5. Signal the save thread and wait for it: every queued frame must be on disk before encoding
                write_process_status(process_status_q, f"{file_number}. Finalizing upscaling")
                event_stop_upscaled_save_thread.set()
                save_thread.join()

            if save_errors: raise RuntimeError(f"Could not save the upscaled frames: {save_errors[0]}") from save_errors[0]

    def encode_upscaled_video(process_status_q: multiprocessing_Queue, video_upscale_task: VideoUpscaleTask) -> None:
        encode_upscaled_video_with_ffmpeg(
            process_status_q,
            event_stop_upscale_process,
            file_number,
            video_upscale_task,
        )

    
    # Main function

    # 1. Preparation
    video_upscale_task = VideoUpscaleTask(
        video_path                  = video_path,
        selected_output_path        = selected_output_path,
        selected_AI_model           = selected_AI_model,
        selected_AI_multithreading  = selected_AI_multithreading,
        selected_gpu                = selected_gpu,
        tiles_resolution            = tiles_resolution,
        input_resize_factor         = input_resize_factor,
        output_resize_factor        = output_resize_factor,
        selected_sharpening_amount  = selected_sharpening_amount,
        selected_video_extension    = selected_video_extension,
        selected_video_codec        = selected_video_codec
    )
        
    extracted_frames_paths = get_frames_for_resume(video_upscale_task.target_directory, video_upscale_task.selected_AI_model)
    extraction_seconds     = 0.0

    if extracted_frames_paths:
        write_process_status(process_status_q, f"{file_number}. Resume video upscaling")
    else:
        write_process_status(process_status_q, f"{file_number}. Extracting video frames")
        extraction_start_time  = timer()
        extracted_frames_paths = extract_video_frames(
            process_status_q           = process_status_q,
            event_stop_upscale_process = event_stop_upscale_process,
            file_number                = file_number,
            target_directory           = video_upscale_task.target_directory,
            video_path                 = video_path
        )
        extraction_seconds = timer() - extraction_start_time
    
    if not extracted_frames_paths: return

    video_upscale_task._complete_init(extracted_frames_paths)

    # Encoding handles about as many frames per second as the extraction did: used for the upscaling ETA (a resume has no measure)
    video_upscale_task.encode_time_estimate = extraction_seconds


    # 2. Upscaling video frames
    write_process_status(process_status_q, f"{file_number}. Upscaling video") 
    upscale_video_frames(
        process_status_q           = process_status_q, 
        video_frames_and_info_q    = video_frames_and_info_q,
        event_stop_upscale_process = event_stop_upscale_process,
        file_number                = file_number,
        video_upscale_task         = video_upscale_task
    )


    # 3. Video encoding
    if event_stop_upscale_process.is_set(): return
    write_process_status(process_status_q, f"{file_number}. Encoding upscaled video")
    encode_upscaled_video(process_status_q, video_upscale_task)


    # 4. Delete frames folder
    if not selected_keep_frames:
        write_process_status(process_status_q, f"{file_number}. Removing video frames")
        if os_path_exists(video_upscale_task.target_directory): remove_directory(video_upscale_task.target_directory)


FINALIZE_WORKERS_NUMBER = 2  # threads that resize/sharpen the upscaled frames (OpenCV releases the GIL)
STATUS_INTERVAL_SECONDS = 2.0
RECENT_SAMPLES_NUMBER   = 5  # status updates used to measure the recent speed for the ETA

def upscale_video_in_memory(
        process_status_q:           Optional[Any],
        event_stop_upscale_process: Optional[Any],
        video_path:                 str,
        file_number:                int,
        selected_output_path:       str,
        selected_AI_model:          str,
        selected_sharpening_amount: float,
        selected_AI_multithreading: int,
        selected_gpu:               str,
        input_resize_factor:        float,
        output_resize_factor:       float,
        tiles_resolution:           int,
        selected_video_extension:   str,
        selected_video_codec:       str,
        ) -> Optional[str]:

    """Upscale and encode a video without writing individual frames to disk."""

    # Internal functions

    class InMemoryVideoEncoderError(RuntimeError):
        pass

    def finalize_frame(upscaled_frame: numpy_ndarray) -> numpy_ndarray:

        upscaled_frame = resize_with_output_factor(upscaled_frame, output_resize_factor)

        if upscaled_frame.dtype != uint8: raise TypeError(f"Expected uint8 upscaled frame, got {upscaled_frame.dtype}")

        if upscaled_frame.ndim == 2: upscaled_frame = numpy_repeat(upscaled_frame[:, :, None], 3, axis=2)
        elif upscaled_frame.ndim == 3 and upscaled_frame.shape[2] == 4: upscaled_frame = upscaled_frame[:, :, :3]
        elif upscaled_frame.ndim != 3 or upscaled_frame.shape[2] != 3: raise ValueError(f"Unsupported upscaled frame shape: {upscaled_frame.shape}")

        if selected_sharpening_amount > 0:
            blurred = opencv_GaussianBlur(upscaled_frame, (0, 0), sigmaX=1.2)
            upscaled_frame = opencv_addWeighted(
                upscaled_frame,
                1 + selected_sharpening_amount,
                blurred,
                -selected_sharpening_amount,
                0,
                dtype=CV_8U,
            )

        return numpy_ascontiguousarray(upscaled_frame)

    def build_encoding_command(codec: str, frame_width: int, frame_height: int, output_path: str) -> list[str]:

        command = [
            str(FFMPEG_EXE_PATH),
            "-y",
            "-loglevel",    "error",
            "-f",           "rawvideo",
            "-pix_fmt",     "bgr24",
            "-s:v",         f"{frame_width}x{frame_height}",
            "-r",           str(video_upscale_task.video_fps),
            "-i",           "pipe:0",
            "-i",           video_path,
            *get_video_output_arguments(codec, video_upscale_task.video_fps, output_path, get_subtitle_streams(FFMPEG_EXE_PATH, video_path)),
            "-vf",          "format=yuv420p",
            "-color_range", "tv",
        ]
        command.append(output_path)
        return command

    def update_in_memory_progress(processed_frames: int, total_frames: int, recent_samples: deque) -> None:
        if process_status_q is None or total_frames <= 0: return

        percent = min(int(processed_frames * 100 / total_frames), 100)
        status = f"{file_number}. Upscaling video {percent}%"

        # ETA from the recent speed: model loading and pipeline fill-up would inflate an average over the whole run
        (oldest_time, oldest_frames), (newest_time, _) = recent_samples[0], recent_samples[-1]
        if processed_frames > oldest_frames and newest_time > oldest_time:
            time_per_frame = (newest_time - oldest_time) / (processed_frames - oldest_frames)
            time_left = calculate_time_to_complete_video(time_per_frame, max(total_frames - processed_frames, 0))
            if time_left: status += f" ({time_left})"
        write_process_status(process_status_q, status)

    def read_video_frames(video_capture: Any) -> Iterator[numpy_ndarray]:
        while True:
            has_frame, frame = video_capture.read()
            if not has_frame: return
            yield frame

    def stop_requested() -> bool:
        return event_stop_upscale_process is not None and event_stop_upscale_process.is_set()

    def calculate_workers_number() -> int:
        # Use the same model-aware worker limit as the on-disk pipeline.
        video_capture = opencv_VideoCapture(video_path)
        frame_width   = round(video_capture.get(CAP_PROP_FRAME_WIDTH))
        frame_height  = round(video_capture.get(CAP_PROP_FRAME_HEIGHT))
        video_capture.release()

        video_upscale_task.AI_input_height, video_upscale_task.AI_input_width = video_upscale_task._calculate_input_resolution(
            frame_height, frame_width, input_resize_factor
        )
        return video_upscale_task._calculate_optimal_threads_number(tiles_resolution, selected_AI_multithreading)

    def calculate_max_frames_in_flight(workers_number: int) -> int:
        # Keeps every stage busy with some slack, within a quarter of the free RAM.
        target_height, target_width = video_upscale_task._calculate_output_resolution(
            video_upscale_task.AI_input_height, video_upscale_task.AI_input_width, video_upscale_task.upscale_factor, output_resize_factor
        )
        frames_in_memory_budget = psutil_virtual_memory().available // 4 // (target_height * target_width * 3)
        return max(workers_number + 2, min(workers_number * 2 + FINALIZE_WORKERS_NUMBER + 2, frames_in_memory_budget))

    def encode_video_pass(codec: str) -> Optional[int]:

        video_capture = opencv_VideoCapture(video_path)
        if not video_capture.isOpened():
            video_capture.release()
            raise RuntimeError(f"Could not open video: {video_path}")

        upscaled_frames = process_in_order(
            stages        = [AI_workers, [finalize_frame] * FINALIZE_WORKERS_NUMBER],
            items         = read_video_frames(video_capture),
            max_in_flight = max_frames_in_flight,
            should_stop   = stop_requested,
        )

        ffmpeg_process = None
        error_thread   = None
        error_lines    = create_ffmpeg_error_lines()

        def raise_encoder_error(message: str, cause: Optional[Exception] = None) -> None:
            return_code = ffmpeg_process.wait()
            error_thread.join(timeout = 5)
            raise InMemoryVideoEncoderError(format_ffmpeg_error(message, return_code, error_lines)) from cause

        try:
            total_frames = int(video_capture.get(CAP_PROP_FRAME_COUNT))

            first_frame = next(upscaled_frames, None)
            if first_frame is None:
                if stop_requested(): return None
                raise RuntimeError(f"Could not decode the first video frame: {video_path}")

            frame_height, frame_width = get_image_resolution(first_frame)

            ffmpeg_process = subprocess_Popen(
                build_encoding_command(
                    codec,
                    frame_width,
                    frame_height,
                    temporary_output_path,
                ),
                stdin       = subprocess_PIPE,
                stdout      = subprocess_DEVNULL,
                stderr      = subprocess_PIPE,
                startupinfo = get_subprocess_startupinfo(),
            )
            error_thread = start_ffmpeg_error_reader(ffmpeg_process.stderr, error_lines)
            ffmpeg_stdin = ffmpeg_process.stdin
            if ffmpeg_stdin is None: raise RuntimeError("FFmpeg stdin pipe was not created")

            processed_frames = 0
            last_status_time = timer()
            recent_samples   = deque(maxlen = RECENT_SAMPLES_NUMBER)  # (time, frames done) of the latest updates
            for upscaled_frame in chain([first_frame], upscaled_frames):
                if stop_requested(): break

                if upscaled_frame.shape[:2] != (frame_height, frame_width): raise ValueError("Video frame dimensions changed during processing")
                try:
                    ffmpeg_stdin.write(memoryview(upscaled_frame).cast("B"))
                except OSError as exception:
                    raise_encoder_error(f"FFmpeg encoder {codec} stopped while receiving frames", exception)

                processed_frames += 1
                now = timer()
                if processed_frames == 1: recent_samples.append((now, processed_frames))  # starts the speed measure after the warm-up
                if now - last_status_time >= STATUS_INTERVAL_SECONDS:
                    last_status_time = now
                    recent_samples.append((now, processed_frames))
                    update_in_memory_progress(processed_frames, total_frames, recent_samples)

            if stop_requested():
                stop_ffmpeg_process(ffmpeg_process)
                return None

            try:
                ffmpeg_stdin.close()
            except OSError as exception:
                raise_encoder_error(f"FFmpeg encoder {codec} stopped while receiving frames", exception)
            if ffmpeg_process.wait() != 0: raise_encoder_error(f"FFmpeg encoder {codec} failed")
            return processed_frames

        finally:
            upscaled_frames.close()  # joins the reader thread, which must end before the capture is released
            video_capture.release()
            if ffmpeg_process is not None:
                if ffmpeg_process.stdin is not None and not ffmpeg_process.stdin.closed:
                    try:
                        ffmpeg_process.stdin.close()
                    except OSError:
                        pass
                stop_ffmpeg_process(ffmpeg_process)
            if error_thread is not None: error_thread.join(timeout = 5)

    def encode_with_fallback() -> Optional[str]:

        codecs_to_try = codecs_with_fallback(video_upscale_task.effective_codec)

        for codec_index, codec in enumerate(codecs_to_try):
            if process_status_q is not None: write_process_status(process_status_q, f"{file_number}. Upscaling video in memory")
            try:
                processed_frames = encode_video_pass(codec)
            except InMemoryVideoEncoderError:
                if codec_index == len(codecs_to_try) - 1: raise
                if os_path_exists(temporary_output_path): os_remove(temporary_output_path)
                if process_status_q is not None: write_process_status(process_status_q, f"{file_number}. Video encoder fallback to x264")
                continue

            if processed_frames is None: return None
            if processed_frames == 0: raise RuntimeError(f"No frames were processed from: {video_path}")

            os_replace(temporary_output_path, video_upscale_task.video_output_path)
            if process_status_q is not None: write_process_status(process_status_q, f"{file_number}. In-memory video upscale completed")
            return video_upscale_task.video_output_path

        raise RuntimeError("Video encoding failed with all available codecs")

    # Main function

    # 1. Prepare video task and one AI instance (own session) per worker
    video_upscale_task = VideoUpscaleTask(
        video_path                 = video_path,
        selected_output_path       = selected_output_path,
        selected_AI_model          = selected_AI_model,
        selected_AI_multithreading = selected_AI_multithreading,
        selected_gpu               = selected_gpu,
        tiles_resolution           = tiles_resolution,
        input_resize_factor        = input_resize_factor,
        output_resize_factor       = output_resize_factor,
        selected_sharpening_amount = selected_sharpening_amount,
        selected_video_extension   = selected_video_extension,
        selected_video_codec       = selected_video_codec,
    )

    workers_number       = calculate_workers_number()
    max_frames_in_flight = calculate_max_frames_in_flight(workers_number)

    AI_instance_arguments = {
        "selected_AI_model":   selected_AI_model,
        "selected_gpu":        selected_gpu,
        "input_resize_factor": input_resize_factor,
        "tiles_resolution":    tiles_resolution,
        "pin_video_shape":     True,
    }

    # 2. Prepare output paths
    output_directory = os_path_dirname(video_upscale_task.video_output_path)
    if output_directory and not os_path_exists(output_directory): os_makedirs(output_directory, mode=0o777)

    output_stem, output_extension = os_path_splitext(video_upscale_task.video_output_path)
    temporary_output_path = f"{output_stem}.{os_getpid()}.partial{output_extension}"

    # 3. Encode with x264 fallback; extra AI workers run as processes (WorkerProcess)
    AI_worker_processes: list[WorkerProcess] = []
    try:
        if workers_number == 1:
            AI_workers = [AI_upscale(**AI_instance_arguments).AI_orchestration]
        else:
            AI_worker_processes = [WorkerProcess(AI_upscale, AI_instance_arguments) for _ in range(workers_number)]
            AI_workers = AI_worker_processes
        return encode_with_fallback()
    finally:
        for AI_worker_process in AI_worker_processes: AI_worker_process.close()
        if os_path_exists(temporary_output_path): os_remove(temporary_output_path)


def upscale_orchestrator(
        process_status_q:           multiprocessing_Queue,
        video_frames_and_info_q:    multiprocessing_Queue,
        event_stop_upscale_process: multiprocessing_Event, # type: ignore

        selected_file_list:         list[str],
        selected_output_path:       str,
        selected_AI_model:          str,
        selected_AI_multithreading: int,
        input_resize_factor:        float,
        output_resize_factor:       float,
        selected_gpu:               str,
        tiles_resolution:           int,
        selected_sharpening_amount: float,
        selected_keep_frames:       bool,
        selected_image_extension:   str,
        selected_video_extension:   str,
        selected_video_codec:       str,
        selected_video_pipeline:    str,
        ) -> None:

    try:
        AI_instance_for_images = None

        how_many_files = len(selected_file_list)
        for file_number in range(how_many_files):
            if event_stop_upscale_process.is_set(): return
            
            file_path   = selected_file_list[file_number]
            file_number = file_number + 1

            if not os_path_exists(file_path):
                raise FileNotFoundError(f"File not found (moved, renamed or deleted?): {file_path}")

            if check_if_file_is_video(file_path):
                if selected_video_pipeline == "In-memory":
                    upscale_video_in_memory(
                        process_status_q           = process_status_q,
                        event_stop_upscale_process  = event_stop_upscale_process,
                        video_path                  = file_path,
                        file_number                 = file_number,
                        selected_output_path        = selected_output_path,
                        selected_AI_model           = selected_AI_model,
                        selected_sharpening_amount  = selected_sharpening_amount,
                        selected_AI_multithreading  = selected_AI_multithreading,
                        selected_gpu                = selected_gpu,
                        input_resize_factor         = input_resize_factor,
                        output_resize_factor        = output_resize_factor,
                        tiles_resolution            = tiles_resolution,
                        selected_video_extension    = selected_video_extension,
                        selected_video_codec        = selected_video_codec,
                    )
                else:
                    upscale_video_on_disk(
                        process_status_q            = process_status_q,
                        video_frames_and_info_q     = video_frames_and_info_q,
                        event_stop_upscale_process  = event_stop_upscale_process,
                        video_path                  = file_path, 
                        file_number                 = file_number,
                        selected_output_path        = selected_output_path, 
                        selected_AI_model           = selected_AI_model, 
                        selected_sharpening_amount  = selected_sharpening_amount,
                        selected_AI_multithreading  = selected_AI_multithreading,
                        selected_gpu                = selected_gpu,
                        input_resize_factor         = input_resize_factor,
                        output_resize_factor        = output_resize_factor,
                        tiles_resolution            = tiles_resolution,
                        selected_video_extension    = selected_video_extension,
                        selected_video_codec        = selected_video_codec,
                        selected_keep_frames        = selected_keep_frames,
                    )
            else:
                if AI_instance_for_images is None:
                    AI_instance_for_images = AI_upscale(selected_AI_model, selected_gpu, input_resize_factor, tiles_resolution)
                
                upscale_image(
                    process_status_q         = process_status_q,
                    image_path               = file_path, 
                    file_number              = file_number,
                    selected_output_path     = selected_output_path,
                    AI_instance              = AI_instance_for_images,
                    selected_AI_model        = selected_AI_model,
                    selected_image_extension = selected_image_extension, 
                    input_resize_factor      = input_resize_factor, 
                    output_resize_factor     = output_resize_factor,
                    selected_sharpening_amount = selected_sharpening_amount
                )

        if not event_stop_upscale_process.is_set(): write_process_status(process_status_q, f"{COMPLETED_STATUS}")

    except Exception as exception:
        error_message = str(exception)
        write_process_status(process_status_q, f"{ERROR_STATUS} {error_message}")


def upscale_image(
        process_status_q:           multiprocessing_Queue,
        image_path:                 str, 
        file_number:                int,
        selected_output_path:       str,
        AI_instance:                AI_upscale,
        selected_AI_model:          str,
        selected_image_extension:   str,
        input_resize_factor:        float, 
        output_resize_factor:       float,
        selected_sharpening_amount: float
        ) -> None:
    
    write_process_status(process_status_q, f"{file_number}. Upscaling image")

    # 1. Read the image file
    starting_image = image_read(image_path)
    if starting_image is None: raise ValueError(f"Cannot read the image (corrupted or unsupported format): {image_path}")

    # 2. Prepare upscaled image path
    upscaled_image_path = prepare_output_image_filename(image_path, selected_output_path, selected_AI_model, input_resize_factor, output_resize_factor, selected_image_extension, selected_sharpening_amount)
    
    # 3. Upscale the image
    upscaled_image = AI_instance.AI_orchestration(starting_image)
    
    # 4. Resize the image with output scale, in the bit depth the output format can store
    upscaled_image = resize_with_output_factor(upscaled_image, output_resize_factor) 
    upscaled_image = convert_to_output_depth(upscaled_image, selected_image_extension)

    # 5. Sharpen the upscaled image OR save it as-is
    if selected_sharpening_amount > 0:
        sharpen_and_save(
            target_path    = upscaled_image_path, 
            upscaled_image = upscaled_image, 
            amount         = selected_sharpening_amount, 
            file_extension = selected_image_extension
        )
    else:
        image_write(
            file_path      = upscaled_image_path, 
            file_data      = upscaled_image, 
            file_extension = selected_image_extension
        )


class UIUserPreferences(ToolWindowPreferences, Protocol):
    ai_model: str
    ai_multithreading: str
    sharpening: str
    gpu: str
    keep_frames: bool
    image_extension: str
    video_extension: str
    video_codec: str
    video_pipeline: str


class ApplicationState(ToolWindowState, Protocol):
    preferences: UIUserPreferences
    selected_input_resize_factor: Any
    selected_output_resize_factor: Any
    selected_VRAM_limiter: Any
    selected_video_codec: Any


@dataclass(frozen=True, kw_only=True)
class UIOptions(ToolWindowOptions):
    ai_models: Sequence[str]
    ai_multithreading: Sequence[str]
    sharpening: Sequence[str]
    gpus: Sequence[str]
    keep_frames: Sequence[str]
    image_extensions: Sequence[str]
    video_extensions: Sequence[str]
    video_pipelines: Sequence[str]
    video_codecs: Sequence[str]
    image_formats: Sequence[str]
    video_formats: Sequence[str]
    resize_factor_range: tuple[int, int, int]
    vram_limiter_range: tuple[int, int, int]


UIIcons = ToolWindowIcons


@dataclass(frozen=True, kw_only=True)
class UIActions(ToolWindowActions):
    select_ai_model: Callable[[str], None]
    select_ai_multithreading: Callable[[str], None]
    select_sharpening: Callable[[str], None]
    select_gpu: Callable[[str], None]
    select_keep_frames: Callable[[str], None]
    select_image_extension: Callable[[str], None]
    select_video_extension: Callable[[str], None]
    select_video_codec: Callable[[str], None]
    select_video_pipeline: Callable[[str], None]


@dataclass(frozen=True)
class FileWidgetServices:
    """Media access the file cards need from the application."""

    check_if_file_is_video: Callable[[str], bool]
    image_read: Callable[[str], Any]  # BGR/gray numpy array as returned by OpenCV, None if unreadable
    get_media_properties: Callable[[str], tuple[bool, int, int, int, float]]
    get_video_resume_progress: Callable[[str], Optional[int]]
    get_pipeline_values: Callable[[], tuple[int, int, int]]  # (upscale factor, input %, output %)
    is_upscale_running: Callable[[], bool]


@dataclass(frozen=True, kw_only=True)
class UITexts(ToolWindowTexts):
    """Every string shown by the main window; replace it to translate or rename."""

    empty_title: str = "Upscale your images and videos"
    empty_description: str = "Select the files you want to enhance. Supported formats:"
    images_label: str = "Images"
    videos_label: str = "Videos"
    status_completed: str = "Completed"
    status_resume: str = "Resume available"
    status_ready: str = "Ready"
    unreadable_file: str = "Cannot read this file"
    ai_models_heading: str = "AI models"
    video_settings_heading: str = "Video settings"
    device_heading: str = "Device"
    output_heading: str = "Output"
    ai_model: str = "AI model"
    ai_sharpening: str = "AI sharpening"
    input_scale: str = "Input scale %"
    output_scale: str = "Output scale %"
    video_pipeline: str = "Video pipeline"
    keep_frames: str = "Keep frames"
    ai_multithreading: str = "AI multithreading"
    gpu: str = "GPU"
    gpu_vram: str = "GPU VRAM (GB)"
    image_extension: str = "Image ext."
    video_extension: str = "Video ext."
    video_codec: str = "Video codec"
    start: str = "Upscale"


@dataclass(frozen=True, kw_only=True)
class QualityScalerUIContext(ToolWindowContext):
    state: ApplicationState
    actions: UIActions
    options: UIOptions
    file_services: FileWidgetServices
    texts: UITexts = UITexts()


AI_MODEL = InfoContent(
    title="AI model",
    summary="Pick the model that matches your content. The number in the name is the upscale factor.",
    sections=(
        InfoSection("Video", items=(
            InfoItem("LVAx2", "Live-action video, x2, without pre-denoising."),
            InfoItem("RealESR_Gx4\nRealESR_Ax4", "Animation and degraded or compressed live-action video, x4. Use Low sharpening for animation and High for live-action."),
        )),
        InfoSection("Images", items=(
            InfoItem("TinySRx4", "Best image quality, but very slow.", tone="warning"),
            InfoItem("BSRGANx2\nBSRGANx4", "High-quality image upscaling, x2 or x4. Works on video too, but slowly."),
            InfoItem("RealESRGANx4", "High-quality image upscaling, x4. Works on video too, but slowly."),
            InfoItem("MSharpx4", "Upscaling with built-in sharpening, x4. Best on clean photos with little noise."),
        )),
        InfoSection("Denoising", items=(
            InfoItem("IRCNN_Mx1\nIRCNN_Lx1", "Removes noise without changing the resolution (x1). Keep AI sharpening OFF."),
        )),
    ),
    note_title="Tip",
    note="Light models like RealESR are the fastest choice for videos. Heavier models give more detail on images but take longer.",
)

AI_SHARPENING = InfoContent(
    title="AI sharpening",
    summary="Adds crispness to the result after the AI has upscaled it.",
    sections=(
        InfoSection(
            text="Sharpening is applied to the AI output only, so it never brings back noise or compression artifacts from the original.",
            items=(
                InfoItem("OFF", "No sharpening."),
                InfoItem("Low", "Noticeable sharpening for a clearer gain in detail."),
                InfoItem("High", "Stronger sharpening for a punchier look."),
            ),
        ),
    ),
    note_title="Tip",
    note="Use it when results look too soft or smooth. Leave it OFF with the IRCNN denoising models.",
)

INPUT_RESOLUTION = InfoContent(
    title="Input scale %",
    summary="Sets the size of the image sent to the AI, as a percentage of the original.",
    sections=(
        InfoSection(text="Higher values keep more detail but are slower and need more VRAM. Lower values are much faster and still look good."),
        InfoSection("Example for a 1080p source (1920×1080)", items=(
            InfoItem("25%", "The AI receives 480×270"),
            InfoItem("50%", "The AI receives 960×540"),
            InfoItem("75%", "The AI receives 1440×810"),
            InfoItem("100%", "The AI receives 1920×1080"),
            InfoItem("200%", "The AI receives 3840×2160"),
        )),
    ),
    note_title="Tip",
    note="Choose between 10% and 200%. 50% is the default and a good starting point.",
)

OUTPUT_RESOLUTION = InfoContent(
    title="Output scale %",
    summary="Sets the final size of the result, as a percentage of what the AI produces.",
    sections=(
        InfoSection(text="100% keeps the exact resolution produced by the AI. Lower values shrink the result to save space and time. Higher values enlarge it further without adding real detail."),
        InfoSection("Example when the AI produces 4K (3840×2160)", items=(
            InfoItem("50%", "1920×1080 (downscaled)"),
            InfoItem("100%", "3840×2160 (AI native)"),
            InfoItem("200%", "7680×4320 (interpolated)"),
        )),
    ),
)

GPU_HELP = InfoContent(
    title="GPU",
    summary="Choose which graphics card runs the AI.",
    sections=(
        InfoSection(text="QualityScaler detects every GPU in your PC and lists it by name. Selecting one also sets its VRAM and picks the matching hardware video encoder."),
    ),
    note_title="Good to know",
    note="Keep your GPU drivers up to date for the best speed and stability. If no GPU is found, the AI may run on the CPU, which is much slower.",
)

VRAM_LIMITER = InfoContent(
    title="GPU VRAM (GB)",
    summary="Tells QualityScaler how much video memory it may use.",
    sections=(
        InfoSection(text="The value is filled in from the selected GPU's dedicated memory, rounded to the nearest GB. It decides how large the processed image tiles are and how many frames can be handled together."),
        InfoSection("When to change it", items=(
            InfoItem("Out-of-memory errors", "Lower the value."),
            InfoItem("Sharing the GPU", "Lower it to leave memory free for other apps."),
            InfoItem("Integrated GPU", "Intel UHD / Iris Xe and AMD Vega: use 2 GB."),
        )),
    ),
    note_title="Careful",
    note="Setting more than your GPU really has can make the upscale fail.",
)

IMAGE_OUTPUT = InfoContent(
    title="Image output",
    summary="Pick the file format of upscaled images.",
    sections=(
        InfoSection(items=(
            InfoItem("PNG", "Lossless, with transparency support. Larger files and slower to save. Best for graphics, screenshots and web images."),
            InfoItem("JPG", "Small, fast files with a slight quality loss. No transparency. Best for photos."),
            InfoItem("BMP", "Uncompressed, so files are very large. No transparency."),
            InfoItem("TIFF", "Lossless and common in photography and print. Supports transparency, with large files."),
        )),
    ),
)

VIDEO_PIPELINE = InfoContent(
    title="Video pipeline",
    summary="Choose how video frames travel through QualityScaler.",
    sections=(
        InfoSection(items=(
            InfoItem("On disk", "Extracts the frames as images, upscales them, then encodes the video. An interrupted job can be resumed, and you can keep the frames afterwards."),
            InfoItem("In-memory", "Streams frames from decoding to the AI and straight into the encoder, without saving any frame image. Uses far less disk space and skips the extraction step. A stopped job starts over."),
        )),
    ),
    note_title="Good to know",
    note="AI multithreading works with both pipelines. Keep frames applies to On disk only.",
)

VIDEO_EXTENSION = InfoContent(
    title="Video output",
    summary="Pick the container of the upscaled video. The original audio is always copied.",
    sections=(
        InfoSection(items=(
            InfoItem("MP4", "The most compatible choice, great for sharing and streaming. Text subtitles are kept."),
            InfoItem("MKV", "Flexible container for archiving. Keeps every audio track and all subtitles."),
            InfoItem("MOV", "Apple's container, ideal for editing on macOS and iOS. Text subtitles are kept."),
            InfoItem("AVI", "Older format for legacy devices. Subtitles are not included."),
        )),
    ),
)

VIDEO_CODEC = InfoContent(
    title="Video codec",
    summary="Pick the encoder that compresses the upscaled video.",
    sections=(
        InfoSection(
            text="The best encoder for your GPU is selected automatically. If it cannot start, QualityScaler switches to x264.",
            items=(
                InfoItem("x264", "Software H.264 on the CPU. Compatible everywhere."),
                InfoItem("x265", "Software HEVC (H.265) on the CPU. Smaller files, but slower and less compatible."),
                InfoItem("h264_nvenc\nhevc_nvenc", "Hardware H.264 or HEVC on NVIDIA GPUs (NVENC). Very fast."),
                InfoItem("h264_amf\nhevc_amf", "Hardware H.264 or HEVC on AMD GPUs (AMF). Very fast."),
                InfoItem("h264_qsv\nhevc_qsv", "Hardware H.264 or HEVC on Intel GPUs (QSV). Very fast."),
            ),
        ),
    ),
    note_title="Quality first",
    note="Videos are encoded for constant quality, so the file size follows the content instead of a fixed bitrate.",
)

KEEP_FRAMES = InfoContent(
    title="Keep frames",
    summary="Choose what happens to the extracted frames once the video is encoded. Applies to the On disk pipeline.",
    sections=(
        InfoSection(items=(
            InfoItem("ON", "Keeps the extracted and upscaled frames, so a job can be resumed or the frames reused. Uses more disk space."),
            InfoItem("OFF", "Deletes the frames when the video is ready, freeing disk space."),
        )),
    ),
)

AI_MULTITHREADING = InfoContent(
    title="AI multithreading",
    summary="Process several video frames at the same time.",
    sections=(
        InfoSection(
            text="It can speed up video upscaling on powerful GPUs.",
            items=(
                InfoItem("OFF", "One frame at a time."),
                InfoItem("2 – 8 threads", "Two to eight frames at the same time."),
            ),
        ),
        InfoSection("Good to know", items=(
            InfoItem("Best with", "Light AI models and a hardware video codec (NVENC, AMF, QSV)."),
            InfoItem("Little gain", "Heavy AI models, or the x264 and x265 software codecs."),
            InfoItem("Resources", "More threads use more GPU, CPU and RAM, and can raise temperatures."),
            InfoItem("Automatic limit", "If you ask for more than your VRAM allows, QualityScaler picks the best value for you."),
        )),
    ),
)

OUTPUT_PATH = InfoContent(
    title="Output path",
    summary="Choose where upscaled files are saved.",
    sections=(
        InfoSection(text="By default, results are saved next to the original files. For example, a file from your Downloads folder is saved back in Downloads."),
    ),
    note_title="Tip",
    note="Use Select to pick a different folder.",
)


def load_ui_icons(asset_directory: str) -> UIIcons:
    return load_tool_icons(asset_directory, ToolIconFiles(start="upscale_icon.png"))


THUMBNAIL_MAX_SIZE = 120


@lru_cache(maxsize=128)
def _load_file_thumbnail(
        file_path: str,
        is_video: bool,
        file_size: int,
        modified_ns: int,
        image_reader: Callable[[str], Any],
        ) -> Optional[Image]:
    if is_video:
        capture = opencv_VideoCapture(file_path)
        try:
            success, frame = capture.read()
        finally:
            capture.release()
        if not success: return None
    else:
        frame = image_reader(file_path)
        if frame is None: return None

    rgb = opencv_cvtColor(frame, COLOR_GRAY2RGB if frame.ndim == 2 else COLOR_BGR2RGB)
    ratio = min(1.0, THUMBNAIL_MAX_SIZE / max(rgb.shape[:2]))
    if ratio < 1.0:
        rgb = opencv_resize(rgb, (max(1, int(rgb.shape[1] * ratio)), max(1, int(rgb.shape[0] * ratio))), interpolation=INTER_AREA)
    return fromarray(rgb)


class QualityScalerFileCards:
    """FileCardProvider for QualityScaler; a zero in the pipeline values hides the pipeline table."""

    def __init__(self, services: FileWidgetServices, get_pipeline_values: Callable[[], tuple[int, int, int]], texts: UITexts = UITexts()) -> None:
        self.services = services
        self.get_pipeline_values = get_pipeline_values
        self.texts = texts
        self._properties: dict[str, tuple[bool, int, int]] = {}

    def describe(self, file_path: str) -> FileCardInfo:
        is_video, width, height, num_frames, frame_rate = self.services.get_media_properties(file_path)
        self._properties[file_path] = (is_video, width, height)
        subtitle = self._format_source_meta(is_video, width, height, num_frames, frame_rate) if width > 0 and height > 0 else self.texts.unreadable_file
        return FileCardInfo(
            title=os_path_basename(file_path),
            subtitle=subtitle,
            thumbnail=self._read_thumbnail(file_path, is_video),
        )

    def status(self, file_path: str) -> FileCardStatus:
        is_video, width, height = self._properties[file_path]
        progress, label = None, self.texts.status_ready
        if is_video:
            resume_percent = self.services.get_video_resume_progress(file_path)
            progress = resume_percent if resume_percent is not None else 0
            if progress >= 100: label = self.texts.status_completed
            elif progress > 0:  label = self.texts.status_resume
        return FileCardStatus(progress_percent=progress, progress_label=label, pipeline=self._pipeline_rows(width, height))

    @staticmethod
    def _format_source_meta(is_video: bool, width: int, height: int, num_frames: int, frame_rate: float) -> str:
        if not is_video:
            return f"{width}×{height}"
        duration = num_frames / frame_rate if frame_rate else 0
        minutes, seconds = divmod(round(duration), 60)
        return f"{minutes}m {seconds}s  ·  {width}×{height}  ·  {round(frame_rate, 1)} fps"

    def _pipeline_rows(self, width: int, height: int) -> tuple[PipelineRow, ...]:
        upscale_factor, input_resize_factor, output_resize_factor = self.get_pipeline_values()
        if 0 in (upscale_factor, input_resize_factor, output_resize_factor):
            return ()

        input_width = int(width * (input_resize_factor / 100))
        input_height = int(height * (input_resize_factor / 100))
        ai_width = int(input_width * upscale_factor)
        ai_height = int(input_height * upscale_factor)
        output_width = int(ai_width * (output_resize_factor / 100))
        output_height = int(ai_height * (output_resize_factor / 100))
        return (
            PipelineRow("Input", f"{input_resize_factor}%", f"{input_width}×{input_height}"),
            PipelineRow("AI", f"x{upscale_factor}", f"{ai_width}×{ai_height}", highlighted=True),
            PipelineRow("Output", f"{output_resize_factor}%", f"{output_width}×{output_height}"),
        )

    def _read_thumbnail(self, file_path: str, is_video: bool) -> Optional[Image]:
        # Cosmetic only: a file that cannot be previewed (unreadable, 16 bit) gets the placeholder icon.
        try:
            file_info = os_stat(file_path)
            return _load_file_thumbnail(
                file_path,
                is_video,
                file_info.st_size,
                file_info.st_mtime_ns,
                self.services.image_read,
            )
        except Exception:
            return None


class QualityScalerUI(ToolWindow):

    context: QualityScalerUIContext
    state: ApplicationState
    texts: UITexts

    # Supplied to the tool window -------------------------------

    def create_file_cards(self) -> QualityScalerFileCards:
        services = self.context.file_services
        return QualityScalerFileCards(services, services.get_pipeline_values, self.texts)

    def is_busy(self) -> bool:
        return self.context.file_services.is_upscale_running()

    def empty_state_groups(self) -> Sequence[EmptyStateGroup]:
        options = self.context.options
        return (
            EmptyStateGroup(self.texts.images_label, [self.format_name(extension) for extension in options.image_formats]),
            EmptyStateGroup(self.texts.videos_label, [self.format_name(extension) for extension in options.video_formats]),
        )

    def output_path_help(self) -> InfoContent:
        return OUTPUT_PATH

    def refresh_after_zoom(self) -> None:
        self.update_video_settings_visibility()

    def update_video_settings_visibility(self) -> None:
        on_disk = self.state.preferences.video_pipeline == "On disk"
        self.video_pipeline_card.span(1)
        self.keep_frames_card.show()
        self.keep_frames_card.set_enabled(on_disk)

    # Settings pages -------------------------------------------

    def place_main_settings(self, page) -> None:
        actions, options, preferences, texts = self.context.actions, self.context.options, self.state.preferences, self.texts
        help_for = self.help_callback

        page.add_heading(texts.ai_models_heading)
        row = page.add_row(columns=2)
        row.add_card(0).add_menu(texts.ai_model, help_for(AI_MODEL), actions.select_ai_model, options.ai_models, preferences.ai_model, width=230)
        row.add_card(1).add_menu(texts.ai_sharpening, help_for(AI_SHARPENING), actions.select_sharpening, options.sharpening, preferences.sharpening, width=230)

        row = page.add_row(columns=2)
        row.add_card(0).add_slider(texts.input_scale, help_for(INPUT_RESOLUTION), self.state.selected_input_resize_factor, *options.resize_factor_range)
        row.add_card(1).add_slider(texts.output_scale, help_for(OUTPUT_RESOLUTION), self.state.selected_output_resize_factor, *options.resize_factor_range)

        page.add_heading(texts.video_settings_heading)
        row = page.add_row(columns=2)
        self.video_pipeline_card = row.add_card(0)
        self.video_pipeline_card.add_menu(texts.video_pipeline, help_for(VIDEO_PIPELINE), actions.select_video_pipeline, options.video_pipelines, preferences.video_pipeline)
        self.keep_frames_card = row.add_card(1)
        self.keep_frames_card.add_menu(texts.keep_frames, help_for(KEEP_FRAMES), actions.select_keep_frames, options.keep_frames, "ON" if preferences.keep_frames else "OFF")

        row = page.add_row()
        row.add_card().add_menu(texts.ai_multithreading, help_for(AI_MULTITHREADING), actions.select_ai_multithreading, options.ai_multithreading, preferences.ai_multithreading, width=430)
        self.update_video_settings_visibility()

    def place_advanced_settings(self, page) -> None:
        actions, options, preferences, texts = self.context.actions, self.context.options, self.state.preferences, self.texts
        help_for = self.help_callback

        page.add_heading(texts.device_heading)
        row = page.add_row(columns=2)
        row.add_card(0).add_menu(texts.gpu, help_for(GPU_HELP), actions.select_gpu, list(options.gpus), preferences.gpu)
        row.add_card(1).add_slider(texts.gpu_vram, help_for(VRAM_LIMITER), self.state.selected_VRAM_limiter, *options.vram_limiter_range)

        page.add_heading(texts.output_heading)
        row = page.add_row()
        row.add_card().add_menu(texts.image_extension, help_for(IMAGE_OUTPUT), actions.select_image_extension, options.image_extensions, preferences.image_extension, width=430)

        row = page.add_row(columns=2)
        row.add_card(0).add_menu(texts.video_extension, help_for(VIDEO_EXTENSION), actions.select_video_extension, options.video_extensions, preferences.video_extension)
        row.add_card(1).add_menu(texts.video_codec, help_for(VIDEO_CODEC), actions.select_video_codec, options.video_codecs, preferences.video_codec, variable=self.state.selected_video_codec)


if sys.stdout is None: sys.stdout = open(os_devnull, "w", encoding="utf-8", errors="replace")
else:                  sys.stdout.reconfigure(encoding="utf-8", errors="replace")

if sys.stderr is None: sys.stderr = open(os_devnull, "w", encoding="utf-8", errors="replace")
else:                  sys.stderr.reconfigure(encoding="utf-8", errors="replace")


@dataclass
class AppState:
    preferences:                   UserPreferences
    window:                        Optional[Any] = None
    info_message:                  Optional[StringVar] = None
    selected_output_path:          Optional[StringVar] = None
    selected_input_resize_factor:  Optional[StringVar] = None
    selected_output_resize_factor: Optional[StringVar] = None
    selected_VRAM_limiter:         Optional[StringVar] = None
    selected_video_codec:          Optional[StringVar] = None
    file_widget:                   Optional[FileWidget] = None
    ui:                            Optional[QualityScalerUI] = None
    runner:                        Optional[ProcessRunner] = None
    selected_file_list:            list[str] = field(default_factory=list)
    completed_video_files:         set = field(default_factory=set)


app_state: Optional[AppState] = None

def restore_idle_ui() -> None:
    get_ui().show_start_button()
    refresh_file_widget()
    if app_state.file_widget is not None: app_state.file_widget.clear_highlight()

def highlight_active_file(file_number: int) -> None:
    if app_state.file_widget is not None: app_state.file_widget.highlight_file(file_number - 1)

def mark_videos_completed() -> None:
    for file_path in app_state.selected_file_list:
        if check_if_file_is_video(file_path): app_state.completed_video_files.add(_completed_video_key(file_path))

def stop_button_command() -> None:
    app_state.runner.stop_in_background()

def upscale_button_command() -> None: 
    processing_config = build_processing_config()

    if processing_config is not None:
        app_state.info_message.set("Loading")

        get_ui().show_stop_button()

        app_state.completed_video_files.clear()
        app_state.runner.start(
            upscale_orchestrator,
            (
                processing_config.selected_file_list,
                processing_config.selected_output_path,
                processing_config.selected_AI_model,
                processing_config.selected_AI_multithreading,
                processing_config.input_resize_factor,
                processing_config.output_resize_factor,
                processing_config.selected_gpu,
                processing_config.tiles_resolution,
                processing_config.selected_sharpening_amount,
                processing_config.selected_keep_frames,
                processing_config.selected_image_extension,
                processing_config.selected_video_extension,
                processing_config.selected_video_codec,
                processing_config.selected_video_pipeline,
            )
        )

def get_ui() -> QualityScalerUI:
    if app_state.ui is None: raise RuntimeError("QualityScaler UI is not initialized")
    return app_state.ui

def get_values_for_file_widget() -> tuple[int, int, int]:
    input_resize_factor  = parse_whole_number(app_state.selected_input_resize_factor.get()) or 0
    output_resize_factor = parse_whole_number(app_state.selected_output_resize_factor.get()) or 0
    return get_upscale_factor(), input_resize_factor, output_resize_factor

def refresh_file_widget() -> None:
    if app_state.file_widget is not None: app_state.file_widget.refresh()

def get_file_widget_media_properties(file_path: str) -> tuple[bool, int, int, int, float]:
    if check_if_file_is_video(file_path):
        capture = opencv_VideoCapture(file_path)
        width = round(capture.get(CAP_PROP_FRAME_WIDTH))
        height = round(capture.get(CAP_PROP_FRAME_HEIGHT))
        num_frames = int(capture.get(CAP_PROP_FRAME_COUNT))
        frame_rate = sanitize_fps(capture.get(CAP_PROP_FPS))
        capture.release()
        return True, width, height, num_frames, frame_rate

    image = image_read(file_path)
    if image is None: return False, 0, 0, 0, 0.0  # unreadable: the card says so instead of failing the whole selection

    height, width = get_image_resolution(image)
    return False, width, height, 0, 0.0

def get_current_ai_model() -> str:
    return app_state.preferences.ai_model

def get_current_ai_multithreading() -> int:
    if app_state.preferences.ai_multithreading == "OFF":
        return 1
    return int(app_state.preferences.ai_multithreading.split()[0])

def get_current_sharpening_amount() -> float:
    return {
        "OFF": 0,
        "Low": 0.4,
        "High": 0.6,
    }.get(app_state.preferences.sharpening, 0)

def _completed_video_key(video_path: str) -> tuple:
    # Ties the completed flag to the settings used, so changing them clears the stale 100% badge.
    return (
        video_path,
        app_state.preferences.ai_model,
        app_state.preferences.sharpening,
        str(app_state.selected_input_resize_factor.get()),
        str(app_state.selected_output_resize_factor.get()),
    )

def get_video_resume_progress(video_path: str) -> Optional[int]:
    # Extension is ignored on purpose: extracted frames are always ".jpg", upscaled ones carry the model.
    if _completed_video_key(video_path) in app_state.completed_video_files: return 100

    selected_AI_model          = get_current_ai_model()
    selected_output_path       = app_state.selected_output_path.get()
    selected_sharpening_amount = get_current_sharpening_amount()

    input_resize_factor  = parse_whole_number(app_state.selected_input_resize_factor.get())
    output_resize_factor = parse_whole_number(app_state.selected_output_resize_factor.get())
    if input_resize_factor is None or output_resize_factor is None: return None
    input_resize_factor  /= 100
    output_resize_factor /= 100

    target_directory  = build_output_path_base(video_path, selected_output_path)
    target_directory += build_name_suffix(selected_AI_model, input_resize_factor, output_resize_factor, selected_sharpening_amount)

    if not os_path_exists(target_directory): return None

    directory_files  = os_listdir(target_directory)
    upscaled_frames  = [f for f in directory_files if selected_AI_model in f and not f.endswith(".partial")]
    if len(upscaled_frames) <= 1: return None

    extracted_frames = [f for f in directory_files if f.endswith(".jpg") and selected_AI_model not in f]
    if not extracted_frames: return None

    return min(100, int(len(upscaled_frames) / len(extracted_frames) * 100))

def build_processing_config() -> Optional[ProcessingConfig]:
    # Selected files 
    try:
        selected_file_list = app_state.file_widget.get_file_list()
    except Exception:
        app_state.info_message.set("Please select a file")
        return None

    if len(selected_file_list) <= 0:
        app_state.info_message.set("Please select a file")
        return None

    app_state.selected_file_list = selected_file_list


    # Output disk space
    disk_space_warning = check_disk_space(app_state.selected_output_path.get(), selected_file_list)
    if disk_space_warning is not None:
        app_state.info_message.set("Not enough disk space")
        show_disk_space_error_message(disk_space_warning)
        return None


    # AI model
    selected_AI_model = get_current_ai_model()
    if selected_AI_model == MENU_LIST_SEPARATOR[0]:
        app_state.info_message.set("Please select the AI model")
        return None


    minimum_resize_factor, maximum_resize_factor, _ = RESIZE_FACTOR_RANGE

    # Input resize factor 
    input_resize_factor = parse_whole_number(app_state.selected_input_resize_factor.get())
    if input_resize_factor is None:
        app_state.info_message.set("Input resolution % must be a number")
        return None

    if minimum_resize_factor <= input_resize_factor <= maximum_resize_factor: input_resize_factor = input_resize_factor/100
    else:
        app_state.info_message.set(f"Input resolution % must be between {minimum_resize_factor} and {maximum_resize_factor}")
        return None


    # Output resize factor 
    output_resize_factor = parse_whole_number(app_state.selected_output_resize_factor.get())
    if output_resize_factor is None:
        app_state.info_message.set("Output resolution % must be a number")
        return None

    if minimum_resize_factor <= output_resize_factor <= maximum_resize_factor: output_resize_factor = output_resize_factor/100
    else:
        app_state.info_message.set(f"Output resolution % must be between {minimum_resize_factor} and {maximum_resize_factor}")
        return None

    
    # VRAM limiter -> tiles resolution
    vram_limiter_gb = parse_whole_number(app_state.selected_VRAM_limiter.get())
    if vram_limiter_gb is None:
        app_state.info_message.set("GPU VRAM value must be a number")
        return None

    minimum_vram, maximum_vram, _ = get_vram_limiter_range()
    if not minimum_vram <= vram_limiter_gb <= maximum_vram:
        app_state.info_message.set(f"GPU VRAM value must be between {minimum_vram} and {maximum_vram}")
        return None

    vram_multiplier  = VRAM_model_usage.get(selected_AI_model, 1)
    tiles_resolution = int(vram_multiplier * vram_limiter_gb * 100)

    return ProcessingConfig(
        selected_file_list         = selected_file_list,
        selected_output_path       = app_state.selected_output_path.get(),
        selected_AI_model          = selected_AI_model,
        selected_AI_multithreading = get_current_ai_multithreading(),
        input_resize_factor        = input_resize_factor,
        output_resize_factor       = output_resize_factor,
        selected_gpu               = GPU.device_id_for(app_state.preferences.gpu),
        tiles_resolution           = tiles_resolution,
        selected_sharpening_amount = get_current_sharpening_amount(),
        selected_keep_frames       = app_state.preferences.keep_frames,
        selected_image_extension   = app_state.preferences.image_extension,
        selected_video_extension   = app_state.preferences.video_extension,
        selected_video_codec       = app_state.preferences.video_codec,
        selected_video_pipeline    = app_state.preferences.video_pipeline,
    )

def show_error_message(exception: str) -> None:
    get_ui().show_message("Upscale error", "Please report the error on Github or Telegram", str(exception), "error", copyable=True)

def show_disk_space_error_message(warning: str) -> None:
    get_ui().show_message("Not enough disk space", "Free up some space on the output drive and try again", warning, "warning")

def check_disk_space(output_path: str, selected_file_list: list[str]) -> Optional[str]:
    # Images are tiny; only videos (extracted frames + re-encode) can meaningfully fill a disk.
    video_file_list = [f for f in selected_file_list if check_if_file_is_video(f)]
    if not video_file_list: return None

    # No output folder selected -> output is saved next to each source file.
    if output_path == OUTPUT_PATH_CODED:
        check_path = os_path_dirname(video_file_list[0])
    else:
        check_path = output_path if os_path_exists(output_path) else os_path_dirname(output_path)
    if not check_path or not os_path_exists(check_path): return None

    try:
        free_gb = shutil_disk_usage(check_path).free / (1024 ** 3)
    except Exception:
        return None

    if free_gb < MIN_FREE_DISK_SPACE_GB:
        return f"Not enough free disk space on the output drive ({free_gb:.1f} GB free, at least {MIN_FREE_DISK_SPACE_GB} GB recommended)"

    return None

def get_upscale_factor() -> int:
    selected_AI_model = get_current_ai_model()
    if MENU_LIST_SEPARATOR[0] in selected_AI_model: return 0
    return get_model_upscale_factor(selected_AI_model)

def select_app_zoom(selected_option: str) -> None:
    app_state.preferences.app_zoom = selected_option
    apply_app_zoom(float(selected_option.replace("%", "")) / 100)

def select_ai_model(selected_option: str) -> None:
    app_state.preferences.ai_model = selected_option
    refresh_file_widget()

def select_sharpening(selected_option: str) -> None:
    app_state.preferences.sharpening = selected_option
    refresh_file_widget()

def select_gpu(selected_option: str) -> None:
    app_state.preferences.gpu = selected_option
    apply_auto_vram_for_gpu(selected_option)
    apply_auto_codec_for_gpu(selected_option)

def select_keep_frames(selected_option: str) -> None:
    app_state.preferences.keep_frames = selected_option == "ON"

def select_video_pipeline(selected_option: str) -> None:
    app_state.preferences.video_pipeline = selected_option
    get_ui().update_video_settings_visibility()

def open_files_action():

    def check_supported_selected_files(uploaded_file_list: list) -> list:
        return [file for file in uploaded_file_list if os_path_splitext(file)[1].lower() in supported_file_extensions]

    app_state.info_message.set("Selecting files")

    uploaded_files_list  = list(filedialog.askopenfilenames())
    supported_files_list = check_supported_selected_files(uploaded_files_list)

    if supported_files_list:
        app_state.selected_file_list = supported_files_list
        get_ui().show_file_list(supported_files_list)
        app_state.info_message.set("Ready")
    else: 
        app_state.info_message.set("Not supported files :(")

def open_output_path_action():
    asked_selected_output_path = filedialog.askdirectory()
    if asked_selected_output_path == "":
        app_state.selected_output_path.set(OUTPUT_PATH_CODED)
        app_state.preferences.output_path = OUTPUT_PATH_CODED
    else:
        app_state.selected_output_path.set(asked_selected_output_path)
        app_state.preferences.output_path = asked_selected_output_path

    refresh_file_widget()

def get_vram_limiter_range() -> tuple[int, int, int]:
    minimum_vram, fallback_maximum_vram, step = VRAM_LIMITER_RANGE
    return minimum_vram, GPU.max_vram() or fallback_maximum_vram, step

def apply_auto_vram_for_gpu(selected_gpu: str, fallback: Optional[str] = None) -> None:
    detected_vram = GPU.vram_for(selected_gpu)
    if   detected_vram is not None: value = str(detected_vram)
    elif fallback      is not None: value = fallback
    else:                           return

    app_state.selected_VRAM_limiter.set(value)
    app_state.preferences.vram_limiter = value

def apply_auto_codec_for_gpu(selected_gpu: str) -> None:
    codec = GPU.codec_for(selected_gpu)
    if codec is None or codec not in video_codec_list:
        return

    app_state.preferences.video_codec = codec
    if app_state.selected_video_codec is not None:
        app_state.selected_video_codec.set(codec)

def save_user_choices_in_json() -> None:
    app_state.preferences.output_path = app_state.selected_output_path.get()
    app_state.preferences.input_resize_factor = str(app_state.selected_input_resize_factor.get())
    app_state.preferences.output_resize_factor = str(app_state.selected_output_resize_factor.get())
    app_state.preferences.vram_limiter = str(app_state.selected_VRAM_limiter.get())
    save_user_preferences(app_state.preferences)

def on_app_close() -> None:
    # 1. Save user choices in file, without letting a write error keep the app open
    try:
        save_user_choices_in_json()
    except Exception as e:
        print(f"[{app_name}] Warning: could not save the preferences: {e}")

    # 2. Destroy app window
    app_state.window.grab_release()
    app_state.window.destroy()

    # 3. Stop the processing and the thread that follows its status
    app_state.runner.close()



# Main functions ---------------------------

if __name__ == "__main__":
    multiprocessing_freeze_support()

    preferences = load_user_preferences()
    app_state = AppState(preferences = preferences)

    initialize_customtkinter(preferences.app_theme)
    apply_app_zoom(float(preferences.app_zoom.replace("%", "")) / 100)

    app_state.window                        = create_window()
    app_state.info_message                  = StringVar()
    app_state.selected_output_path          = StringVar()
    app_state.selected_input_resize_factor  = StringVar()
    app_state.selected_output_resize_factor = StringVar()
    app_state.selected_VRAM_limiter         = StringVar()
    app_state.selected_video_codec          = StringVar()
    app_state.runner = ProcessRunner(
        window    = app_state.window,
        app_name  = app_name,
        logo_path = LOGO_PNG_PATH,
        texts     = RunnerTexts(stopped="Upscaling stopped", error="Error while upscaling :("),
        hooks     = RunnerHooks(
            set_message     = app_state.info_message.set,
            restore_idle_ui = restore_idle_ui,
            highlight_file  = highlight_active_file,
            show_error      = show_error_message,
            on_completed    = mark_videos_completed,
        ),
    )

    GPU.detect()

    # Normalize a stale/unknown saved GPU (e.g. from another PC) to a safe default
    if preferences.gpu not in GPU.menu_list(): preferences.gpu = GPU.default()

    app_state.selected_input_resize_factor.set(preferences.input_resize_factor)
    app_state.selected_output_resize_factor.set(preferences.output_resize_factor)
    apply_auto_vram_for_gpu(preferences.gpu, fallback = preferences.vram_limiter)
    apply_auto_codec_for_gpu(preferences.gpu)
    app_state.selected_video_codec.set(preferences.video_codec)
    app_state.selected_output_path.set(preferences.output_path)
    app_state.selected_file_list = []

    app_state.info_message.set("Hi :)")
    app_state.selected_input_resize_factor.trace_add('write', lambda *_: refresh_file_widget())
    app_state.selected_output_resize_factor.trace_add('write', lambda *_: refresh_file_widget())

    ui_actions = UIActions(
        on_close=on_app_close,
        open_files=open_files_action,
        choose_output_path=open_output_path_action,
        stop=stop_button_command,
        start=upscale_button_command,
        select_app_zoom=select_app_zoom,
        select_app_theme=preference_setter(preferences, "app_theme"),
        select_ai_model=select_ai_model,
        select_ai_multithreading=preference_setter(preferences, "ai_multithreading"),
        select_sharpening=select_sharpening,
        select_gpu=select_gpu,
        select_keep_frames=select_keep_frames,
        select_image_extension=preference_setter(preferences, "image_extension"),
        select_video_extension=preference_setter(preferences, "video_extension"),
        select_video_codec=preference_setter(preferences, "video_codec"),
        select_video_pipeline=select_video_pipeline,
    )
    ui_options = UIOptions(
        app_zoom=zoom_option_list,
        ai_models=AI_models_list,
        ai_multithreading=AI_multithreading_list,
        sharpening=sharpening_list,
        gpus=GPU.menu_list(),
        keep_frames=keep_frames_list,
        image_extensions=image_extension_list,
        video_extensions=video_extension_list,
        video_pipelines=video_pipeline_list,
        video_codecs=video_codec_list,
        image_formats=[extension for extension in supported_file_extensions if extension not in supported_video_extensions],
        video_formats=supported_video_extensions,
        resize_factor_range=RESIZE_FACTOR_RANGE,
        vram_limiter_range=get_vram_limiter_range(),
    )
    file_widget_services = FileWidgetServices(
        check_if_file_is_video=check_if_file_is_video,
        image_read=image_read,
        get_media_properties=get_file_widget_media_properties,
        get_video_resume_progress=get_video_resume_progress,
        get_pipeline_values=get_values_for_file_widget,
        is_upscale_running=lambda: app_state.runner.is_running,
    )
    ui_context = QualityScalerUIContext(
        state=app_state,
        actions=ui_actions,
        options=ui_options,
        icons=load_ui_icons(find_by_relative_path("Assets")),
        file_services=file_widget_services,
        app_name=app_name,
        version=version,
        window_title=get_AI_engine_info(),
        app_icon_path=find_by_relative_path(f"Assets{os_separator}logo.ico"),
        github_url=githubme,
        telegram_url=telegramme,
    )
    app_state.ui = QualityScalerUI(ui_context)
    app_state.window.update()
    app_state.window.mainloop()
