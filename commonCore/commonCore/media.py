"""Image reading/writing and video timing helpers."""

# Standard library imports
from os import remove as os_remove

from os.path import (
    exists   as os_path_exists,
    splitext as os_path_splitext,
)

from typing import Optional

# Third-party library imports
from cv2 import (
    CAP_PROP_FPS,
    COLOR_GRAY2BGR,
    INTER_LINEAR,
    IMREAD_UNCHANGED,
    IMWRITE_JPEG_QUALITY,
    IMWRITE_PNG_COMPRESSION,
    VideoCapture as opencv_VideoCapture,
    cvtColor     as opencv_cvtColor,
    imdecode     as opencv_imdecode,
    imencode     as opencv_imencode,
    resize       as opencv_resize,
)

from numpy import (
    ascontiguousarray as numpy_ascontiguousarray,
    frombuffer as numpy_frombuffer,
    ndarray    as numpy_ndarray,
    uint8,
)


def image_read(file_path: str) -> Optional[numpy_ndarray]:
    # Read through Python so paths with accents, CJK or emoji work (OpenCV's own reader fails on them); None when not decodable.
    with open(file_path, 'rb') as file:
        return opencv_imdecode(numpy_frombuffer(file.read(), uint8), IMREAD_UNCHANGED)

def image_write(
        file_path:       str,
        file_data:       numpy_ndarray,
        file_extension:  Optional[str] = None,
        jpeg_quality:    int = 95,
        png_compression: int = 1,
        ) -> None:

    # The format comes from file_extension, or from the file name when it is omitted.
    file_extension = file_extension or os_path_splitext(file_path)[1]
    encode_params  = []
    ext_lower      = file_extension.lower()
    if ext_lower in (".jpg", ".jpeg"):
        encode_params = [IMWRITE_JPEG_QUALITY, jpeg_quality]
    elif ext_lower == ".png":
        encode_params = [IMWRITE_PNG_COMPRESSION, png_compression]

    is_encoded, encoded_data = opencv_imencode(file_extension, file_data, encode_params)
    if not is_encoded: raise ValueError(f"Could not encode the image as {file_extension}: {file_path}")
    encoded_data.tofile(file_path)

def delete_file(file_path: str) -> None:
    if os_path_exists(file_path): os_remove(file_path)

def get_image_resolution(image: numpy_ndarray) -> tuple:
    # Return height x width
    return image.shape[0], image.shape[1]

def resize_video_frame_to_target(frame: numpy_ndarray, width: int, height: int) -> numpy_ndarray:
    if frame.dtype != uint8: raise TypeError(f"Expected uint8 frame, got {frame.dtype}")
    if frame.ndim == 2: frame = opencv_cvtColor(frame, COLOR_GRAY2BGR)
    elif frame.ndim == 3 and frame.shape[2] == 4: frame = frame[:, :, :3]
    elif frame.ndim != 3 or frame.shape[2] != 3: raise ValueError(f"Unsupported video frame shape: {frame.shape}")
    if frame.shape[:2] != (height, width): frame = opencv_resize(frame, (width, height), interpolation=INTER_LINEAR)
    return numpy_ascontiguousarray(frame)


def sanitize_fps(frame_rate: float) -> float:
    # Fall back to 30 fps when the source reports an invalid, zero or infinite frame rate.
    return frame_rate if frame_rate and 0 < frame_rate < 1000 else 30.0

def get_video_fps(video_path: str) -> float:
    video_capture = opencv_VideoCapture(video_path)
    frame_rate    = sanitize_fps(video_capture.get(CAP_PROP_FPS))
    video_capture.release()
    return frame_rate

def calculate_time_to_complete_video(time_for_frame: float, remaining_frames: int) -> str:

    remaining_seconds = round(time_for_frame * remaining_frames)

    hours_left   = remaining_seconds // 3600
    minutes_left = (remaining_seconds % 3600) // 60
    seconds_left = remaining_seconds % 60

    time_left = ""

    if hours_left > 0:   time_left = f"{hours_left:02d}h"
    if minutes_left > 0: time_left = f"{time_left}{minutes_left:02d}m"
    if seconds_left > 0: time_left = f"{time_left}{seconds_left:02d}s"

    return time_left
