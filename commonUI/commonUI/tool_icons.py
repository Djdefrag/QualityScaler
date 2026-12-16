"""Loading of the icon set used by the tool window."""

from dataclasses import dataclass
from os.path import join as os_path_join

from customtkinter import CTkImage
from PIL.Image import (
    Resampling,
    new as new_image,
    open as open_image,
)

from .tool_contracts import ToolWindowIcons

GITHUB_ICON_SIZE = 18
GITHUB_PLATE_LEVEL = 30  # grey level of the PNG's dark plate
GITHUB_LIGHT_MODE_COLOR = (27, 31, 35)
GITHUB_DARK_MODE_COLOR = (243, 243, 243)


@dataclass(frozen=True)
class ToolIconFiles:
    """File names of the icons inside the application's asset folder."""

    github: str = "github_logo.png"
    telegram: str = "telegram_logo.png"
    stop: str = "stop_icon.png"
    start: str = "start_icon.png"
    clear: str = "clear_icon.png"
    info: str = "info_icon.png"


def create_github_icon(path: str) -> CTkImage:
    """Octocat without the PNG's dark plate, tinted for each appearance mode."""
    source = open_image(path).convert("L").resize((GITHUB_ICON_SIZE * 8, GITHUB_ICON_SIZE * 8), Resampling.LANCZOS)
    alpha = source.point(lambda value: max(0, min(255, round((value - GITHUB_PLATE_LEVEL) * 255 / (255 - GITHUB_PLATE_LEVEL)))))

    def tinted(color: tuple[int, int, int]):
        image = new_image("RGBA", source.size, color)
        image.putalpha(alpha)
        return image

    return CTkImage(light_image=tinted(GITHUB_LIGHT_MODE_COLOR), dark_image=tinted(GITHUB_DARK_MODE_COLOR), size=(GITHUB_ICON_SIZE, GITHUB_ICON_SIZE))


def load_tool_icons(asset_directory: str, files: ToolIconFiles = ToolIconFiles()) -> ToolWindowIcons:
    def load(file_name: str, size: int) -> CTkImage:
        return CTkImage(open_image(os_path_join(asset_directory, file_name)), size=(size, size))

    return ToolWindowIcons(
        github=create_github_icon(os_path_join(asset_directory, files.github)),
        telegram=load(files.telegram, 18),
        stop=load(files.stop, 15),
        start=load(files.start, 15),
        clear=load(files.clear, 15),
        info=load(files.info, 18),
    )
