"""Contracts of the tool window: the data, callbacks and texts an application hands to it."""

from dataclasses import dataclass
from typing import (
    Any,
    Callable,
    Optional,
    Protocol,
    Sequence,
)

from customtkinter import CTkImage

from .theme import Theme


class ToolWindowPreferences(Protocol):
    app_zoom: str


class ToolWindowState(Protocol):
    window: Any
    preferences: ToolWindowPreferences
    info_message: Any
    selected_output_path: Any
    file_widget: Any
    selected_file_list: list[str]


@dataclass(frozen=True, kw_only=True)
class ToolWindowIcons:
    github: Optional[CTkImage] = None
    telegram: Optional[CTkImage] = None
    stop: Optional[CTkImage] = None
    start: Optional[CTkImage] = None
    clear: Optional[CTkImage] = None
    info: Optional[CTkImage] = None


@dataclass(frozen=True, kw_only=True)
class ToolWindowActions:
    on_close: Callable[[], None]
    open_files: Callable[[], None]
    choose_output_path: Callable[[], None]
    start: Callable[[], None]
    stop: Callable[[], None]
    select_app_zoom: Callable[[str], None]
    select_app_theme: Callable[[str], None]


@dataclass(frozen=True, kw_only=True)
class ToolWindowOptions:
    app_zoom: Sequence[str]


@dataclass(frozen=True, kw_only=True)
class ToolWindowTexts:
    """Strings of the window shell; replace them to translate or rename."""

    empty_title: str = "Select your files"
    empty_description: str = "Supported formats:"
    select_files: str = "Select files"
    clean: str = "Clean"
    main_tab: str = "Main settings"
    advanced_tab: str = "Advanced settings"
    zoom_label: str = "App zoom"
    zoom_overlay: str = "Resizing the app.\nPlease wait..."
    output_path: str = "Output path"
    select_output: str = "Select"
    close_dialog: str = "Close"
    copy_log: str = "Copy log"
    copied_log: str = "Copied"
    start: str = "Start"
    stop: str = "Stop"


@dataclass(frozen=True, kw_only=True)
class ToolWindowContext:
    state: ToolWindowState
    actions: ToolWindowActions
    options: ToolWindowOptions
    icons: ToolWindowIcons
    app_name: str
    version: str
    window_title: str
    app_icon_path: str
    github_url: str
    telegram_url: str
    theme: Optional[Theme] = None  # None uses the system accent colour
    texts: ToolWindowTexts = ToolWindowTexts()
    window_size: tuple[int, int] = (1200, 800)
    min_window_size: tuple[int, int] = (1200, 800)
