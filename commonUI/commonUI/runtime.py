"""CustomTkinter initialization and window-scaling helpers."""

from customtkinter import (
    CTk,
    set_appearance_mode,
    set_default_color_theme,
    set_widget_scaling,
    set_window_scaling,
)

try:
    from customtkinter.windows.widgets.scaling.scaling_tracker import ScalingTracker
except ImportError:  # internal module moved: fall back to the two public setters
    ScalingTracker = None


def initialize_customtkinter(appearance_mode: str = "System", color_theme: str = "dark-blue") -> None:
    set_appearance_mode(appearance_mode)
    set_default_color_theme(color_theme)


def create_window() -> CTk:
    return CTk()


def apply_app_zoom(zoom: float) -> None:
    """Scale window and widgets together; the window factor is set on the tracker to avoid a second redraw."""
    if ScalingTracker is not None and ScalingTracker.window_widgets_dict:
        ScalingTracker.window_scaling = max(zoom, 0.4)
    else:
        set_window_scaling(zoom)
    set_widget_scaling(zoom)
