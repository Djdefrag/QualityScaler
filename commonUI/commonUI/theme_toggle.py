"""Sun/moon button that switches between the light and dark appearance."""

from math import (
    cos,
    pi,
    sin,
)
from typing import (
    Callable,
    Literal,
    Optional,
)

from customtkinter import (
    CTkButton,
    CTkImage,
    get_appearance_mode,
    set_appearance_mode,
)
from PIL.Image import (
    Image,
    Resampling,
    new as new_image,
)
from PIL.ImageDraw import Draw

from .animation import HoverFade
from .theme import (
    Color,
    Style,
)

IconKind = Literal["sun", "moon"]
SUPERSAMPLING = 8


def _draw_icon(kind: IconKind, color: str, size: int) -> Image:
    """Anti-aliased sun or moon glyph, drawn at a higher resolution and scaled down."""
    side = size * SUPERSAMPLING
    centre = side / 2
    mask = new_image("L", (side, side), 0)
    draw = Draw(mask)
    if kind == "sun":
        radius = side * 0.2
        draw.ellipse((centre - radius, centre - radius, centre + radius, centre + radius), fill=255)
        for ray in range(8):
            angle = ray * pi / 4
            start, end = side * 0.31, side * 0.44
            draw.line(
                ((centre + start * cos(angle), centre + start * sin(angle)), (centre + end * cos(angle), centre + end * sin(angle))),
                fill=255,
                width=round(side * 0.075),
            )
    else:
        radius, cut_radius = side * 0.4, side * 0.34
        cut_x, cut_y = centre + side * 0.2, centre - side * 0.16
        draw.ellipse((centre - radius, centre - radius, centre + radius, centre + radius), fill=255)
        draw.ellipse((cut_x - cut_radius, cut_y - cut_radius, cut_x + cut_radius, cut_y + cut_radius), fill=0)
    glyph = new_image("RGBA", (side, side), color)
    glyph.putalpha(mask)
    return glyph.resize((size * 2, size * 2), Resampling.LANCZOS)


def create_theme_icon(kind: IconKind, color: Color, size: int = 18) -> CTkImage:
    """Icon that follows the appearance mode: `color` is a (light, dark) pair."""
    light_color, dark_color = color
    return CTkImage(light_image=_draw_icon(kind, light_color, size), dark_image=_draw_icon(kind, dark_color, size), size=(size, size))


class ThemeToggleButton(CTkButton):
    """Borderless icon button: shows a sun in dark mode and a moon in light mode, and switches on click."""

    def __init__(
        self,
        master,
        style: Style,
        on_change: Optional[Callable[[str], None]] = None,
        size: int = 32,
        icon_size: int = 18,
        bg_color: Optional[Color] = None,
    ) -> None:
        theme = style.theme
        background = bg_color if bg_color is not None else theme.background
        self._change_callback = on_change
        self._sun_icon = create_theme_icon("sun", theme.text, icon_size)
        self._moon_icon = create_theme_icon("moon", theme.text, icon_size)
        super().__init__(
            master=master,
            command=self._switch_mode,
            image=self._icon_for_mode(),
            width=size,
            height=size,
            border_width=0,
            corner_radius=theme.corner_radius - 2,
            bg_color=background,
            fg_color="transparent",
            hover_color=theme.hover,
            text_color=theme.text,
            border_color=background,
            anchor="center",
            text="",
            font=style.fonts.caption,
        )
        HoverFade(self, "transparent", theme.hover, background)

    def _icon_for_mode(self) -> CTkImage:
        return self._sun_icon if get_appearance_mode() == "Dark" else self._moon_icon

    def _switch_mode(self) -> None:
        mode = "Light" if get_appearance_mode() == "Dark" else "Dark"
        set_appearance_mode(mode)
        if self._change_callback is not None: self._change_callback(mode)

    def _set_appearance_mode(self, mode_string: str) -> None:
        super()._set_appearance_mode(mode_string)
        self.configure(image=self._icon_for_mode())
