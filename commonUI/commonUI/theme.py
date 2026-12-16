"""Fluent-inspired theme: colour tokens, geometry and fonts grouped in a Theme that apps can customise."""

import sys

from dataclasses import (
    dataclass,
    field,
    replace,
)
from typing import (
    Optional,
    Union,
)

from customtkinter import CTkFont


Color = Union[str, tuple[str, str]]  # one colour, or a (light mode, dark mode) pair
FALLBACK_ACCENT_COLOR = "#0078D4"


def windows_accent_color() -> str:
    """Accent colour chosen in Windows, or the Fluent blue when it cannot be read."""
    if sys.platform != "win32":
        return FALLBACK_ACCENT_COLOR

    import winreg

    try:
        with winreg.OpenKey(winreg.HKEY_CURRENT_USER, r"Software\Microsoft\Windows\CurrentVersion\Explorer\Accent") as key:
            value, _ = winreg.QueryValueEx(key, "AccentColorMenu")
    except OSError:
        return FALLBACK_ACCENT_COLOR

    if not isinstance(value, int) or value == 0:
        return FALLBACK_ACCENT_COLOR

    red, green, blue = value & 0xFF, (value >> 8) & 0xFF, (value >> 16) & 0xFF
    return f"#{red:02X}{green:02X}{blue:02X}"


def _relative_luminance(color: str) -> float:
    channels = [int(color[index:index + 2], 16) / 255 for index in (1, 3, 5)]
    linear = [
        channel / 12.92 if channel <= 0.04045 else ((channel + 0.055) / 1.055) ** 2.4
        for channel in channels
    ]
    return 0.2126 * linear[0] + 0.7152 * linear[1] + 0.0722 * linear[2]


def _contrast_ratio(color_a: str, color_b: str) -> float:
    luminance_a = _relative_luminance(color_a)
    luminance_b = _relative_luminance(color_b)
    return (max(luminance_a, luminance_b) + 0.05) / (min(luminance_a, luminance_b) + 0.05)


def contrast_text_color(background: str) -> str:
    """Black or white, whichever reads better on `background`."""
    dark_contrast = _contrast_ratio(background, "#1A1A1A")
    light_contrast = _contrast_ratio(background, "#FFFFFF")
    return "#1A1A1A" if dark_contrast >= light_contrast else "#FFFFFF"


def _adjust_color(color: str, target: int, amount: float) -> str:
    channels = [int(color[index:index + 2], 16) for index in (1, 3, 5)]
    adjusted = [round(channel + (target - channel) * amount) for channel in channels]
    return "#" + "".join(f"{channel:02X}" for channel in adjusted)


def _ensure_contrast_for_text(color: str, text_color: str) -> str:
    if _contrast_ratio(color, text_color) >= 4.5:
        return color

    target = 0 if text_color == "#FFFFFF" else 255
    for step in range(1, 101):
        adjusted = _adjust_color(color, target, step / 100)
        if _contrast_ratio(adjusted, text_color) >= 4.5:
            return adjusted
    return color


def _accent_variant(color: str, text_color: str, amount: float) -> str:
    target = 0 if text_color == "#FFFFFF" else 255
    return _ensure_contrast_for_text(_adjust_color(color, target, amount), text_color)


def accent_colors(accent: str) -> dict[str, Color]:
    """Accent, text, hover and pressed colours (light, dark) from one base colour, all with 4.5:1 text contrast."""
    light = _ensure_contrast_for_text(accent, contrast_text_color(accent))
    dark = _adjust_color(light, 255, 0.18)
    dark = _ensure_contrast_for_text(dark, contrast_text_color(dark))
    light_text, dark_text = contrast_text_color(light), contrast_text_color(dark)
    return {
        "accent": (light, dark),
        "accent_text": (light_text, dark_text),
        "accent_hover": (_accent_variant(light, light_text, 0.12), _accent_variant(dark, dark_text, 0.12)),
        "accent_pressed": (_accent_variant(light, light_text, 0.18), _accent_variant(dark, dark_text, 0.18)),
    }


_FALLBACK_ACCENT = accent_colors(FALLBACK_ACCENT_COLOR)


@dataclass(frozen=True)
class FontSizes:
    caption: int = 11
    body: int = 12
    label: int = 13
    subtitle: int = 14
    symbol: int = 17
    title: int = 18


@dataclass(frozen=True)
class Theme:
    """Every colour, size and font family the components use; build a variant with `dataclasses.replace`."""

    # Surfaces and text
    background: Color = ("#F3F3F3", "#202020")
    surface: Color = ("#FFFFFF", "#2B2B2B")
    border: Color = ("#D1D1D1", "#3A3A3A")
    text: Color = ("#1A1A1A", "#F3F3F3")
    text_secondary: Color = ("#424242", "#D6D6D6")
    text_muted: Color = ("#616161", "#A0A0A0")
    text_faint: Color = ("#757575", "#9A9A9A")

    # Controls
    hover: Color = ("#E5E5E5", "#383838")
    button: Color = ("#F3F3F3", "#343434")
    button_hover: Color = ("#E5E5E5", "#424242")
    slider_track: Color = ("#8A8A8A", "#454545")
    slider_thumb: Color = ("#5A5A5A", "#E0E0E0")
    slider_thumb_hover: Color = ("#3D3D3D", "#FFFFFF")

    # Accent: change it all at once with `with_accent`
    accent: Color = _FALLBACK_ACCENT["accent"]
    accent_text: Color = _FALLBACK_ACCENT["accent_text"]
    accent_hover: Color = _FALLBACK_ACCENT["accent_hover"]
    accent_pressed: Color = _FALLBACK_ACCENT["accent_pressed"]

    # Danger: destructive buttons, remove glyph and error messages
    danger: Color = ("#C42B1C", "#FF99A4")
    danger_text: Color = (contrast_text_color("#C42B1C"), contrast_text_color("#FF99A4"))
    danger_hover: Color = ("#A4262C", "#FFC0C6")
    danger_pressed: Color = ("#8B1E1E", "#EFA0AA")
    danger_soft: Color = ("#FDE7E9", "#5A2A2D")
    danger_soft_text: Color = ("#A4262C", "#FF99A4")

    # Status
    success: Color = ("#107C41", "#4ADE80")
    success_surface: Color = ("#E7F5EB", "#16261C")
    success_dim: Color = ("#C9E6D0", "#1E4A33")
    success_glow: Color = ("#C4FFDC", "#C4FFDC")
    warning: Color = ("#8A5A00", "#FCE100")

    # Geometry
    corner_radius: int = 8
    card_padding: int = 16
    card_gap: int = 4

    # Fonts
    font_family: str = "Segoe UI"
    font_sizes: FontSizes = field(default_factory=FontSizes)

    @classmethod
    def from_system(cls) -> "Theme":
        """Default theme using the accent colour chosen in Windows."""
        return cls().with_accent(windows_accent_color())

    def with_accent(self, accent: str) -> "Theme":
        return replace(self, **accent_colors(accent))


@dataclass(frozen=True)
class FontSet:
    caption: CTkFont
    body: CTkFont
    label: CTkFont
    subtitle: CTkFont
    symbol: CTkFont
    title: CTkFont
    paragraph: Optional[CTkFont] = None  # regular weight for long editable text; None falls back to `body`


def create_fonts(theme: Theme) -> FontSet:
    """Bold fonts for every size role, plus a regular one for long text; needs a Tk root window to exist."""
    def font(size: int, weight: str = "bold") -> CTkFont:
        return CTkFont(family=theme.font_family, size=size, weight=weight)

    sizes = theme.font_sizes
    return FontSet(
        caption=font(sizes.caption),
        body=font(sizes.body),
        label=font(sizes.label),
        subtitle=font(sizes.subtitle),
        symbol=font(sizes.symbol),
        title=font(sizes.title),
        paragraph=font(sizes.label, "normal"),
    )


@dataclass(frozen=True)
class Style:
    """A theme with its fonts: what every component receives."""

    theme: Theme
    fonts: FontSet

    @classmethod
    def create(cls, theme: Optional[Theme] = None) -> "Style":
        """Build the style once the Tk root window exists; defaults to the system accent theme."""
        theme = theme if theme is not None else Theme.from_system()
        return cls(theme, create_fonts(theme))
