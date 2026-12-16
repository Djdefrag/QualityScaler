"""Easing curves and colour blending shared by the UI animations."""

from time import monotonic as time_monotonic
from typing import (
    Callable,
    Optional,
)

from customtkinter import get_appearance_mode

from .theme import Color


def animation_progress(started_at: float, duration_ms: int) -> float:
    if duration_ms <= 0: return 1.0
    return min(max((time_monotonic() - started_at) * 1000 / duration_ms, 0.0), 1.0)


def ease_out_cubic(progress: float) -> float:
    return 1 - (1 - progress) ** 3


def ease_in_cubic(progress: float) -> float:
    return progress ** 3


def ease_in_out_cubic(progress: float) -> float:
    if progress < 0.5:
        return 4 * progress ** 3
    return 1 - (-2 * progress + 2) ** 3 / 2


def resolve_color(color: Color) -> str:
    """The colour for the current appearance mode, for widgets (like canvases) that take one plain colour."""
    if isinstance(color, tuple):
        return color[0] if get_appearance_mode() == "Light" else color[1]
    return color


_resolve_color = resolve_color


def lerp_hex(color_a: Color, color_b: Color, t: float) -> str:
    hex_a, hex_b = _resolve_color(color_a), _resolve_color(color_b)
    a = [int(hex_a[index:index + 2], 16) for index in (1, 3, 5)]
    b = [int(hex_b[index:index + 2], 16) for index in (1, 3, 5)]
    red, green, blue = (round(start + (end - start) * t) for start, end in zip(a, b))
    return f"#{red:02X}{green:02X}{blue:02X}"


class ColorFader:
    """Fades the fill colour of a widget with an ease-out curve; a new fade continues from the colour on screen."""

    def __init__(self, widget, rest: Color, background: Optional[Color] = None, interval_ms: int = 16) -> None:
        self._widget = widget
        self._rest = rest
        self._background = background  # colour shown by a "transparent" widget
        self._interval_ms = interval_ms
        self._shown: Optional[str] = None  # colour on screen while a fade runs
        self._after_id: Optional[str] = None
        self.set(rest)

    def _visible(self, color: Color) -> str:
        return resolve_color(self._background if color == "transparent" else color)

    def _cancel(self) -> None:
        if self._after_id is not None:
            self._widget.after_cancel(self._after_id)
            self._after_id = None

    def set(self, color: Color) -> None:
        self._cancel()
        self._rest = color
        self._shown = None
        if self._widget.winfo_exists(): self._widget.configure(fg_color=color)

    def fade_to(self, color: Color, duration_ms: int, on_complete: Optional[Callable[[], None]] = None) -> None:
        self._cancel()
        start = self._shown if self._shown is not None else self._visible(self._rest)
        target = self._visible(color)
        started_at = time_monotonic()

        def step() -> None:
            self._after_id = None
            if not self._widget.winfo_exists(): return
            progress = animation_progress(started_at, duration_ms)
            if progress >= 1:
                self.set(color)
                if on_complete is not None: on_complete()
                return
            self._shown = lerp_hex(start, target, ease_out_cubic(progress))
            self._widget.configure(fg_color=self._shown)
            self._after_id = self._widget.after(self._interval_ms, step)

        step()


class HoverFade(ColorFader):
    """Eases a CTkButton between its base and hover colours (CustomTkinter switches them instantly)."""

    def __init__(
        self,
        button,
        base: Color,
        hover: Color,
        background: Optional[Color] = None,
        pressed: Optional[Color] = None,
        enter_ms: int = 120,
        leave_ms: int = 180,
    ) -> None:
        super().__init__(button, base, background)
        self._base = base
        self._hover = hover
        self._pressed = pressed if pressed is not None else hover
        self._enter_ms = enter_ms
        self._leave_ms = leave_ms
        self._hovered = False
        button.configure(hover=False)
        button.bind("<Enter>", self._on_enter, add="+")
        button.bind("<Leave>", self._on_leave, add="+")

    def retarget(self, base: Color, hover: Color) -> None:
        self._base, self._hover = base, hover
        self.set(hover if self._hovered else base)

    def _on_enter(self, _event=None) -> None:
        if str(self._widget.cget("state")) == "disabled": return
        self._hovered = True
        self.fade_to(self._hover, self._enter_ms)

    def _on_leave(self, _event=None) -> None:
        if self._pointer_inside(): return   # moving between the button's own layers
        self._hovered = False
        self.fade_to(self._base, self._leave_ms)

    def _pointer_inside(self) -> bool:
        if not self._widget.winfo_exists(): return False
        x, y = self._widget.winfo_pointerxy()
        widget = self._widget.winfo_containing(x, y)
        while widget is not None:
            if widget is self._widget: return True
            widget = getattr(widget, "master", None)
        return False

    def press(self, in_ms: int, out_ms: int) -> None:
        """Flash the pressed colour, then settle on the colour that matches the pointer."""
        self.fade_to(self._pressed, in_ms, lambda: self.fade_to(self._hover if self._hovered else self._base, out_ms))
