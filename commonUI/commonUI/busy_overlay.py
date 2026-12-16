"""Full-window busy screen shown while a blocking UI task runs."""

from typing import (
    Callable,
    Optional,
)

from customtkinter import (
    CTkFrame,
    CTkLabel,
)

from .theme import Style


class BusyOverlay:
    """Covers the window with a message before a task runs and keeps it visible for a while afterwards."""

    def __init__(
        self,
        window,
        style: Style,
        text: str,
        start_delay_ms: int = 1000,
        hold_after_ms: int = 2000,
    ) -> None:
        self._window = window
        self._style = style
        self._text = text
        self._start_delay_ms = start_delay_ms
        self._hold_after_ms = hold_after_ms
        self._frame: Optional[CTkFrame] = None
        self._after_id: Optional[str] = None

    def run(self, task: Callable[[], None]) -> None:
        if self._after_id is not None:
            self._window.after_cancel(self._after_id)
        self._hide()
        self._show()
        self._after_id = self._window.after(self._start_delay_ms, self._run_task, task)

    def _run_task(self, task: Callable[[], None]) -> None:
        self._after_id = None
        try:
            task()
        finally:
            if self._window.winfo_exists(): self._after_id = self._window.after(self._hold_after_ms, self._hide)

    def _show(self) -> None:
        theme = self._style.theme
        frame = CTkFrame(self._window, fg_color=theme.surface, bg_color=theme.background, corner_radius=0, border_width=0)
        frame.place(relx=0, rely=0, relwidth=1, relheight=1)
        CTkLabel(
            frame,
            text=self._text,
            font=self._style.fonts.title,
            text_color=theme.text,
            fg_color="transparent",
            bg_color=theme.surface,
            justify="center",
            anchor="center",
        ).place(relx=0.5, rely=0.5, anchor="center")
        frame.lift()
        self._frame = frame
        self._window.update_idletasks()

    def _hide(self) -> None:
        frame, self._frame = self._frame, None
        self._after_id = None
        if frame is not None and frame.winfo_exists():
            frame.destroy()
