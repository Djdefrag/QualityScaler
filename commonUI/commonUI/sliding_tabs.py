"""Tab bar whose pages slide horizontally together with a moving underline."""

from time import monotonic
from typing import (
    Callable,
    Optional,
    Sequence,
)

from customtkinter import (
    CTkButton,
    CTkFrame,
)

from .animation import (
    HoverFade,
    ease_out_cubic,
)
from .controls import Controls
from .settings import SettingsPage


class SlidingTabs:
    """Tab bar and viewport whose pages slide together with the underline; the caller places both frames."""

    def __init__(
        self,
        master,
        titles: Sequence[str],
        controls: Controls,
        tab_width: int = 150,
        duration_ms: int = 180,
        interval_ms: int = 16,
        on_select: Optional[Callable[[int], None]] = None,
        settings_scrollbar_visible: bool = False,
    ) -> None:
        style = controls.style
        theme = style.theme
        self._theme = theme
        self._tab_width = tab_width
        self._duration_ms = duration_ms
        self._interval_ms = interval_ms
        self._gap = theme.card_gap * 2
        self._on_select = on_select

        self.viewport = CTkFrame(master, fg_color=theme.background, bg_color=theme.background, corner_radius=0, border_width=0)
        self.pages = [
            SettingsPage(self.viewport, controls, scrollbar_visible=settings_scrollbar_visible)
            for _ in titles
        ]
        self.tab_bar = CTkFrame(master, fg_color="transparent", bg_color=theme.background, height=42, corner_radius=0, border_width=0)

        self.selected = 0
        self._position = 0.0
        self._after_id: Optional[str] = None
        self._buttons: list[CTkButton] = []
        self._slots: list[CTkFrame] = []
        for column, title in enumerate(titles):
            button = CTkButton(
                self.tab_bar,
                command=lambda index=column: self.select(index),
                text=title,
                width=tab_width,
                height=32,
                font=style.fonts.label,
                border_width=0,
                corner_radius=theme.corner_radius - 2,
                fg_color="transparent",
                hover_color=theme.surface,
                text_color=theme.text,
                bg_color=theme.background,
            )
            button.grid(row=0, column=column, padx=(0, self._gap), pady=(0, theme.card_gap), sticky="w")
            HoverFade(button, "transparent", theme.surface, theme.background)
            slot = CTkFrame(self.tab_bar, width=tab_width, height=2, corner_radius=0, border_width=0, fg_color=theme.background, bg_color=theme.background)
            slot.grid(row=1, column=column, padx=(0, self._gap), sticky="ew")
            self._buttons.append(button)
            self._slots.append(slot)
        self._indicator = CTkFrame(self.tab_bar, height=2, corner_radius=0, border_width=0, fg_color=theme.accent, bg_color=theme.background)
        self._style_buttons()
        self.refresh_layout()

    def select(self, index: int) -> None:
        if index == self.selected:
            self.refresh_layout()
            if self._on_select is not None:
                self._on_select(index)
            return

        self.selected = index
        self.pages[index].scroll_to_top()
        self._style_buttons()
        self._slide_to_selected()
        if self._on_select is not None:
            self._on_select(index)

    def refresh_layout(self) -> None:
        """Snap pages and underline to the selected tab (also needed after a scaling change)."""
        self._cancel_slide()
        self._position = float(self.selected)
        self._place_pages()
        self.tab_bar.update_idletasks()
        x, y, width, height = self._slot_geometry()
        self._indicator.configure(width=width, height=height)
        self._indicator.place(x=x, y=y)

    def _style_buttons(self) -> None:
        for index, button in enumerate(self._buttons):
            button.configure(text_color=self._theme.text if index == self.selected else self._theme.text_muted)

    def _place_pages(self) -> None:
        for index, page in enumerate(self.pages):
            page.place(relx=index - self._position, rely=0, relwidth=1, relheight=1)

    def _slot_geometry(self) -> tuple[int, int, int, int]:
        slot = self._slots[self.selected]
        scale = slot._get_widget_scaling()
        return (
            round(slot.winfo_x() / scale),
            round(slot.winfo_y() / scale),
            round(slot.winfo_width() / scale),
            round(slot.winfo_height() / scale),
        )

    def _cancel_slide(self) -> None:
        if self._after_id is not None:
            self.tab_bar.after_cancel(self._after_id)
            self._after_id = None

    def _slide_to_selected(self) -> None:
        self._cancel_slide()
        self.pages[self.selected].lift()

        indicator = self._indicator
        scale = indicator._get_widget_scaling()
        start_x = round(indicator.winfo_x() / scale)
        target_x, target_y, target_width, target_height = self._slot_geometry()
        indicator.configure(width=target_width, height=target_height)

        if target_width <= 0 or not indicator.winfo_ismapped():
            self.refresh_layout()
            return

        start_position = self._position
        target_position = float(self.selected)
        started_at = monotonic()

        def step() -> None:
            if not indicator.winfo_exists():
                self._after_id = None
                return

            progress = min((monotonic() - started_at) * 1000 / self._duration_ms, 1)
            eased_progress = ease_out_cubic(progress)
            self._position = start_position + (target_position - start_position) * eased_progress
            self._place_pages()
            indicator.place(x=round(start_x + (target_x - start_x) * eased_progress), y=target_y)
            self._after_id = None if progress >= 1 else self.tab_bar.after(self._interval_ms, step)

        step()
