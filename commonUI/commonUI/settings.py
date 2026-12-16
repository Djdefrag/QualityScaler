"""Scrollable settings page made of section headings, rows and cards."""

from tkinter import StringVar
from typing import (
    Callable,
    Optional,
    Sequence,
)

from customtkinter import (
    CTkEntry,
    CTkFrame,
    CTkLabel,
    CTkScrollableFrame,
)

from .controls import Controls
from .fluent_option_menu import FluentOptionMenu


class SettingsCard(CTkFrame):
    """One bordered card of a row: a heading above a single control."""

    def __init__(self, row: "SettingsRow", column: int, controls: Controls) -> None:
        theme = controls.style.theme
        super().__init__(
            master=row,
            fg_color=theme.surface,
            corner_radius=theme.corner_radius,
            border_width=1,
            border_color=theme.border,
        )
        self._column = column
        self._controls = controls
        self._heading = None
        self._control = None
        self.grid_columnconfigure(0, weight=1)
        self.show()

    def show(self) -> None:
        gap = self._controls.style.theme.card_gap
        self.grid(row=0, column=self._column, padx=gap, pady=gap, sticky="nsew")

    def hide(self) -> None:
        # grid_forget (not grid_remove): CustomTkinter scaling re-presents removed widgets.
        self.grid_forget()

    def span(self, columns: int) -> None:
        self.grid_configure(columnspan=columns)

    def set_enabled(self, enabled: bool) -> None:
        theme = self._controls.style.theme
        self.configure(border_color=theme.border if enabled else theme.text_faint)
        if self._heading is not None:
            for child in self._heading.winfo_children():
                if isinstance(child, CTkLabel):
                    child.configure(text_color=theme.text_secondary if enabled else theme.text_faint)
        if isinstance(self._control, FluentOptionMenu):
            self._control.set_enabled(enabled)

    def set_content(self, heading: CTkFrame, control) -> None:
        theme = self._controls.style.theme
        self._heading = heading
        self._control = control
        heading.grid(row=0, column=0, padx=theme.card_padding, pady=(theme.card_padding, 0), sticky="nw")
        control.grid(row=1, column=0, padx=theme.card_padding, pady=(theme.card_gap * 2, theme.card_padding), sticky="ew")

    def add_menu(
        self,
        label: str,
        on_help: Callable[[], None],
        command: Callable[[str], None],
        values: Sequence[str],
        default_value: str,
        width: int = 194,
        variable: Optional[StringVar] = None,
    ) -> FluentOptionMenu:
        heading = self._controls.help_heading(self, label, on_help)
        menu = self._controls.option_menu(self, command, values, default_value, width=width, variable=variable)
        self.set_content(heading, menu)
        return menu

    def add_text_box(
        self,
        label: str,
        on_help: Callable[[], None],
        variable: StringVar,
        width: int = 194,
    ) -> CTkEntry:
        heading = self._controls.help_heading(self, label, on_help)
        text_box = self._controls.text_box(self, variable, width=width, height=32)
        self.set_content(heading, text_box)
        return text_box

    def add_slider(
        self,
        label: str,
        on_help: Callable[[], None],
        variable: StringVar,
        minimum: float,
        maximum: float,
        step: float,
    ) -> CTkFrame:
        heading = self._controls.help_heading(self, label, on_help)
        slider = self._controls.slider_box(self, variable, minimum, maximum, step)
        self.set_content(heading, slider)
        return slider


class SettingsRow(CTkFrame):
    """A horizontal group of equally wide cards."""

    def __init__(self, page: "SettingsPage", index: int, columns: int, controls: Controls) -> None:
        super().__init__(page, fg_color="transparent")
        self._index = index
        self._controls = controls
        for column in range(columns):
            self.grid_columnconfigure(column, weight=1, uniform="settings_cards")
        self.show()

    def show(self) -> None:
        self.grid(row=self._index, column=0, padx=self._controls.style.theme.card_padding, sticky="ew")

    def hide(self) -> None:
        self.grid_forget()

    def add_card(self, column: int = 0) -> SettingsCard:
        return SettingsCard(self, column, self._controls)


class SettingsPage(CTkScrollableFrame):
    """Vertical list of section headings and card rows."""

    def __init__(
        self,
        master,
        controls: Controls,
        section_spacing: int = 12,
        scrollbar_visible: bool = False,
    ) -> None:
        theme = controls.style.theme
        super().__init__(
            master,
            fg_color=theme.background,
            bg_color=theme.background,
            corner_radius=0,
            scrollbar_button_color=theme.border if scrollbar_visible else theme.background,
            scrollbar_button_hover_color=theme.border if scrollbar_visible else theme.background,
        )
        self.grid_columnconfigure(0, weight=1)
        self._controls = controls
        self._section_spacing = section_spacing
        self._next_row = 0

    def add_heading(self, text: str) -> None:
        theme = self._controls.style.theme
        CTkLabel(
            self,
            text=text,
            font=self._controls.style.fonts.subtitle,
            text_color=theme.text_muted,
            anchor="w",
            fg_color="transparent",
            bg_color=theme.background,
        ).grid(row=self._next_row, column=0, padx=theme.card_padding + theme.card_gap, pady=(self._section_spacing, theme.card_gap), sticky="w")
        self._next_row += 1

    def add_row(self, columns: int = 1) -> SettingsRow:
        row = SettingsRow(self, self._next_row, columns, self._controls)
        self._next_row += 1
        return row

    def scroll_to_top(self) -> None:
        self._parent_canvas.yview_moveto(0)
