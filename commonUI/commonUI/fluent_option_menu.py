"""Fluent-style option menu for CustomTkinter applications."""

from collections.abc import Sequence
from time import monotonic as time_monotonic
from typing import (
    Callable,
    Optional,
)

from tkinter import StringVar
from customtkinter import (
    CTkButton,
    CTkCanvas,
    CTkFont,
    CTkFrame,
    CTkLabel,
    CTkScrollableFrame,
    get_appearance_mode,
)

from .animation import (
    HoverFade,
    ease_in_cubic,
    animation_progress,
    ease_out_cubic,
)
from .theme import (
    Color,
    Theme,
)


_UNSET = object()


class FluentOptionMenu(CTkFrame):
    """Option menu with a Fluent-style popup; colours come from the theme and can be changed with `configure`."""

    _ROOT_ACTIVE_MENU_ATTRIBUTE = "_fluent_option_menu_active"

    def __init__(
            self,
            master,
            values: Sequence[str],
            theme: Theme,
            font: CTkFont,
            variable: Optional[StringVar] = None,
            width: int = 140,
            height: int = 32,
            command: Optional[Callable[[str], None]] = None,
            bg_color: Optional[Color] = None,
            separator: str = "----",
            headers: Sequence[str] = (),
            dropdown_max_height: int = 320,
            row_height: int = 32,
            header_height: int = 26,
            popup_padding: int = 64,
            animation_frames: int = 8,
            animation_interval_ms: int = 16,
            animation_offset: int = 8,
            ) -> None:
        self._values = list(values)
        self._theme = theme
        self._enabled = True
        self._variable = variable
        self._selection_command = command
        self._separator = separator
        self._headers = frozenset(headers)
        self._header_height = header_height
        self._animation_frames = animation_frames
        self._animation_interval_ms = animation_interval_ms
        self._animation_offset = animation_offset
        self._popup: Optional[CTkFrame] = None
        self._popup_animation_after_id: Optional[str] = None
        self._popup_start_y = 0
        self._outside_click_binding = None
        self._menu_options = {
            "font": font,
            "text_color": theme.text,
            "fg_color": theme.surface,
            "border_color": theme.border,
            "border_width": 1,
            "corner_radius": theme.corner_radius,
            "arrow_color": None,
            "dropdown_font": font,
            "dropdown_fg_color": theme.surface,
            "dropdown_border_color": theme.border,
            "dropdown_text_color": theme.text_secondary,
            "dropdown_header_color": theme.text_muted,
            "dropdown_hover_color": theme.hover,
            "dropdown_selected_hover_color": theme.accent_hover,
            "dropdown_selected_color": theme.accent,
            "dropdown_selected_text_color": theme.accent_text,
            "dropdown_corner_radius": theme.corner_radius,
            "dropdown_border_width": 1,
            "dropdown_max_height": dropdown_max_height,
            "row_height": row_height,
            "popup_padding": popup_padding,
        }
        super().__init__(
            master=master,
            width=width,
            height=height,
            corner_radius=self._menu_options["corner_radius"],
            border_width=self._menu_options["border_width"],
            border_color=self._menu_options["border_color"],
            fg_color=self._menu_options["fg_color"],
            bg_color=self._menu_options["fg_color"] if bg_color is None else bg_color,
        )

        if self._variable is None:
            initial_value = self._values[0] if self._values else ""
            self._variable = StringVar(master=self, value=initial_value)

        self._app_window = self.winfo_toplevel()
        self._canvas.configure(takefocus=1)
        self.grid_propagate(False)
        self.grid_columnconfigure(0, weight=1)
        self.grid_rowconfigure(0, weight=1)

        self._value_label = CTkLabel(
            self,
            textvariable=self._variable,
            font=self._menu_options["font"],
            text_color=self._menu_options["text_color"],
            fg_color="transparent",
            anchor="center",
        )
        self._value_label.grid(row=0, column=0, sticky="nsew", padx=(12, 0), pady=2)

        arrow_scale = self._get_widget_scaling()
        arrow_size = round(20 * arrow_scale)
        arrow_center = arrow_size / 2
        arrow_offset = round(4 * arrow_scale)
        self._arrow_canvas = CTkCanvas(
            self,
            width=arrow_size,
            height=arrow_size,
            bg=self._canvas_color(self._menu_options["fg_color"], self._menu_options["fg_color"]),
            highlightthickness=0,
        )
        self._arrow_canvas.create_line(
            arrow_center - arrow_offset, arrow_center - 1,
            arrow_center, arrow_center + arrow_offset - 1,
            arrow_center + arrow_offset, arrow_center - 1,
            fill=self._canvas_color(self._menu_options["arrow_color"], self._menu_options["text_color"]),
            width=max(1, round(2 * arrow_scale)),
            capstyle="round",
            joinstyle="round",
            tags="chevron",
        )
        self._arrow_canvas.grid(row=0, column=1, sticky="e", padx=(0, 8), pady=2)
        self._update_arrow_scaling(arrow_scale)

        self.bind("<Button-1>", self._toggle_popup)
        self._value_label.bind("<Button-1>", self._toggle_popup)
        self._arrow_canvas.bind("<Button-1>", self._toggle_popup)
        self.bind("<Down>", self._open_popup_from_keyboard)
        self.bind("<space>", self._open_popup_from_keyboard)
        self.bind("<Return>", self._open_popup_from_keyboard)
        self._outside_click_binding = self._app_window.bind(
            "<Button-1>", self._dismiss_on_outside_click, add="+"
        )

    def configure(self, **kwargs) -> None:
        if not hasattr(self, "_menu_options"):
            super().configure(**kwargs)
            return

        values = kwargs.pop("values", _UNSET)
        variable = kwargs.pop("variable", _UNSET)
        command = kwargs.pop("command", _UNSET)
        headers = kwargs.pop("headers", _UNSET)
        option_changes = {}
        if headers is not _UNSET: self._headers = frozenset(headers)

        for key in tuple(self._menu_options):
            if key in kwargs:
                option_changes[key] = kwargs[key]
                if key not in ("fg_color", "border_color", "border_width", "corner_radius"):
                    kwargs.pop(key)

        if variable is not _UNSET:
            if variable is None:
                variable = StringVar(master=self, value=self._variable.get())
            self._variable = variable
            if hasattr(self, "_value_label"):
                self._value_label.configure(textvariable=self._variable)
        if command is not _UNSET:
            self._selection_command = command
        if option_changes:
            self._menu_options.update(option_changes)

        super().configure(**kwargs)

        if option_changes:
            self._sync_control_style()
            if hasattr(self, "_app_window"):
                self._close_popup()
        if values is not _UNSET:
            self.set_values(values)

    def cget(self, attribute_name: str):
        if attribute_name == "values":
            return list(self._values)
        if attribute_name == "headers":
            return sorted(self._headers)
        if attribute_name == "command":
            return self._selection_command
        if attribute_name in self._menu_options:
            return self._menu_options[attribute_name]
        return super().cget(attribute_name)

    def _set_appearance_mode(self, mode_string: str) -> None:
        super()._set_appearance_mode(mode_string)
        if hasattr(self, "_arrow_canvas"):
            self._sync_control_style()

    def _set_scaling(self, new_widget_scaling, new_window_scaling) -> None:
        super()._set_scaling(new_widget_scaling, new_window_scaling)
        if hasattr(self, "_arrow_canvas"):
            self._update_arrow_scaling(self._get_widget_scaling())

    def _update_arrow_scaling(self, scale: float) -> None:
        arrow_size = max(1, round(20 * scale))
        arrow_center = arrow_size / 2
        arrow_offset = round(4 * scale)
        self._arrow_canvas.configure(width=arrow_size, height=arrow_size)
        self._arrow_canvas.coords(
            "chevron",
            arrow_center - arrow_offset,
            arrow_center - 1,
            arrow_center,
            arrow_center + arrow_offset - 1,
            arrow_center + arrow_offset,
            arrow_center - 1,
        )
        self._arrow_canvas.itemconfigure("chevron", width=max(1, round(2 * scale)))
        self._arrow_canvas.grid_configure(padx=(0, round(8 * scale)))

    def _canvas_color(self, color: Optional[Color], fallback: Color) -> str:
        resolved_color = fallback if color is None else color
        if resolved_color == "transparent":
            resolved_color = getattr(self.master, "_fg_color", fallback)
        if isinstance(resolved_color, tuple):
            return resolved_color[0] if get_appearance_mode() == "Light" else resolved_color[1]
        return resolved_color

    def _sync_control_style(self) -> None:
        if not hasattr(self, "_arrow_canvas"):
            return
        self._value_label.configure(
            font=self._menu_options["font"],
            text_color=self._menu_options["text_color"] if self._enabled else self._theme.text_faint,
        )
        super().configure(
            border_color=self._menu_options["border_color"] if self._enabled else self._theme.text_faint
        )
        self._arrow_canvas.configure(
            bg=self._canvas_color(self._menu_options["fg_color"], self._menu_options["fg_color"])
        )
        self._arrow_canvas.itemconfigure(
            "chevron",
            fill=self._canvas_color(
                self._menu_options["arrow_color"],
                self._menu_options["text_color"] if self._enabled else self._theme.text_faint,
            ),
        )

    def set_enabled(self, enabled: bool) -> None:
        if self._enabled == enabled: return
        self._enabled = enabled
        if not enabled: self._close_popup(animated=False)
        self._canvas.configure(takefocus=1 if enabled else 0)
        self._sync_control_style()

    def _open_popup_from_keyboard(self, _event) -> str:
        if not self._enabled: return "break"
        self._show_popup()
        return "break"

    def _toggle_popup(self, _event=None) -> None:
        if not self._enabled: return
        if self._popup is not None:
            self._close_popup()
        else:
            self._canvas.focus_set()
            self._show_popup()

    def _show_popup(self) -> None:
        if not self._enabled: return
        active_menu = getattr(self._app_window, self._ROOT_ACTIVE_MENU_ATTRIBUTE, None)
        if active_menu is not None and active_menu is not self:
            active_menu._close_popup()

        if self._popup is not None:
            self._close_popup()
            return

        self._app_window.update_idletasks()
        scale = self._get_widget_scaling()
        popup_width = round(self.winfo_width() / scale)
        dropdown_font = self._menu_options["dropdown_font"]
        for value in self._values:
            if self._is_separator(value): continue
            popup_width = max(
                popup_width,
                round(dropdown_font.measure(value)) + self._menu_options["popup_padding"],
            )
        root_width = round(self._app_window.winfo_width() / scale)
        root_height = round(self._app_window.winfo_height() / scale)
        popup_width = min(popup_width, max(80, root_width - 16))

        row_height = self._menu_options["row_height"]
        max_height = self._menu_options["dropdown_max_height"]
        separator_count = sum(1 for value in self._values if self._is_separator(value))
        header_count = sum(1 for value in self._values if self._is_header(value))
        option_count = len(self._values) - separator_count - header_count
        content_height = option_count * (row_height + 2) + separator_count * 12 + header_count * (self._header_height + 2)
        popup_height = min(
            max(row_height + 12, content_height + 12),
            max_height,
            max(44, root_height - 16),
        )
        popup_x = round((self.winfo_rootx() - self._app_window.winfo_rootx()) / scale)
        control_y = round((self.winfo_rooty() - self._app_window.winfo_rooty()) / scale)
        control_height = round(self.winfo_height() / scale)
        popup_y = control_y + control_height
        if popup_y + popup_height > root_height - 8:
            popup_y = control_y - popup_height
        popup_x = min(max(8, popup_x), max(8, root_width - popup_width - 8))
        popup_y = min(max(8, popup_y), max(8, root_height - popup_height - 8))
        opens_upwards = popup_y < control_y

        popup = CTkFrame(
            self._app_window,
            width=popup_width,
            height=popup_height,
            fg_color=self._menu_options["dropdown_fg_color"],
            corner_radius=self._menu_options["dropdown_corner_radius"],
            border_width=self._menu_options["dropdown_border_width"],
            border_color=self._menu_options["dropdown_border_color"],
        )

        popup.bind("<Escape>", lambda _event: self._close_popup())
        popup.place(x=popup_x, y=popup_y)
        if content_height + 12 > max_height:
            options = CTkScrollableFrame(
                popup,
                width=popup_width - 12,
                height=popup_height - 12,
                fg_color="transparent",
                corner_radius=0,
            )
        else:
            options = CTkFrame(popup, fg_color="transparent", corner_radius=0)
        options.pack(fill="both", expand=True, padx=4, pady=4)

        buttons = []
        for value in self._values:
            if self._is_separator(value):
                CTkFrame(
                    options,
                    height=1,
                    fg_color=self._menu_options["dropdown_border_color"],
                    corner_radius=0,
                ).pack(fill="x", padx=12, pady=5)
                continue
            if self._is_header(value):
                CTkLabel(
                    options,
                    text=value,
                    height=self._header_height,
                    font=self._menu_options["dropdown_font"],
                    text_color=self._menu_options["dropdown_header_color"],
                    fg_color="transparent",
                    anchor="w",
                ).pack(fill="x", padx=14, pady=(1, 1))
                continue

            selected = value == self._variable.get()
            option_button = CTkButton(
                options,
                text=value,
                width=popup_width - 28,
                height=row_height,
                command=lambda selected_value=value: self._select(selected_value),
                font=self._menu_options["dropdown_font"],
                anchor="w",
                corner_radius=self._menu_options["dropdown_corner_radius"],
                border_width=0,
                fg_color=self._menu_options["dropdown_selected_color"] if selected else "transparent",
                hover_color=(
                    self._menu_options["dropdown_selected_hover_color"]
                    if selected else self._menu_options["dropdown_hover_color"]
                ),
                text_color=self._menu_options["dropdown_selected_text_color"] if selected else self._menu_options["dropdown_text_color"],
            )
            option_button.pack(fill="x", padx=2, pady=1)
            HoverFade(
                option_button,
                self._menu_options["dropdown_selected_color"] if selected else "transparent",
                self._menu_options["dropdown_selected_hover_color"] if selected else self._menu_options["dropdown_hover_color"],
                self._menu_options["dropdown_fg_color"],
                enter_ms=80,
                leave_ms=140,
            )
            buttons.append(option_button)
            option_button.bind("<Escape>", lambda _event: self._close_popup())

        for index, option_button in enumerate(buttons):
            option_button.bind("<Up>", lambda _event, i=index: self._focus_option(buttons, i - 1))
            option_button.bind("<Down>", lambda _event, i=index: self._focus_option(buttons, i + 1))

        self._popup = popup
        setattr(self._app_window, self._ROOT_ACTIVE_MENU_ATTRIBUTE, self)
        start_y = popup_y + self._animation_offset if opens_upwards else popup_y - self._animation_offset
        self._popup_start_y = start_y
        popup.place(x=popup_x, y=start_y)
        popup.lift()
        self._animate_popup_open(popup, popup_x, start_y, popup_y)
        if buttons:
            selected_index = next(
                (index for index, button in enumerate(buttons) if button.cget("text") == self._variable.get()),
                0,
            )
            buttons[selected_index].focus_set()

    def _animate_popup_open(
        self,
        popup: CTkFrame,
        x: int,
        start_y: int,
        target_y: int,
        started_at: Optional[float] = None,
    ) -> None:
        self._popup_animation_after_id = None
        if self._popup is not popup or not popup.winfo_exists(): return

        started_at = time_monotonic() if started_at is None else started_at
        progress = animation_progress(
            started_at,
            (self._animation_frames - 1) * self._animation_interval_ms,
        )
        eased_progress = ease_out_cubic(progress)
        y = round(start_y + (target_y - start_y) * eased_progress)
        popup.place(x=x, y=y)

        if progress < 1:
            self._popup_animation_after_id = popup.after(
                self._animation_interval_ms,
                lambda: self._animate_popup_open(popup, x, start_y, target_y, started_at),
            )

    def _is_separator(self, value: str) -> bool:
        return value == self._separator

    def _is_header(self, value: str) -> bool:
        return value in self._headers

    @staticmethod
    def _focus_option(buttons: list[CTkButton], index: int) -> str:
        if buttons:
            buttons[index % len(buttons)].focus_set()
        return "break"

    def _select(self, value: str) -> None:
        if not self._enabled: return
        self._variable.set(value)
        self._close_popup()
        if self._selection_command is not None:
            self._selection_command(value)

    def _dismiss_on_outside_click(self, event) -> None:
        if self._popup is None:
            return
        if self._is_inside(event.widget, self) or self._is_inside(event.widget, self._popup):
            return
        self._close_popup()

    @staticmethod
    def _is_inside(widget, parent) -> bool:
        while widget is not None:
            if widget is parent:
                return True
            widget = getattr(widget, "master", None)
        return False

    def _close_popup(self, animated: bool = True) -> None:
        popup = self._popup
        self._popup = None
        if popup is not None and popup.winfo_exists():
            if self._popup_animation_after_id is not None:
                popup.after_cancel(self._popup_animation_after_id)
                self._popup_animation_after_id = None
            if animated:
                scale = popup._get_widget_scaling()
                info = popup.place_info()
                x, y = round(int(info["x"]) / scale), round(int(info["y"]) / scale)
                self._animate_popup_close(popup, x, y, self._popup_start_y)
            else:
                popup.destroy()
            self._canvas.focus_set()
        if getattr(self._app_window, self._ROOT_ACTIVE_MENU_ATTRIBUTE, None) is self:
            setattr(self._app_window, self._ROOT_ACTIVE_MENU_ATTRIBUTE, None)

    def _animate_popup_close(
        self,
        popup: CTkFrame,
        x: int,
        from_y: int,
        to_y: int,
        started_at: Optional[float] = None,
    ) -> None:
        # Slides back towards the control and is destroyed at the end; the menu is already closed for the logic.
        if not popup.winfo_exists(): return
        started_at = time_monotonic() if started_at is None else started_at
        progress = animation_progress(
            started_at,
            (self._animation_frames - 1) * self._animation_interval_ms,
        )
        if progress >= 1:
            popup.destroy()
            return
        eased_progress = ease_in_cubic(progress)
        popup.place(x=x, y=round(from_y + (to_y - from_y) * eased_progress))
        popup.after(self._animation_interval_ms, lambda: self._animate_popup_close(popup, x, from_y, to_y, started_at))

    def destroy(self) -> None:
        # CTk widgets bind <Destroy> on an inner canvas, so cleanup runs here: the toplevel binding must not outlive the menu.
        self._close_popup(animated=False)
        if self._outside_click_binding is not None and self._app_window.winfo_exists():
            self._app_window.unbind("<Button-1>", self._outside_click_binding)
            self._outside_click_binding = None
        super().destroy()

    def get(self) -> str:
        return self._variable.get()

    def set(self, value: str) -> None:
        self._variable.set(value)

    def set_values(self, values: Sequence[str]) -> None:
        self._values = list(values)
        self._close_popup()
