"""Themed control factories shared by CustomTkinter views."""

from math import isfinite
from tkinter import StringVar
from typing import (
    Callable,
    Literal,
    Optional,
    Sequence,
)

from customtkinter import (
    CTkButton,
    CTkEntry,
    CTkFrame,
    CTkImage,
    CTkLabel,
    CTkSlider,
    CTkTextbox,
)

from .animation import HoverFade
from .fluent_option_menu import FluentOptionMenu
from .theme import (
    Color,
    Style,
)

ButtonVariant = Literal["default", "primary", "danger"]


class Controls:
    """Builds the controls of an app; colours and fonts come from the style, behaviour from the options."""

    def __init__(
        self,
        style: Style,
        separator: str = "----",
        press_in_frames: int = 3,
        press_out_frames: int = 5,
        frame_interval_ms: int = 16,
    ) -> None:
        self.style = style
        self.separator = separator
        self.press_in_frames = press_in_frames
        self.press_out_frames = press_out_frames
        self.frame_interval_ms = frame_interval_ms

    def option_menu(
        self,
        master,
        command: Callable[[str], None],
        values: Sequence[str],
        default_value: str,
        width: int = 159,
        height: int = 32,
        variable: Optional[StringVar] = None,
        bg_color: Optional[Color] = None,
        headers: Sequence[str] = (),
    ) -> FluentOptionMenu:
        menu_variable = variable if variable is not None else StringVar(master=master)
        menu_variable.set(default_value)
        return FluentOptionMenu(
            master=master,
            values=values,
            theme=self.style.theme,
            font=self.style.fonts.caption,
            variable=menu_variable,
            width=width,
            height=height,
            command=command,
            bg_color=bg_color if bg_color is not None else self.style.theme.surface,
            separator=self.separator,
            headers=headers,
            animation_interval_ms=self.frame_interval_ms,
        )

    def text_box(
        self,
        master,
        textvariable: StringVar,
        width: int,
        height: int = 26,
        state: str = "normal",
        bg_color: Optional[Color] = None,
    ) -> CTkEntry:
        theme = self.style.theme
        return CTkEntry(
            master=master,
            textvariable=textvariable,
            corner_radius=theme.corner_radius,
            width=width,
            height=height,
            font=self.style.fonts.caption,
            justify="center",
            text_color=theme.text,
            fg_color=theme.surface,
            border_width=1,
            border_color=theme.border,
            state=state,
            bg_color=bg_color if bg_color is not None else theme.surface,
        )

    def text_area(
        self,
        master,
        height: int,
        width: int = 200,
        bg_color: Optional[Color] = None,
    ) -> CTkTextbox:
        """Multi-line text input with word wrap."""
        theme = self.style.theme
        return CTkTextbox(
            master=master,
            width=width,
            height=height,
            font=self.style.fonts.paragraph or self.style.fonts.body,
            text_color=theme.text,
            fg_color=theme.surface,
            border_width=1,
            border_color=theme.border,
            corner_radius=theme.corner_radius,
            wrap="word",
            scrollbar_button_color=theme.border,
            scrollbar_button_hover_color=theme.hover,
            bg_color=bg_color if bg_color is not None else theme.surface,
        )

    def slider_box(
        self,
        master,
        variable: StringVar,
        minimum: float,
        maximum: float,
        step: float,
        width: int = 90,
        text_box_width: int = 60,
        bg_color: Optional[Color] = None,
    ) -> CTkFrame:
        """Slider bound to `variable` with a text box; typed values snap to `step` on Enter or focus out."""
        theme = self.style.theme
        background = bg_color if bg_color is not None else theme.surface
        frame = CTkFrame(master, fg_color="transparent", bg_color=background)
        slider = CTkSlider(
            master=frame,
            from_=minimum,
            to=maximum,
            number_of_steps=round((maximum - minimum) / step),
            width=width,
            progress_color=theme.accent,
            button_color=theme.slider_thumb,
            button_hover_color=theme.slider_thumb_hover,
            fg_color=theme.slider_track,
            bg_color=background,
        )

        def slider_moved(value: float) -> None: variable.set(f"{round(value, 2):g}")

        def text_changed(*_args) -> None:
            # CTk frames bind <Destroy> on an inner canvas, so the trace removes itself once the slider is gone
            if not slider.winfo_exists():
                variable.trace_remove("write", trace_id)
                return
            try: value = float(variable.get().replace(",", "."))
            except ValueError: return
            if isfinite(value): slider.set(min(maximum, max(minimum, value)))

        def snap_to_step(_event=None) -> None:
            try: value = float(variable.get().replace(",", "."))
            except ValueError: value = slider.get()
            if not isfinite(value): value = slider.get()
            value = minimum + round((value - minimum) / step) * step
            variable.set(f"{round(min(maximum, max(minimum, value)), 2):g}")

        slider.configure(command=slider_moved)
        trace_id = variable.trace_add("write", text_changed)
        text_changed()

        text_box = self.text_box(frame, variable, width=text_box_width, height=32, bg_color=background)
        frame.grid_columnconfigure(0, weight=1)
        slider.grid(row=0, column=0, sticky="ew")
        text_box.grid(row=0, column=1, padx=(10, 0))
        text_box.bind("<FocusOut>", snap_to_step)
        text_box.bind("<Return>", snap_to_step)
        return frame

    def toggle_button(
        self,
        master,
        command: Callable[[], None],
        text: str,
        checked: bool = False,
        width: int = 140,
        height: int = 32,
        bg_color: Optional[Color] = None,
    ) -> CTkButton:
        """Fluent ToggleButton: accent fill when checked; change the state with `set_toggle`."""
        theme = self.style.theme
        button = CTkButton(
            master=master,
            command=command,
            text=text,
            width=width,
            height=height,
            font=self.style.fonts.caption,
            corner_radius=theme.corner_radius,
            bg_color=bg_color if bg_color is not None else theme.surface,
        )
        self.set_toggle(button, checked)
        return button

    def set_toggle(self, button: CTkButton, checked: bool, text: Optional[str] = None) -> None:
        theme = self.style.theme
        if checked:
            base, hover = theme.accent, theme.accent_hover
            colors = dict(text_color=theme.accent_text, border_width=0, border_color=theme.accent)
        else:
            base, hover = theme.button, theme.button_hover
            colors = dict(text_color=theme.text, border_width=1, border_color=theme.border)
        if text is not None: colors["text"] = text
        fader = getattr(button, "hover_fade", None)
        if fader is None: button.hover_fade = HoverFade(button, base, hover)
        else: fader.retarget(base, hover)
        button.configure(**colors)

    def action_button(
        self,
        master,
        command: Callable[[], None],
        text: str,
        icon: Optional[CTkImage] = None,
        width: int = 140,
        height: int = 30,
        variant: ButtonVariant = "default",
        bg_color: Optional[Color] = None,
    ) -> CTkButton:
        """Button that flashes its pressed colour before running `command`."""
        theme = self.style.theme
        if variant == "danger":
            base_color, hover_color, pressed_color = theme.danger, theme.danger_hover, theme.danger_pressed
            text_color, border_color, border_width = theme.danger_text, theme.danger, 1
        elif variant == "primary":
            base_color, hover_color, pressed_color = theme.accent, theme.accent_hover, theme.accent_pressed
            text_color, border_color, border_width = theme.accent_text, theme.border, 0
        else:
            base_color, hover_color, pressed_color = theme.button, theme.button_hover, theme.hover
            text_color, border_color, border_width = theme.text, theme.border, 1

        button = CTkButton(
            master=master,
            text=text,
            image=icon,
            width=width,
            height=height,
            font=self.style.fonts.caption,
            border_width=border_width,
            corner_radius=theme.corner_radius,
            fg_color=base_color,
            hover_color=hover_color,
            text_color=text_color,
            border_color=border_color,
            bg_color=bg_color if bg_color is not None else theme.background,
        )

        fader = HoverFade(button, base_color, hover_color, pressed=pressed_color)

        def press_feedback() -> None:
            if button.winfo_exists():
                fader.press(self.press_in_frames * self.frame_interval_ms, self.press_out_frames * self.frame_interval_ms * 2)
            command()

        button.configure(command=press_feedback)
        return button

    def link_button(
        self,
        master,
        command: Callable[[], None],
        icon: CTkImage,
        size: int = 32,
        bg_color: Optional[Color] = None,
    ) -> CTkButton:
        """Borderless icon button, e.g. for social or external links."""
        theme = self.style.theme
        background = bg_color if bg_color is not None else theme.background
        button = CTkButton(
            master=master,
            command=command,
            image=icon,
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
            font=self.style.fonts.caption,
        )
        HoverFade(button, "transparent", theme.hover, background)
        return button

    def help_heading(
        self,
        master,
        text: str,
        command: Callable[[], None],
        width: int = 200,
        help_symbol: str = "?",
    ) -> CTkFrame:
        """Card heading: a button showing `help_symbol` that runs `command`, followed by the label."""
        theme, fonts = self.style.theme, self.style.fonts
        frame = CTkFrame(
            master=master,
            fg_color=theme.surface,
            bg_color=theme.surface,
            height=25,
            corner_radius=0,
            border_width=0,
        )

        button = CTkButton(
            master=frame,
            command=command,
            font=fonts.subtitle,
            text=help_symbol,
            border_width=0,
            fg_color=theme.surface,
            hover_color=theme.surface,
            text_color=theme.text_muted,
            width=20,
            height=20,
            corner_radius=theme.corner_radius,
        )
        button.bind("<Enter>", lambda e: button.configure(text_color=theme.accent))
        button.bind("<Leave>", lambda e: button.configure(text_color=theme.text_muted))
        button.grid(row=0, column=0, padx=(0, 7), pady=0, sticky="w")

        CTkLabel(
            master=frame,
            text=text,
            width=width,
            height=22,
            fg_color="transparent",
            bg_color=theme.surface,
            text_color=theme.text_secondary,
            font=fonts.label,
            anchor="w",
        ).grid(row=0, column=1, pady=0, sticky="w")

        frame.grid_propagate(False)
        frame.grid_rowconfigure(0, weight=1)
        frame.grid_columnconfigure(1, weight=1)
        return frame
