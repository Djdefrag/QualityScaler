"""WinUI-style content dialog drawn inside the window: dimmed backdrop, rounded card and structured help content."""

from dataclasses import dataclass
from tkinter import (
    TclError as tkinter_TclError,
    Toplevel as tkinter_Toplevel,
)
from time import monotonic as time_monotonic
from typing import (
    Literal,
    Optional,
)

from customtkinter import (
    CTkButton,
    CTkFrame,
    CTkLabel,
    CTkScrollableFrame,
)

from .animation import (
    animation_progress,
    ease_in_cubic,
    ease_out_cubic,
    lerp_hex,
    resolve_color,
)
from .controls import Controls
from .theme import Style

InfoTone = Literal["info", "warning", "error"]

def _format_info_text(text: str) -> str:
    return text.replace(". ", ".\n")


@dataclass(frozen=True)
class InfoItem:
    """One entry of a section: a short term and its description."""

    term: str
    description: str = ""
    tone: InfoTone = "info"


@dataclass(frozen=True)
class InfoSection:
    heading: str = ""
    text: str = ""
    items: tuple[InfoItem, ...] = ()


@dataclass(frozen=True)
class InfoContent:
    """Everything a dialog shows: title, lead sentence, sections and an optional highlighted note.

    `note_tone` styles the note as information, warning or error; a non-empty `copy_text` adds a copy button.
    """

    title: str
    summary: str = ""
    sections: tuple[InfoSection, ...] = ()
    note_title: str = ""
    note: str = ""
    note_tone: InfoTone = "info"
    copy_text: str = ""


@dataclass(frozen=True)
class InfoDialogTexts:
    close: str = "Close"
    copy: str = "Copy log"
    copied: str = "Copied"


@dataclass(frozen=True)
class InfoDialogOptions:
    """Sizes and animation timing; sizes are logical pixels."""

    width: int = 620
    margin: int = 28
    max_height_ratio: float = 0.88
    padding: int = 24
    scrollbar_width: int = 22
    backdrop_darkness: float = 0.55
    slide_offset: int = 18
    frames: int = 10
    frame_interval_ms: int = 16


class InfoDialog:
    """Content dialog over the window; closes with its button, Esc, Enter or a click on the backdrop."""

    def __init__(
        self,
        window,
        style: Style,
        content: InfoContent,
        texts: InfoDialogTexts = InfoDialogTexts(),
        options: InfoDialogOptions = InfoDialogOptions(),
    ) -> None:
        self._window = window
        self._style = style
        self._content = content
        self._texts = texts
        self._options = options
        self._after_id: Optional[str] = None
        self._key_bindings: list[tuple[str, str]] = []
        self._dialog_window = None
        self._dialog_geometry: Optional[tuple[int, int, int, int, float]] = None
        self._backdrop_uses_alpha = True
        self._backdrop_progress = 0.0
        self._current_y = options.slide_offset
        self.is_open = True

        self._backdrop = self._create_backdrop()
        self._card = self._create_card()
        self._place_dialog(self._current_y)
        self._key_bindings = [(key, self._dialog_window.bind(key, self._on_key, add="+")) for key in ("<Escape>", "<Return>")]
        self._card.focus_set()
        self._animate_in()

    def close(self, animate: bool = True) -> None:
        if not self.is_open: return
        self.is_open = False
        if self._after_id is not None: self._window.after_cancel(self._after_id)
        self._after_id = None
        for key, binding in self._key_bindings: self._dialog_window.unbind(key, binding)
        self._key_bindings.clear()
        if animate:
            self._animate_out(start_y=self._current_y, start_backdrop_progress=self._backdrop_progress)
        else:
            self._finish_close()

    def _finish_close(self) -> None:
        self._card.destroy()
        self._dialog_window.destroy()
        self._backdrop.destroy()

    def _on_key(self, _event=None) -> str:
        self.close()
        return "break"

    # Backdrop ---------------------------------------------

    def _create_backdrop(self) -> tkinter_Toplevel:
        theme, options = self._style.theme, self._options
        self._backdrop_color = lerp_hex(theme.background, "#000000", options.backdrop_darkness)
        self._window.update_idletasks()
        width, height = self._window.winfo_width(), self._window.winfo_height()
        x, y = self._window.winfo_rootx(), self._window.winfo_rooty()
        backdrop = tkinter_Toplevel(self._window)
        backdrop.withdraw()
        backdrop.overrideredirect(True)
        backdrop.transient(self._window)
        backdrop.configure(bg="#000000")
        backdrop.geometry(f"{width}x{height}+{x}+{y}")
        try:
            backdrop.attributes("-alpha", 0.0)
        except tkinter_TclError:
            self._backdrop_uses_alpha = False
            backdrop.configure(bg=resolve_color(theme.background))
        backdrop.bind("<Button-1>", lambda _event: self.close())
        backdrop.deiconify()
        backdrop.lift()
        return backdrop

    # Card -------------------------------------------------

    def _create_card(self) -> CTkFrame:
        theme, options = self._style.theme, self._options
        dialog_window = tkinter_Toplevel(self._window)
        dialog_window.withdraw()
        dialog_window.overrideredirect(True)
        dialog_window.transient(self._window)
        dialog_window.configure(bg=resolve_color(theme.surface))
        self._dialog_window = dialog_window
        card = CTkFrame(
            dialog_window,
            fg_color=theme.surface,
            bg_color=theme.surface,
            corner_radius=theme.corner_radius,
            border_width=1,
            border_color=theme.border,
        )
        scale = card._get_widget_scaling()
        window_width = self._window.winfo_width() / scale
        window_height = self._window.winfo_height() / scale
        width = int(min(options.width, window_width - 2 * options.margin))
        card.grid_columnconfigure(0, weight=1)

        header = self._create_header(card, width - 2 * options.padding)
        header.grid(row=0, column=0, sticky="ew", padx=options.padding, pady=(22, 10))

        footer = self._create_footer(card)
        footer.grid(row=2, column=0, sticky="ew")
        for widget in (header, footer): widget.update_idletasks()
        header_height = header.winfo_reqheight() / scale + 32
        footer_height = footer.winfo_reqheight() / scale
        available_height = window_height * options.max_height_ratio - header_height - footer_height - 4

        # Build short help content only once; long content is rebuilt inside a scrollable frame.
        full_width = width - 2 * options.padding
        body = CTkFrame(card, fg_color="transparent", width=1, height=1)
        body.grid_columnconfigure(0, weight=1)
        self._fill_body(body, full_width)
        body.update_idletasks()
        if body.winfo_reqheight() / scale + 12 <= available_height:
            body.grid(row=1, column=0, sticky="ew", padx=options.padding, pady=(0, 12))
        else:
            body.destroy()
            scroll = CTkScrollableFrame(
                card,
                fg_color="transparent",
                corner_radius=0,
                width=width - options.padding - 8,
                height=int(available_height),
                scrollbar_button_color=theme.border,
                scrollbar_button_hover_color=theme.text_faint,
            )
            scroll.grid(row=1, column=0, sticky="ew", padx=(options.padding, 8))
            scroll.grid_columnconfigure(0, weight=1)
            body = CTkFrame(scroll, fg_color="transparent", width=1, height=1)
            body.grid(row=0, column=0, sticky="ew", pady=(0, 12))
            self._fill_body(body, full_width - options.scrollbar_width)
        body.grid_columnconfigure(0, weight=1)

        card.update_idletasks()
        height = int(card.winfo_reqheight() / scale)
        card.configure(width=width, height=height)
        card.grid_propagate(False)
        physical_width, physical_height = round(width * scale), round(height * scale)
        root_x, root_y = self._window.winfo_rootx(), self._window.winfo_rooty()
        x = root_x + (self._window.winfo_width() - physical_width) // 2
        y = root_y + (self._window.winfo_height() - physical_height) // 2
        self._dialog_geometry = (physical_width, physical_height, x, y, scale)
        dialog_window.geometry(f"{physical_width}x{physical_height}+{x}+{y + round(options.slide_offset * scale)}")
        card.place(x=0, y=0, relwidth=1, relheight=1)
        dialog_window.deiconify()
        dialog_window.lift()
        return card

    def _place_dialog(self, y_offset: int) -> None:
        geometry = self._dialog_geometry
        if geometry is None: raise RuntimeError("Info dialog geometry has not been initialized")
        width, height, x, base_y, scale = geometry
        self._dialog_window.geometry(f"{width}x{height}+{x}+{base_y + round(y_offset * scale)}")

    def _create_header(self, card: CTkFrame, width: int) -> CTkFrame:
        theme, fonts = self._style.theme, self._style.fonts
        header = CTkFrame(card, fg_color="transparent")
        header.grid_columnconfigure(0, weight=1)
        CTkLabel(header, text=self._content.title, font=fonts.title, text_color=theme.text, anchor="w", justify="left", width=width, wraplength=width).grid(row=0, column=0, sticky="w")
        if self._content.summary:
            CTkLabel(header, text=_format_info_text(self._content.summary), font=self._paragraph_font, text_color=theme.text_muted, anchor="w", justify="left", width=width, wraplength=width).grid(row=1, column=0, sticky="w", pady=(4, 0))
        return header

    def _create_footer(self, card: CTkFrame) -> CTkFrame:
        theme = self._style.theme
        controls = Controls(self._style)
        footer = CTkFrame(card, fg_color="transparent")
        footer.grid_columnconfigure(0, weight=1)
        CTkFrame(footer, height=1, fg_color=theme.border, corner_radius=0).grid(row=0, column=0, sticky="ew")

        buttons = CTkFrame(footer, fg_color="transparent")
        buttons.grid(row=1, column=0, sticky="e", padx=self._options.padding, pady=14)
        if self._content.copy_text:
            copy_button = controls.action_button(buttons, command=lambda: self._copy_text(copy_button), text=self._texts.copy, width=112, height=32, bg_color=theme.surface)
            copy_button.pack(side="left", padx=(0, 8))
        controls.action_button(buttons, command=self.close, text=self._texts.close, width=112, height=32, variant="primary", bg_color=theme.surface).pack(side="left")
        return footer

    def _copy_text(self, button: CTkButton) -> None:
        self._window.clipboard_clear()
        self._window.clipboard_append(self._content.copy_text)
        button.configure(text=self._texts.copied)

    @property
    def _paragraph_font(self):
        fonts = self._style.fonts
        return fonts.paragraph if fonts.paragraph is not None else fonts.body

    # Body -------------------------------------------------

    def _fill_body(self, body: CTkFrame, text_width: int) -> None:
        theme, fonts = self._style.theme, self._style.fonts
        term_width = self._term_width(text_width)
        row = 0
        for section in self._content.sections:
            if section.heading:
                CTkLabel(body, text=section.heading, font=fonts.subtitle, text_color=theme.text, anchor="w", justify="left", width=text_width, wraplength=text_width).grid(row=row, column=0, sticky="w", pady=(12, 6))
                row += 1
            if section.text:
                CTkLabel(body, text=_format_info_text(section.text), font=self._paragraph_font, text_color=theme.text_secondary, anchor="w", justify="left", width=text_width, wraplength=text_width).grid(row=row, column=0, sticky="w", pady=(0, 6))
                row += 1
            for item in section.items:
                self._create_item(body, item, term_width, text_width).grid(row=row, column=0, sticky="ew", pady=(0, 6))
                row += 1
        if self._content.note:
            self._create_note(body, text_width).grid(row=row, column=0, sticky="ew", pady=(14, 0))

    def _term_width(self, text_width: int) -> int:
        # One width for the whole dialog keeps every description aligned.
        terms = [item.term for section in self._content.sections for item in section.items if item.description]
        widest = max((max(self._style.fonts.label.measure(line) for line in term.split("\n")) for term in terms), default=0)
        return int(min(max(widest + 4, 60), text_width * 0.36))

    def _create_item(self, parent: CTkFrame, item: InfoItem, term_width: int, text_width: int) -> CTkFrame:
        theme, fonts = self._style.theme, self._style.fonts
        inner_padding = 14
        term_color = {"warning": theme.warning, "error": theme.danger}.get(item.tone, theme.text)
        frame = CTkFrame(parent, fg_color=theme.button, corner_radius=theme.corner_radius, border_width=0)
        frame.grid_columnconfigure(1, weight=1)

        if not item.description:
            width = text_width - 2 * inner_padding
            CTkLabel(frame, text=item.term, font=fonts.label, text_color=term_color, anchor="w", justify="left", width=width, height=1, wraplength=width).grid(row=0, column=0, columnspan=2, padx=inner_padding, pady=10, sticky="w")
            return frame

        description_width = text_width - term_width - 3 * inner_padding
        CTkLabel(frame, text=item.term, font=fonts.label, text_color=term_color, anchor="nw", justify="left", width=term_width, height=1, wraplength=term_width).grid(row=0, column=0, padx=(inner_padding, inner_padding), pady=10, sticky="nw")
        CTkLabel(frame, text=_format_info_text(item.description), font=self._paragraph_font, text_color=theme.text_secondary, anchor="nw", justify="left", width=description_width, height=1, wraplength=description_width).grid(row=0, column=1, padx=(0, inner_padding), pady=10, sticky="nw")
        return frame

    def _create_note(self, parent: CTkFrame, text_width: int) -> CTkFrame:
        theme, fonts = self._style.theme, self._style.fonts
        note_width = text_width - 44
        strip_color, background, title_color, text_color = {
            "error": (theme.danger, theme.danger_soft, theme.danger_soft_text, theme.danger_soft_text),
            "warning": (theme.warning, theme.button, theme.text, theme.text_secondary),
        }.get(self._content.note_tone, (theme.accent, theme.button, theme.text, theme.text_secondary))
        frame = CTkFrame(parent, fg_color=background, corner_radius=theme.corner_radius, border_width=0)
        frame.grid_columnconfigure(1, weight=1)
        CTkFrame(frame, width=4, height=1, fg_color=strip_color, corner_radius=2).grid(row=0, column=0, rowspan=2, sticky="ns", padx=(12, 0), pady=12)
        text_row = 0
        if self._content.note_title:
            CTkLabel(frame, text=self._content.note_title, font=fonts.label, text_color=title_color, anchor="w", justify="left", width=note_width, wraplength=note_width).grid(row=0, column=1, padx=(12, 14), pady=(12, 0), sticky="w")
            text_row = 1
        CTkLabel(frame, text=_format_info_text(self._content.note), font=self._paragraph_font, text_color=text_color, anchor="w", justify="left", width=note_width, wraplength=note_width).grid(row=text_row, column=1, padx=(12, 14), pady=(2 if text_row else 12, 12), sticky="w")
        return frame

    # Animation --------------------------------------------

    def _animate_in(self, started_at: Optional[float] = None) -> None:
        self._after_id = None
        if not self.is_open or not self._card.winfo_exists(): return
        options = self._options
        started_at = time_monotonic() if started_at is None else started_at
        progress = ease_out_cubic(
            animation_progress(started_at, (options.frames - 1) * options.frame_interval_ms)
        )
        self._current_y = round(options.slide_offset * (1 - progress))
        self._place_dialog(self._current_y)
        self._update_backdrop(progress)
        if progress < 1:
            self._after_id = self._window.after(options.frame_interval_ms, self._animate_in, started_at)

    def _animate_out(
            self,
            started_at: Optional[float] = None,
            start_y: Optional[int] = None,
            start_backdrop_progress: Optional[float] = None,
            ) -> None:
        self._after_id = None
        if not self._card.winfo_exists(): return
        options = self._options
        started_at = time_monotonic() if started_at is None else started_at
        start_y = self._current_y if start_y is None else start_y
        start_backdrop_progress = self._backdrop_progress if start_backdrop_progress is None else start_backdrop_progress
        progress = ease_in_cubic(
            animation_progress(started_at, (options.frames - 1) * options.frame_interval_ms)
        )
        self._current_y = round(start_y + (options.slide_offset - start_y) * progress)
        self._place_dialog(self._current_y)
        self._update_backdrop(start_backdrop_progress * (1 - progress))
        if progress < 1:
            self._after_id = self._window.after(options.frame_interval_ms, self._animate_out, started_at, start_y, start_backdrop_progress)
        else:
            self._finish_close()

    def _update_backdrop(self, progress: float) -> None:
        self._backdrop_progress = progress
        darkness = self._options.backdrop_darkness * progress
        if self._backdrop_uses_alpha:
            self._backdrop.attributes("-alpha", darkness)
        else:
            self._backdrop.configure(bg=lerp_hex(self._style.theme.background, "#000000", darkness))
