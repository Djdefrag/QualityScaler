"""CustomTkinter dialogs used by application views."""

from dataclasses import dataclass
from tkinter import StringVar
from typing import (
    Optional,
    Sequence,
)

from customtkinter import (
    CTkButton,
    CTkEntry,
    CTkFrame,
    CTkLabel,
    CTkTextbox,
    CTkToplevel,
)

from .animation import HoverFade
from .theme import Style


def _center_on_parent(dialog: CTkToplevel) -> None:
    dialog.update_idletasks()
    width, height = dialog.winfo_width(), dialog.winfo_height()
    parent_x, parent_y = dialog.master.winfo_rootx(), dialog.master.winfo_rooty()
    parent_width, parent_height = dialog.master.winfo_width(), dialog.master.winfo_height()
    dialog.geometry(f"+{parent_x + (parent_width - width) // 2}+{parent_y + (parent_height - height) // 2}")


@dataclass(frozen=True)
class MessageBoxTexts:
    ok: str = "OK"
    copy: str = "Copy log"
    copied: str = "Copied"
    default_prefix: str = "Default: "


class MessageBox(CTkToplevel):
    """Modal message dialog: a subtitle, a scrollable body and OK; error dialogs also offer to copy the text."""

    def __init__(
        self,
        master,
        style: Style,
        title: str,
        subtitle: str,
        option_list: Sequence[str],
        message_type: str = "info",
        default_value: Optional[str] = None,
        texts: MessageBoxTexts = MessageBoxTexts(),
        width: int = 560,
        body_height: int = 240,
    ) -> None:
        super().__init__(master)
        self._style = style
        self._message_type = message_type
        self._subtitle = subtitle
        self._default_value = default_value
        self._option_list = list(option_list)
        self._texts = texts
        self._width = width
        self._body_height = body_height
        self._row = 0

        self.configure(fg_color=style.theme.background)
        self.title(title)
        self.transient(master)
        self.protocol("WM_DELETE_WINDOW", self._close)
        self.bind("<Escape>", self._close)
        self.lift()
        self.after(10, self._create_widgets)
        self.resizable(False, False)
        self.grab_set()

    def _close(self, _event=None) -> None:
        self.grab_release()
        self.destroy()

    def _copy_log(self, button: CTkButton) -> None:
        self.clipboard_clear()
        self.clipboard_append("\n".join(self._option_list))
        button.configure(text=self._texts.copied)

    def _create_widgets(self) -> None:
        theme, fonts = self._style.theme, self._style.fonts
        self.grid_columnconfigure(0, weight=1)

        CTkLabel(
            self,
            text=self._subtitle,
            width=self._width,
            anchor="w",
            justify="left",
            fg_color="transparent",
            text_color=theme.danger if self._message_type == "error" else theme.text_secondary,
            font=fonts.label,
            wraplength=self._width,
        ).grid(row=self._row, column=0, padx=24, pady=(20, 12), sticky="ew")
        self._row += 1

        if self._default_value is not None:
            CTkLabel(
                self,
                text=f"{self._texts.default_prefix}{self._default_value}",
                width=self._width,
                anchor="w",
                justify="left",
                fg_color="transparent",
                text_color=theme.text_muted,
                font=fonts.body,
                wraplength=self._width,
            ).grid(row=self._row, column=0, padx=24, pady=(0, 12), sticky="ew")
            self._row += 1

        content = CTkTextbox(
            self,
            width=self._width,
            height=self._body_height,
            wrap="word",
            font=fonts.body,
            fg_color=theme.surface,
            border_color=theme.border,
            border_width=1,
            corner_radius=theme.corner_radius,
            text_color=theme.text_secondary,
            scrollbar_button_color=theme.border,
            scrollbar_button_hover_color=theme.hover,
        )
        content.grid(row=self._row, column=0, padx=24, sticky="ew")
        content.insert("1.0", "\n\n".join(text.strip() for text in self._option_list))
        content.configure(state="disabled")
        self._row += 1

        button_row = CTkFrame(self, fg_color="transparent")
        button_row.grid(row=self._row, column=0, padx=24, pady=20, sticky="e")

        if self._message_type == "error":
            copy_button = CTkButton(
                button_row,
                text=self._texts.copy,
                width=112,
                font=fonts.caption,
                border_width=1,
                corner_radius=theme.corner_radius,
                fg_color=theme.button,
                hover_color=theme.button_hover,
                text_color=theme.text,
                border_color=theme.border,
                command=lambda: self._copy_log(copy_button),
            )
            copy_button.pack(side="left", padx=(0, 8))
            HoverFade(copy_button, theme.button, theme.button_hover)

        ok_button = CTkButton(
            button_row,
            text=self._texts.ok,
            width=96,
            font=fonts.caption,
            border_width=0,
            corner_radius=theme.corner_radius,
            fg_color=theme.accent,
            hover_color=theme.accent_hover,
            text_color=theme.accent_text,
            command=self._close,
        )
        ok_button.pack(side="left")
        HoverFade(ok_button, theme.accent, theme.accent_hover)

        _center_on_parent(self)


@dataclass(frozen=True)
class InputDialogTexts:
    ok: str = "OK"
    cancel: str = "Cancel"


class InputDialog(CTkToplevel):
    """Modal single-line text input; `get_input()` waits for the dialog and returns the text, or None if cancelled."""

    def __init__(
        self,
        master,
        style: Style,
        title: str,
        prompt: str,
        initial_value: str = "",
        max_length: Optional[int] = None,
        texts: InputDialogTexts = InputDialogTexts(),
        width: int = 360,
    ) -> None:
        super().__init__(master)
        self._result: Optional[str] = None
        self._max_length = max_length
        self._variable = StringVar(master=self, value=initial_value[:max_length] if max_length else initial_value)
        theme, fonts = style.theme, style.fonts

        self.configure(fg_color=theme.background)
        self.title(title)
        self.transient(master)
        self.resizable(False, False)
        self.protocol("WM_DELETE_WINDOW", self._cancel)
        self.bind("<Escape>", self._cancel)
        self.bind("<Return>", self._confirm)
        self.grid_columnconfigure(0, weight=1)

        CTkLabel(
            self,
            text=prompt,
            width=width,
            anchor="w",
            justify="left",
            fg_color="transparent",
            text_color=theme.text_secondary,
            font=fonts.label,
            wraplength=width,
        ).grid(row=0, column=0, padx=24, pady=(20, 10), sticky="ew")

        self._entry = CTkEntry(
            self,
            textvariable=self._variable,
            width=width,
            height=32,
            font=fonts.body,
            text_color=theme.text,
            fg_color=theme.surface,
            border_width=1,
            border_color=theme.border,
            corner_radius=theme.corner_radius,
        )
        self._entry.grid(row=1, column=0, padx=24, sticky="ew")
        if max_length: self._variable.trace_add("write", self._limit_length)

        button_row = CTkFrame(self, fg_color="transparent")
        button_row.grid(row=2, column=0, padx=24, pady=20, sticky="e")
        cancel_button = CTkButton(
            button_row,
            text=texts.cancel,
            width=96,
            font=fonts.caption,
            border_width=1,
            corner_radius=theme.corner_radius,
            fg_color=theme.button,
            hover_color=theme.button_hover,
            text_color=theme.text,
            border_color=theme.border,
            command=self._cancel,
        )
        cancel_button.pack(side="left", padx=(0, 8))
        HoverFade(cancel_button, theme.button, theme.button_hover)
        ok_button = CTkButton(
            button_row,
            text=texts.ok,
            width=96,
            font=fonts.caption,
            border_width=0,
            corner_radius=theme.corner_radius,
            fg_color=theme.accent,
            hover_color=theme.accent_hover,
            text_color=theme.accent_text,
            command=self._confirm,
        )
        ok_button.pack(side="left")
        HoverFade(ok_button, theme.accent, theme.accent_hover)

        _center_on_parent(self)
        self.lift()
        self.grab_set()
        self.after(10, self._entry.focus_set)

    def _limit_length(self, *_args) -> None:
        text = self._variable.get()
        if len(text) > self._max_length: self._variable.set(text[:self._max_length])

    def _confirm(self, _event=None) -> None:
        self._result = self._variable.get()
        self._close()

    def _cancel(self, _event=None) -> None:
        self._result = None
        self._close()

    def _close(self) -> None:
        self.grab_release()
        self.destroy()

    def get_input(self) -> Optional[str]:
        self.master.wait_window(self)
        return self._result
