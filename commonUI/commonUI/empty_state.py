"""WinUI-style empty state: a centered card with a title, groups of tag chips and a primary action."""

from dataclasses import dataclass
from typing import (
    Callable,
    Optional,
    Sequence,
)

from customtkinter import (
    CTkFrame,
    CTkImage,
    CTkLabel,
)

from .controls import Controls
from .theme import Style


@dataclass(frozen=True)
class EmptyStateGroup:
    """A labelled row of tags, e.g. the supported image formats."""

    label: str
    tags: Sequence[str]


@dataclass(frozen=True)
class EmptyStateOptions:
    """Sizes in logical pixels."""

    width: int = 460
    padding: int = 28
    tag_gap: int = 6
    tag_padding: int = 10
    tag_height: int = 24
    button_width: int = 180
    button_height: int = 36


class EmptyState(CTkFrame):
    """Card shown while there is nothing to list; `action_text` runs `command`."""

    def __init__(
        self,
        master,
        style: Style,
        title: str,
        description: str,
        groups: Sequence[EmptyStateGroup],
        action_text: str,
        command: Callable[[], None],
        icon: Optional[CTkImage] = None,
        options: EmptyStateOptions = EmptyStateOptions(),
        **kwargs,
    ) -> None:
        theme, fonts = style.theme, style.fonts
        super().__init__(
            master,
            fg_color=theme.surface,
            bg_color=kwargs.pop("bg_color", theme.background),
            corner_radius=theme.corner_radius,
            border_width=1,
            border_color=theme.border,
            width=options.width,
            **kwargs,
        )
        self._style = style
        self._layout = options
        self.grid_columnconfigure(0, weight=1)
        content_width = options.width - 2 * options.padding
        surface = theme.surface
        row = 0

        if icon is not None:
            CTkLabel(self, text="", image=icon, bg_color=surface).grid(row=row, column=0, pady=(options.padding, 0))
            row += 1

        top_padding = 14 if icon is not None else options.padding
        CTkLabel(self, text=title, font=fonts.title, text_color=theme.text, bg_color=surface, justify="center", width=content_width, wraplength=content_width).grid(row=row, column=0, padx=options.padding, pady=(top_padding, 0))
        row += 1
        CTkLabel(self, text=description, font=self._paragraph_font, text_color=theme.text_muted, bg_color=surface, justify="center", width=content_width, wraplength=content_width).grid(row=row, column=0, padx=options.padding, pady=(6, 0))
        row += 1

        for group in groups:
            CTkLabel(self, text=group.label, font=fonts.caption, text_color=theme.text_muted, bg_color=surface, height=1).grid(row=row, column=0, pady=(22, 8))
            self._create_tags(group.tags, content_width).grid(row=row + 1, column=0)
            row += 2

        self.action_button = Controls(style).action_button(
            self,
            command=command,
            text=action_text,
            width=options.button_width,
            height=options.button_height,
            variant="primary",
            bg_color=theme.surface,
        )
        self.action_button.grid(row=row, column=0, pady=(28, options.padding))

    @property
    def _paragraph_font(self):
        fonts = self._style.fonts
        return fonts.paragraph if fonts.paragraph is not None else fonts.body

    def _create_tags(self, tags: Sequence[str], width: int) -> CTkFrame:
        # Tags flow into centered rows that fit the card width.
        theme, fonts, options = self._style.theme, self._style.fonts, self._layout
        container = CTkFrame(self, fg_color="transparent", bg_color=theme.surface)
        rows: list[list[tuple[str, int]]] = [[]]
        used = 0
        for tag in tags:
            tag_width = int(fonts.caption.measure(tag)) + 2 * options.tag_padding
            if rows[-1] and used + tag_width + options.tag_gap > width:
                rows.append([])
                used = 0
            rows[-1].append((tag, tag_width))
            used += tag_width + options.tag_gap

        for index, row_tags in enumerate(rows):
            row_frame = CTkFrame(container, fg_color="transparent", bg_color=theme.surface)
            row_frame.grid(row=index, column=0, pady=(0 if index == 0 else options.tag_gap, 0))
            for tag, tag_width in row_tags:
                CTkLabel(
                    row_frame,
                    text=tag,
                    font=fonts.caption,
                    text_color=theme.text_secondary,
                    fg_color=theme.button,
                    bg_color=theme.surface,
                    corner_radius=theme.corner_radius // 2 + 1,
                    width=tag_width,
                    height=options.tag_height,
                ).pack(side="left", padx=options.tag_gap // 2)
        return container
