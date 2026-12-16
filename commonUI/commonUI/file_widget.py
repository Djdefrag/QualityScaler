"""File list made of animated cards, driven by an application-provided description of each file."""

from collections import deque
from dataclasses import (
    dataclass,
    field,
)
from time import monotonic as time_monotonic
from typing import (
    Callable,
    Literal,
    Optional,
    Protocol,
    Sequence,
)

from customtkinter import (
    CTkButton,
    CTkFrame,
    CTkImage,
    CTkLabel,
    CTkProgressBar,
    CTkScrollableFrame,
)
from PIL.Image import (
    Image,
    new as pil_image_new,
)
from PIL.ImageDraw import Draw as pil_ImageDraw_Draw

from .animation import (
    HoverFade,
    animation_progress,
    ease_in_out_cubic,
    ease_out_cubic,
    lerp_hex,
)
from .theme import Style


@dataclass(frozen=True)
class FileCardInfo:
    """Static content of a card, read once when the card is created."""

    title: str
    subtitle: str = ""
    thumbnail: Optional[Image] = None  # None shows the placeholder icon


@dataclass(frozen=True)
class PipelineRow:
    label: str
    detail: str
    value: str
    highlighted: bool = False


NoteTone = Literal["muted", "success", "warning", "danger"]


@dataclass(frozen=True)
class FileCardStatus:
    """Dynamic content of a card, read again on every `refresh()`."""

    progress_percent: Optional[int] = None  # None hides the progress badge
    progress_label: str = "Completed"
    pipeline: Sequence[PipelineRow] = ()
    note: str = ""                          # short state line, e.g. "Waiting" or "Error"
    note_tone: NoteTone = "muted"
    result_thumbnail: Optional[Image] = None  # shown next to the file thumbnail, e.g. the processed image


class FileCardProvider(Protocol):
    def describe(self, file_path: str) -> FileCardInfo: ...

    def status(self, file_path: str) -> FileCardStatus: ...


@dataclass(frozen=True)
class FileWidgetOptions:
    """Texts, sizes and animation timing of the file list."""

    clean_text: str = "Clean"
    remove_symbol: str = "×"
    thumbnail_size: int = 60
    progress_height: int = 6
    step_separator: str = "›"
    frame_interval_ms: int = 16
    entry_frames: int = 12
    entry_offset: int = 8
    removal_frames: int = 18
    progress_duration_ms: int = 900
    glow_duration_ms: int = 1200
    mousewheel_scroll_multiplier: int = 2


@dataclass(eq=False)
class _Card:
    file_path: str
    container: CTkFrame  # fixed-height slot in the list grid
    surface: CTkFrame    # visible card, moved inside the container while animating
    content: CTkFrame
    status_row: int
    thumbnails: Optional[CTkFrame] = None
    status_section: Optional[CTkFrame] = None
    result_label: Optional[CTkLabel] = None
    result_source: Optional[Image] = None
    progress_percent: Optional[int] = None
    status: Optional[FileCardStatus] = None
    pipeline_labels: list[tuple[CTkLabel, CTkLabel]] = field(default_factory=list)
    height: int = 1


class FileWidget(CTkScrollableFrame):
    """Scrollable list of file cards that enter and leave one at a time; `on_empty` runs once it is empty."""

    def __init__(
        self,
        master,
        file_paths: Sequence[str],
        provider: FileCardProvider,
        style: Style,
        clear_icon: Optional[CTkImage],
        placeholder_icon: Optional[CTkImage],
        on_empty: Callable[[], None],
        is_busy: Callable[[], bool] = lambda: False,
        options: FileWidgetOptions = FileWidgetOptions(),
        **kwargs,
    ) -> None:
        super().__init__(master, **kwargs)
        self.grid_columnconfigure(0, weight=1)
        self.file_list = list(file_paths)
        self.provider = provider
        self.style = style
        self.clear_icon = clear_icon
        self.placeholder_icon = placeholder_icon
        self.on_empty = on_empty
        self.is_busy = is_busy
        self.options = options
        self._cards: list[_Card] = []
        self._entry_after_ids: dict[CTkFrame, str] = {}
        self._entry_queue: deque[_Card] = deque()
        self._active_entry: Optional[_Card] = None
        self._removal_after_id: Optional[str] = None
        self._removal_in_progress = False

        self._create_clean_button()
        for file_path in self.file_list:
            card = self._create_card(file_path)
            self._cards.append(card)
            card.container.grid_remove()
            if card.height > 1:
                self._entry_queue.append(card)
            else:
                card.container.grid()
        self._start_next_entry()

    def _mouse_wheel_all(self, event) -> None:
        for _ in range(max(1, self.options.mousewheel_scroll_multiplier)):
            super()._mouse_wheel_all(event)

    # Public API -------------------------------------------

    def get_file_list(self) -> list[str]:
        return list(self.file_list)

    def refresh(self) -> None:
        """Re-read the status of every card (progress badge and pipeline table)."""
        for card in self._cards:
            self._rebuild_status(card)

    def highlight_file(self, index: int) -> None:
        """Accent border on the card at `index` (0-based); the other cards are reset."""
        theme = self.style.theme
        for position, card in enumerate(self._cards):
            if card.surface.winfo_exists():
                card.surface.configure(border_color=theme.accent if position == index else theme.border)

    def clear_highlight(self) -> None:
        self.highlight_file(-1)

    # Card creation ----------------------------------------

    def _create_clean_button(self) -> None:
        theme = self.style.theme
        button = CTkButton(
            master=self,
            command=self._clear_with_animation,
            text=self.options.clean_text,
            image=self.clear_icon,
            width=90,
            height=28,
            font=self.style.fonts.caption,
            border_width=1,
            corner_radius=theme.corner_radius,
            fg_color=theme.button,
            hover_color=theme.button_hover,
            text_color=theme.text,
            border_color=theme.border,
        )
        button.grid(
            row=0,
            column=0,
            sticky="w",
            pady=(theme.card_padding + theme.card_gap // 2, 7),
            padx=(theme.card_padding, 0),
        )
        HoverFade(button, theme.button, theme.button_hover)

    def _create_card(self, file_path: str) -> _Card:
        theme, fonts = self.style.theme, self.style.fonts
        info = self.provider.describe(file_path)

        container = CTkFrame(self, fg_color="transparent", corner_radius=0, border_width=0)
        surface = CTkFrame(
            container,
            fg_color=theme.surface,
            corner_radius=theme.corner_radius,
            border_width=1,
            border_color=theme.border,
        )
        surface.grid_columnconfigure(1, weight=1)

        thumbnails = CTkFrame(surface, fg_color="transparent")
        thumbnails.grid(row=0, column=0, padx=(12, 14), pady=12, sticky="n")
        CTkLabel(thumbnails, text="", image=self._create_thumbnail(info.thumbnail)).pack(side="left")

        remove_button = CTkButton(
            surface,
            command=lambda: self._remove_file(file_path),
            text=self.options.remove_symbol,
            width=32,
            height=32,
            font=fonts.symbol,
            fg_color=theme.surface,
            hover_color=theme.danger_soft,
            border_width=0,
            text_color=theme.danger,
            corner_radius=theme.corner_radius // 2,
        )
        remove_button.grid(row=0, column=2, padx=(0, 8), pady=12, sticky="n")
        HoverFade(remove_button, theme.surface, theme.danger_soft)
        for widget in (remove_button, remove_button._text_label):
            widget.bind("<Enter>", lambda e: remove_button.configure(text_color=theme.danger_soft_text), add="+")
            widget.bind("<Leave>", lambda e: remove_button.configure(text_color=theme.danger), add="+")

        content = CTkFrame(surface, fg_color="transparent")
        content.grid(row=0, column=1, sticky="ew", padx=(0, 14), pady=11)
        content.grid_columnconfigure(0, weight=1)

        CTkLabel(content, text=info.title, font=fonts.subtitle, text_color=theme.text, anchor="w", justify="left").grid(row=0, column=0, sticky="ew")
        status_row = 1
        if info.subtitle:
            CTkLabel(content, text=info.subtitle, font=fonts.body, text_color=theme.text_muted, anchor="w").grid(row=1, column=0, sticky="ew", pady=(2, 0))
            status_row = 2

        card = _Card(file_path, container, surface, content, status_row, thumbnails)
        self._build_status(card, self.provider.status(file_path))

        container.grid_propagate(False)
        self._fit_container(card)
        surface.place(relx=0, rely=0, relwidth=1, y=-self.options.entry_offset)
        container.grid(
            row=len(self._cards) + 1,
            column=0,
            columnspan=3,
            padx=(theme.card_padding, theme.card_gap + theme.card_gap // 2),
            pady=(3, 9),
            sticky="ew",
        )
        return card

    def _create_thumbnail(self, image: Optional[Image]) -> Optional[CTkImage]:
        if image is None:
            return self.placeholder_icon
        box = self.options.thumbnail_size
        ratio = min(box / image.height, box / image.width)
        size = (max(1, int(image.width * ratio)), max(1, int(image.height * ratio)))
        # Keep twice the display size so the thumbnail stays sharp on high-DPI scaling.
        source = image.convert("RGBA")
        source.thumbnail((size[0] * 2, size[1] * 2))
        mask = pil_image_new("L", source.size, 0)
        pil_ImageDraw_Draw(mask).rounded_rectangle((0, 0, source.width - 1, source.height - 1), radius=self.style.theme.corner_radius * 2, fill=255)
        source.putalpha(mask)
        return CTkImage(source, size=size)

    def _fit_container(self, card: _Card) -> None:
        card.surface.update_idletasks()
        scale = card.surface._get_widget_scaling()
        card.height = max(1, round(card.surface.winfo_reqheight() / scale))
        card.container.configure(height=card.height)

    # Status section (progress badge + pipeline table) -----

    def _build_status(self, card: _Card, status: FileCardStatus) -> None:
        self._update_result_thumbnail(card, status.result_thumbnail)
        animate_progress = status.progress_percent != card.progress_percent
        card.progress_percent = status.progress_percent
        card.status = status
        card.pipeline_labels = []
        if status.progress_percent is None and not status.pipeline and not status.note:
            card.status_section = None
            return

        section = CTkFrame(card.content, fg_color="transparent")
        section.grid_columnconfigure(0, weight=1)
        section.grid(row=card.status_row, column=0, sticky="ew")
        card.status_section = section

        row = 0
        if status.note:
            theme = self.style.theme
            tone_colors = {"muted": theme.text_muted, "success": theme.success, "warning": theme.warning, "danger": theme.danger}
            CTkLabel(section, text=status.note, font=self.style.fonts.body, text_color=tone_colors[status.note_tone], anchor="w").grid(row=row, column=0, sticky="ew", pady=(6, 0))
            row += 1

        if status.progress_percent is not None:
            progress = self._create_progress_row(section, status.progress_label, status.progress_percent, animate_progress)
            progress.grid(row=row, column=0, sticky="ew", pady=(10, 0))
            row += 1

        if status.pipeline:
            self._create_pipeline_steps(section, status.pipeline, card.pipeline_labels).grid(row=row, column=0, sticky="w", pady=(10, 0))

    def _update_result_thumbnail(self, card: _Card, image: Optional[Image]) -> None:
        if image is card.result_source or card.thumbnails is None: return
        card.result_source = image
        if card.result_label is not None:
            card.result_label.destroy()
            card.result_label = None
        if image is not None:
            card.result_label = CTkLabel(card.thumbnails, text="", image=self._create_thumbnail(image))
            card.result_label.pack(side="left", padx=(8, 0))

    def _rebuild_status(self, card: _Card) -> None:
        status = self.provider.status(card.file_path)
        if self._can_update_pipeline_in_place(card, status):
            # Only pipeline texts changed: updating labels avoids destroying widgets and flashing the card.
            for labels, row in zip(card.pipeline_labels, status.pipeline):
                for label, text in zip(labels, (self._step_header(row), row.value)):
                    if label.cget("text") != text: label.configure(text=text)
            card.status = status
            return

        if card.status_section is not None:
            card.status_section.destroy()
        self._build_status(card, status)
        self._fit_container(card)

    def _can_update_pipeline_in_place(self, card: _Card, status: FileCardStatus) -> bool:
        previous = card.status
        if previous is None or len(card.pipeline_labels) != len(status.pipeline): return False
        if [row.highlighted for row in previous.pipeline] != [row.highlighted for row in status.pipeline]: return False
        return (
            previous.progress_percent == status.progress_percent
            and previous.progress_label == status.progress_label
            and previous.note == status.note
            and previous.note_tone == status.note_tone
            and previous.result_thumbnail is status.result_thumbnail
        )

    def _progress_color(self, percent: int):
        theme = self.style.theme
        if percent >= 100: return theme.success
        return theme.accent if percent > 0 else theme.text_muted

    def _create_progress_row(self, parent, label: str, percent: int, animate: bool) -> CTkFrame:
        theme, fonts = self.style.theme, self.style.fonts
        color = self._progress_color(percent)
        row = CTkFrame(parent, fg_color="transparent")
        row.grid_columnconfigure(1, weight=1)

        CTkLabel(row, text=label, font=fonts.body, text_color=color, anchor="w", height=1).grid(row=0, column=0, sticky="w")

        height = self.options.progress_height
        bar = CTkProgressBar(row, height=height, corner_radius=height // 2, fg_color=theme.border, progress_color=color)
        bar.set(percent / 100 if not animate else 0)
        bar.grid(row=0, column=1, padx=12, sticky="ew")

        percent_label = CTkLabel(row, text=f"{percent}%" if not animate else "0%", font=fonts.body, text_color=color, width=40, height=1, anchor="e")
        percent_label.grid(row=0, column=2, sticky="e")

        if animate:
            self._animate_progress_bar(bar, percent / 100, percent_label, percent)
        return row

    def _animate_progress_bar(self, bar, target: float, percent_label, percent: int, started_at: Optional[float] = None) -> None:
        # Ease-out fill with the percentage counting up.
        if not bar.winfo_exists(): return
        started_at = time_monotonic() if started_at is None else started_at
        progress = animation_progress(started_at, round(self.options.progress_duration_ms * (0.4 + 0.6 * target)))
        current = target * ease_out_cubic(progress)
        if percent_label.winfo_exists():
            percent_label.configure(text=f"{round(current * 100)}%")
        if progress >= 1:
            bar.set(target)
            if percent_label.winfo_exists():
                percent_label.configure(text=f"{percent}%")
            if percent >= 100: self._glow_bar(bar)
            return
        bar.set(current)
        bar.after(self.options.frame_interval_ms, lambda: self._animate_progress_bar(bar, target, percent_label, percent, started_at))

    def _glow_bar(self, bar, started_at: Optional[float] = None) -> None:
        # Two slow pulses when the bar reaches 100%, settling back on the base colour.
        theme = self.style.theme
        if not bar.winfo_exists(): return
        started_at = time_monotonic() if started_at is None else started_at
        progress = animation_progress(started_at, self.options.glow_duration_ms)
        if progress >= 1:
            bar.configure(progress_color=theme.success)
            return
        pulse = 1 - abs(2 * ((progress * 2) % 1) - 1)   # triangle wave, two cycles
        bar.configure(progress_color=lerp_hex(theme.success, theme.success_glow, pulse))
        bar.after(self.options.frame_interval_ms, lambda: self._glow_bar(bar, started_at))

    @staticmethod
    def _step_header(row: PipelineRow) -> str:
        return f"{row.label}  {row.detail}".strip()

    def _create_pipeline_steps(self, parent, rows: Sequence[PipelineRow], labels: list[tuple[CTkLabel, CTkLabel]]) -> CTkFrame:
        theme, fonts = self.style.theme, self.style.fonts
        steps = CTkFrame(parent, fg_color="transparent")
        column = 0
        for index, row in enumerate(rows):
            if index:
                CTkLabel(steps, text=self.options.step_separator, font=fonts.symbol, text_color=theme.text_muted, width=24, height=1).grid(row=0, column=column, padx=4)
                column += 1
            step = CTkFrame(
                steps,
                fg_color=theme.button,
                corner_radius=theme.corner_radius,
                border_width=1,
                border_color=theme.accent if row.highlighted else theme.border,
            )
            step.grid(row=0, column=column)
            header = CTkLabel(step, text=self._step_header(row), font=fonts.caption, text_color=theme.accent if row.highlighted else theme.text_muted, anchor="w", height=1)
            value = CTkLabel(step, text=row.value, font=fonts.body, text_color=theme.accent if row.highlighted else theme.text, anchor="w", height=1)
            header.grid(row=0, column=0, padx=10, pady=(6, 0), sticky="w")
            value.grid(row=1, column=0, padx=10, pady=(0, 6), sticky="w")
            labels.append((header, value))
            column += 1
        return steps

    # Entry animation (one card at a time, sliding down) ---

    def _start_next_entry(self) -> None:
        if not self.winfo_exists() or self._active_entry is not None or self._removal_in_progress:
            return

        while self._entry_queue:
            card = self._entry_queue.popleft()
            if not card.container.winfo_exists():
                continue
            card.container.grid()
            card.surface.place(relx=0, rely=0, relwidth=1, y=-self.options.entry_offset)
            self._active_entry = card
            self._entry_after_ids[card.container] = card.container.after_idle(lambda entry=card: self._animate_entry(entry))
            return

    def _animate_entry(self, card: _Card, started_at: Optional[float] = None) -> None:
        self._entry_after_ids.pop(card.container, None)
        if not self.winfo_exists():
            self._active_entry = None
            return
        if not card.container.winfo_exists():
            self._active_entry = None
            self._start_next_entry()
            return

        frames, offset = self.options.entry_frames, self.options.entry_offset
        started_at = time_monotonic() if started_at is None else started_at
        progress = animation_progress(started_at, (frames - 1) * self.options.frame_interval_ms)
        y = round(-offset * (1 - ease_out_cubic(progress)))
        card.surface.place(relx=0, rely=0, relwidth=1, y=y)
        if progress >= 1:
            card.surface.place(relx=0, rely=0, relwidth=1, y=0)
            self._active_entry = None
            self._start_next_entry()
            return

        self._entry_after_ids[card.container] = card.container.after(
            self.options.frame_interval_ms, lambda: self._animate_entry(card, started_at)
        )

    # Removal animation (cards slide out to the left) ------

    def _remove_file(self, file_path: str) -> None:
        if self.is_busy() or self._removal_in_progress or file_path not in self.file_list: return
        card = next((card for card in self._cards if card.file_path == file_path), None)
        if card is None: return

        self.file_list.remove(file_path)
        if card in self._entry_queue:
            self._entry_queue.remove(card)
            self._finish_removal(card)
            return

        after_id = self._entry_after_ids.pop(card.container, None)
        if after_id is not None:
            card.container.after_cancel(after_id)
        if self._active_entry is card:
            self._active_entry = None

        slide = self._slide_geometry(card)
        if slide is None:
            self._finish_removal(card)
            return

        self._removal_in_progress = True
        self._animate_removal(card, *slide, on_complete=lambda: self._finish_removal(card))

    def _clear_with_animation(self) -> None:
        if self.is_busy(): return
        if self._removal_in_progress:
            self._close()
            return

        self._cancel_animations()
        slides: deque[tuple[_Card, int, int, int]] = deque()
        for card in reversed(self._cards):
            slide = self._slide_geometry(card)
            if slide is not None:
                slides.append((card, *slide))

        self.file_list.clear()
        if not slides:
            self._close()
            return

        self._removal_in_progress = True
        self._animate_next_removal(slides)

    def _slide_geometry(self, card: _Card) -> Optional[tuple[int, int, int]]:
        """(start_x, target_x, y) of a visible card, or None when there is nothing to animate."""
        if not card.container.winfo_exists() or not card.container.winfo_ismapped(): return None
        scale = card.surface._get_widget_scaling()
        width = round(card.surface.winfo_width() / scale)
        if width <= 1 or round(card.container.winfo_height() / scale) <= 1: return None
        place_info = card.surface.place_info()
        start_x = round(int(place_info.get("x", 0)) / scale)
        return start_x, start_x - width, round(int(place_info.get("y", 0)) / scale)

    def _animate_next_removal(self, slides: deque[tuple[_Card, int, int, int]]) -> None:
        if not self.winfo_exists():
            self._removal_in_progress = False
            return

        while slides:
            card, start_x, target_x, y = slides.popleft()
            if card.container.winfo_exists():
                self._animate_removal(card, start_x, target_x, y, lambda: self._animate_next_removal(slides))
                return

        self._close()

    def _animate_removal(
        self,
        card: _Card,
        start_x: int,
        target_x: int,
        y: int,
        on_complete: Callable[[], None],
        started_at: Optional[float] = None,
    ) -> None:
        self._removal_after_id = None
        if not self.winfo_exists():
            self._removal_in_progress = False
            return
        if not card.container.winfo_exists():
            on_complete()
            return

        started_at = time_monotonic() if started_at is None else started_at
        progress = animation_progress(
            started_at,
            (self.options.removal_frames - 1) * self.options.frame_interval_ms,
        )
        x = round(start_x + (target_x - start_x) * ease_in_out_cubic(progress))
        card.surface.place(relx=0, rely=0, relwidth=1, x=x, y=y)
        if progress >= 1:
            on_complete()
            return

        self._removal_after_id = self.after(
            self.options.frame_interval_ms,
            lambda: self._animate_removal(card, start_x, target_x, y, on_complete, started_at),
        )

    def _finish_removal(self, card: _Card) -> None:
        if card.container.winfo_exists():
            card.container.destroy()
        if card in self._cards:
            self._cards.remove(card)
        if not self.file_list:
            self._close()
            return

        queued = set(self._entry_queue)
        for row, remaining in enumerate(self._cards, start=1):
            remaining.container.grid_configure(row=row)
            if remaining in queued:
                remaining.container.grid_remove()
        self._removal_in_progress = False
        self._start_next_entry()

    def _cancel_animations(self) -> None:
        for container, after_id in self._entry_after_ids.items():
            if container.winfo_exists():
                container.after_cancel(after_id)
        self._entry_after_ids.clear()
        self._entry_queue.clear()
        self._active_entry = None
        if self._removal_after_id is not None:
            self.after_cancel(self._removal_after_id)
            self._removal_after_id = None
        self._removal_in_progress = False

    def _close(self) -> None:
        self._cancel_animations()
        self.file_list.clear()
        self.destroy()
        self.on_empty()

    def destroy(self) -> None:
        self._cancel_animations()
        super().destroy()
