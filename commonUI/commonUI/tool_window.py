"""Main window of a media tool: files on the left, settings on the right, output path and action button below."""

from abc import (
    ABC,
    abstractmethod,
)
from tkinter import DISABLED
from typing import (
    Callable,
    Optional,
    Sequence,
)
from webbrowser import open as open_browser

from customtkinter import (
    CTkFrame,
    CTkLabel,
)

from .busy_overlay import BusyOverlay
from .controls import Controls
from .empty_state import (
    EmptyState,
    EmptyStateGroup,
)
from .file_widget import (
    FileCardProvider,
    FileWidget,
    FileWidgetOptions,
)
from .info_dialog import (
    InfoContent,
    InfoDialog,
    InfoDialogTexts,
    InfoTone,
)
from .sliding_tabs import SlidingTabs
from .theme import Style
from .theme_toggle import ThemeToggleButton
from .tool_contracts import ToolWindowContext

# Window layout, as fractions of the window
ROW_HEADER = 0.05
ROW_ACTIONS = 0.95
SETTINGS_PANEL_RELWIDTH = 0.45
SETTINGS_CONTENT_LEFT_MARGIN = 0.0167
SETTINGS_CONTENT_RIGHT_MARGIN = 0.031
SETTINGS_CONTENT_RELWIDTH = SETTINGS_PANEL_RELWIDTH - SETTINGS_CONTENT_LEFT_MARGIN - SETTINGS_CONTENT_RIGHT_MARGIN
SETTINGS_CONTENT_RIGHT_RELX = SETTINGS_PANEL_RELWIDTH - SETTINGS_CONTENT_RIGHT_MARGIN
FILE_PANEL_RELWIDTH = 1.0 - SETTINGS_PANEL_RELWIDTH


class ToolWindow(ABC):
    """Builds the shell; a subclass supplies the file cards, the empty state and the settings pages."""

    settings_scrollbar_visible = False

    def __init__(self, context: ToolWindowContext) -> None:
        self.context = context
        self.texts = context.texts
        self.state = context.state
        self.window = context.state.window
        self.style = Style.create(context.theme)
        self.theme = self.style.theme
        self.fonts = self.style.fonts
        self.controls = Controls(self.style)
        self.zoom_overlay = BusyOverlay(self.window, self.style, self.texts.zoom_overlay, start_delay_ms=1000, hold_after_ms=2000)
        self._dialog: Optional[InfoDialog] = None

        width, height = context.window_size
        min_width, min_height = context.min_window_size
        self.window.protocol("WM_DELETE_WINDOW", self.context.actions.on_close)
        self.window.title(self.context.window_title)
        self.window.geometry(f"{width}x{height}")
        self.window.minsize(min_width, min_height)
        self.window.resizable(True, True)
        self.window.configure(fg_color=self.theme.background)
        if self.context.app_icon_path:
            self.window.iconbitmap(self.context.app_icon_path)

        self.place_load_file_section()

        self.place_app_name()
        self.place_app_zoom_and_links()

        settings_pages = self.settings_pages()
        self.tabs = self.create_settings_tabs(tuple(title for title, _place_page in settings_pages))
        self.tabs.viewport.place(relx=0.0, rely=0.135, relwidth=SETTINGS_PANEL_RELWIDTH, relheight=0.67)
        self.tabs.tab_bar.place(relx=SETTINGS_CONTENT_LEFT_MARGIN, rely=0.085, relwidth=SETTINGS_CONTENT_RELWIDTH)
        for index, (_title, place_page) in enumerate(settings_pages):
            place_page(self.tabs.pages[index])

        self.place_output_path_textbox()

        self.place_message_label()
        self.place_action_buttons()

    # Supplied by the application --------------------------------

    @abstractmethod
    def create_file_cards(self) -> FileCardProvider: ...

    @abstractmethod
    def is_busy(self) -> bool: ...

    @abstractmethod
    def empty_state_groups(self) -> Sequence[EmptyStateGroup]: ...

    @abstractmethod
    def output_path_help(self) -> InfoContent: ...

    @abstractmethod
    def place_main_settings(self, page) -> None: ...

    @abstractmethod
    def place_advanced_settings(self, page) -> None: ...

    def settings_pages(self) -> Sequence[tuple[str, Callable[[object], None]]]:
        return (
            (self.texts.main_tab, self.place_main_settings),
            (self.texts.advanced_tab, self.place_advanced_settings),
        )

    def create_settings_tabs(self, titles: Sequence[str]) -> SlidingTabs:
        return SlidingTabs(
            self.window,
            titles,
            self.controls,
            on_select=self.on_settings_tab_selected,
            settings_scrollbar_visible=self.settings_scrollbar_visible,
        )

    def on_settings_tab_selected(self, index: int) -> None:
        pass

    def refresh_after_zoom(self) -> None:
        # Called once the app zoom changed, for layouts that must be restored by hand.
        pass

    # Public actions -------------------------------------------

    def show_message(self, title: str, summary: str, message: str, tone: InfoTone = "error", copyable: bool = False) -> None:
        # Messages replace an open help dialog, so an error is never hidden behind it.
        message = message.strip()
        content = InfoContent(title, summary, note=message, note_tone=tone, copy_text=message if copyable else "")
        self._open_dialog(content)

    def show_help(self, content: InfoContent) -> None:
        if self._dialog is not None and self._dialog.is_open: return
        self._open_dialog(content)

    def _open_dialog(self, content: InfoContent) -> None:
        if self._dialog is not None: self._dialog.close(animate=False)
        texts = InfoDialogTexts(close=self.texts.close_dialog, copy=self.texts.copy_log, copied=self.texts.copied_log)
        self._dialog = InfoDialog(self.window, self.style, content, texts)

    def show_file_list(self, selected_file_list: list[str]) -> None:
        # A new selection replaces the previous list: the old widget would otherwise stay alive under the new one.
        previous_widget = self.state.file_widget
        if previous_widget is not None and previous_widget.winfo_exists(): previous_widget.destroy()

        def on_empty() -> None:
            self.state.file_widget = None
            self.state.selected_file_list = []

        file_widget = FileWidget(
            master=self.window,
            file_paths=selected_file_list,
            provider=self.create_file_cards(),
            style=self.style,
            clear_icon=self.context.icons.clear,
            placeholder_icon=self.context.icons.info,
            on_empty=on_empty,
            is_busy=self.is_busy,
            options=FileWidgetOptions(clean_text=self.texts.clean),
            fg_color=self.theme.background,
            bg_color=self.theme.background,
        )
        self.place_media_widget(file_widget)
        self.state.file_widget = file_widget

    def show_start_button(self) -> None:
        self._start_button.lift()

    def show_stop_button(self) -> None:
        self._stop_button.lift()

    # Header and file panel ------------------------------------

    def place_at(self, widget, relx: float, rely: float) -> None:
        widget.place(relx=relx, rely=rely, anchor="center")

    @property
    def media_panel_relwidth(self) -> float:
        return FILE_PANEL_RELWIDTH

    def place_media_widget(self, widget, relheight: float = 1.0, rely: float = 0.0) -> None:
        widget.place(
            relx=SETTINGS_PANEL_RELWIDTH,
            rely=rely,
            relwidth=FILE_PANEL_RELWIDTH,
            relheight=relheight,
        )

    def place_media_state(self, widget, rely: float = 0.46) -> None:
        self.place_at(widget, SETTINGS_PANEL_RELWIDTH + FILE_PANEL_RELWIDTH / 2, rely)

    def create_panel_background(self) -> CTkFrame:
        return CTkFrame(master=self.window, fg_color=self.theme.background, corner_radius=0, border_width=0)

    def place_load_file_section(self) -> None:
        background = self.create_panel_background()
        empty_state = EmptyState(
            self.window,
            self.style,
            title=self.texts.empty_title,
            description=self.texts.empty_description,
            groups=self.empty_state_groups(),
            action_text=self.texts.select_files,
            command=self.context.actions.open_files,
        )

        self.place_media_widget(background)
        self.place_media_state(empty_state)

    @staticmethod
    def format_name(extension: str) -> str:
        return extension.lstrip(".").upper()

    def place_app_name(self) -> None:
        theme = self.theme
        app_name_label = CTkLabel(
            master=self.window,
            text=self.context.app_name + " " + self.context.version,
            fg_color="transparent",
            bg_color=theme.background,
            text_color=theme.text,
            font=self.fonts.title,
            anchor="w",
        )
        app_name_label.place(relx=SETTINGS_CONTENT_LEFT_MARGIN, rely=ROW_HEADER, anchor="w")

    def place_app_zoom_and_links(self) -> None:
        theme = self.theme
        controls_frame = CTkFrame(
            self.window,
            fg_color="transparent",
            bg_color=theme.background,
            corner_radius=0,
            border_width=0,
        )
        controls_frame.grid_rowconfigure(0, weight=1)
        column = 0
        theme_button = ThemeToggleButton(controls_frame, self.style, on_change=self.context.actions.select_app_theme)
        theme_button.grid(row=0, column=column, padx=(0, theme.card_gap))
        column += 1
        zoom_label_width = max(50, self.fonts.label.measure(self.texts.zoom_label) + 8)
        label_app_zoom = CTkLabel(
            master=controls_frame,
            text=self.texts.zoom_label,
            width=zoom_label_width,
            height=22,
            fg_color="transparent",
            bg_color=theme.background,
            text_color=theme.text,
            font=self.fonts.label,
            anchor="w",
        )
        label_app_zoom.grid(row=0, column=column, padx=(0, theme.card_gap), sticky="w")
        column += 1
        zoom_option_menu = self.controls.option_menu(
            controls_frame,
            command=self.context.actions.select_app_zoom,
            values=self.context.options.app_zoom,
            default_value=self.state.preferences.app_zoom,
            width=88,
            bg_color=theme.background,
        )
        zoom_option_menu.grid(row=0, column=column, padx=(0, theme.card_gap))
        column += 1
        if self.context.telegram_url and self.context.icons.telegram is not None:
            self.controls.link_button(
                controls_frame,
                lambda: open_browser(self.context.telegram_url, new=1),
                self.context.icons.telegram,
            ).grid(row=0, column=column, padx=(0, theme.card_gap))
            column += 1
        if self.context.github_url and self.context.icons.github is not None:
            self.controls.link_button(
                controls_frame,
                lambda: open_browser(self.context.github_url, new=1),
                self.context.icons.github,
            ).grid(row=0, column=column)
        controls_frame.place(relx=SETTINGS_CONTENT_RIGHT_RELX, rely=ROW_HEADER, anchor="e")

        def apply_zoom(selected_option: str) -> None:
            self.context.actions.select_app_zoom(selected_option)
            self.tabs.refresh_layout()
            self.refresh_after_zoom()

        zoom_option_menu.configure(command=lambda selected_option: self.zoom_overlay.run(lambda: apply_zoom(selected_option)))

    # Settings pages -------------------------------------------

    def help_callback(self, content: InfoContent) -> Callable[[], None]:
        return lambda: self.show_help(content)

    # Footer ---------------------------------------------------

    def place_output_path_textbox(self) -> None:
        theme = self.theme
        card = CTkFrame(
            self.window,
            fg_color=theme.surface,
            bg_color=theme.background,
            height=64,
            corner_radius=theme.corner_radius,
            border_width=1,
            border_color=theme.border,
        )
        card.place(relx=SETTINGS_CONTENT_LEFT_MARGIN, relwidth=SETTINGS_CONTENT_RELWIDTH, rely=0.82)
        card.grid_propagate(False)
        card.grid_columnconfigure(1, weight=1)
        card.grid_rowconfigure(0, weight=1)
        output_path_heading = self.controls.help_heading(
            card,
            self.texts.output_path,
            self.help_callback(self.output_path_help()),
            width=100,
        )
        output_path_heading.grid_propagate(True)
        output_path_heading.grid(row=0, column=0, padx=(theme.card_padding, theme.card_gap), sticky="w")
        controls_frame = CTkFrame(card, fg_color="transparent")
        controls_frame.grid(row=0, column=1, padx=(theme.card_gap, theme.card_padding), sticky="ew")
        controls_frame.grid_columnconfigure(0, weight=1)
        self.controls.text_box(controls_frame, self.state.selected_output_path, width=250, state=DISABLED).grid(row=0, column=0, sticky="ew")
        self.controls.action_button(
            controls_frame,
            command=self.context.actions.choose_output_path,
            text=self.texts.select_output,
            width=72,
            height=32,
            bg_color=theme.surface,
        ).grid(row=0, column=1, padx=(theme.card_gap * 2, 0), sticky="e")

    def place_message_label(self) -> None:
        self._action_status_frame = CTkFrame(
            self.window,
            width=150 + 250 + self.theme.card_gap * 2,
            height=32,
            fg_color="transparent",
            bg_color=self.theme.background,
            corner_radius=0,
            border_width=0,
        )
        self._action_status_frame.grid_propagate(False)
        self._action_status_frame.place(relx=SETTINGS_PANEL_RELWIDTH / 2, rely=ROW_ACTIONS, anchor="center")
        self._message_label = CTkLabel(
            master=self._action_status_frame,
            textvariable=self.state.info_message,
            height=25,
            width=250,
            wraplength=250,
            font=self.fonts.caption,
            bg_color=self.theme.background,
            fg_color="transparent",
            text_color=self.theme.text_secondary,
            anchor="w",
        )
        self._message_label.grid(row=0, column=1, padx=(self.theme.card_gap * 2, 0), sticky="w")
        self.state.info_message.trace_add("write", self._refresh_message_color)

    def _refresh_message_color(self, *_args) -> None:
        if not self._message_label.winfo_exists(): return

        message = self.state.info_message.get().lower()
        if "error" in message: target = self.theme.danger
        elif "completed" in message: target = self.theme.success
        elif "stopped" in message: target = self.theme.warning
        else: target = self.theme.text_secondary
        self._message_label.configure(text_color=target)

    def place_action_buttons(self) -> None:
        # Both buttons share the same grid cell; the visible one is simply raised above the other.
        self._stop_button = self.controls.action_button(
            self._action_status_frame,
            command=self.context.actions.stop,
            text=self.texts.stop,
            icon=self.context.icons.stop,
            width=150,
            height=30,
            variant="danger",
        )
        self._start_button = self.controls.action_button(
            self._action_status_frame,
            command=self.context.actions.start,
            text=self.texts.start,
            icon=self.context.icons.start,
            width=150,
            height=30,
            variant="primary",
        )
        self._stop_button.grid(row=0, column=0, sticky="w")
        self._start_button.grid(row=0, column=0, sticky="w")
