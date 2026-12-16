# commonUI

Reusable Fluent-style CustomTkinter components shared by the apps. Nothing here knows about a
specific application: each app builds its own window from these pieces and passes in its
state, texts and callbacks. Nothing visible is hard-coded: colours, fonts, spacing, texts and
animation timing all come from a theme or from an options object.

| Module | Purpose |
| --- | --- |
| `theme` | `Theme` (every colour, size and font family), `Style` (theme + fonts), accent derivation |
| `animation` | Easing curves, colour blending and `resolve_color` for single-colour widgets such as canvases |
| `runtime` | CustomTkinter initialisation, window creation and app zoom |
| `controls` | `Controls`: option menu, text box, text area, slider with text box, toggle/action/link buttons and card headings |
| `fluent_option_menu` | `FluentOptionMenu`: drop-down with animated popup, keyboard support, separators and section headers |
| `settings` | `SettingsPage` / `SettingsRow` / `SettingsCard`: headings and rows of settings cards with menus, text boxes or sliders |
| `sliding_tabs` | `SlidingTabs`: tab bar whose pages slide with the underline |
| `busy_overlay` | `BusyOverlay`: full-window message shown while a blocking task runs |
| `theme_toggle` | `ThemeToggleButton`: sun/moon icon button that switches light/dark and reports the new mode; `create_theme_icon` draws the glyphs (no font or image files needed) |
| `dialogs` | `MessageBox` / `MessageBoxTexts`: modal message/help dialog; `InputDialog` / `InputDialogTexts`: modal text input |
| `info_dialog` | `InfoDialog`: WinUI-style content dialog with a native translucent backdrop and rounded card window; filled with `InfoContent` / `InfoSection` / `InfoItem` |
| `file_widget` | `FileWidget` and `FileWidgetOptions`: animated file cards with rounded thumbnails, a thin progress bar and Input › AI › Output steps, fed by a `FileCardProvider` (status note and result preview optional) |
| `empty_state` | `EmptyState`: centered card with a title, groups of tag chips (`EmptyStateGroup`) and a primary action, shown while a list is empty |
| `image_compare` | `ImageCompareView`: before/after viewer with draggable divider, zoom and pan (`ImageCompareTexts`, `ImageCompareOptions`) |
| `tool_window` | `ToolWindow`: ready-made two-pane window (files left, tabs with settings right, output path, message, start/stop buttons, app zoom, theme toggle, links). The app subclasses it and supplies `create_file_cards`, `is_busy`, `empty_state_groups`, `output_path_help`, `place_main_settings` and `place_advanced_settings` (optional `refresh_after_zoom`) |
| `tool_contracts` | Dataclasses the window reads: `ToolWindowContext` (state, actions, options, icons, texts, theme, sizes), `ToolWindowActions`, `ToolWindowOptions`, `ToolWindowIcons`, `ToolWindowTexts`, `ToolWindowState`. Apps extend them with `@dataclass(frozen=True, kw_only=True)` subclasses |
| `tool_icons` | `load_tool_icons(asset_directory, ToolIconFiles(...))`: loads the shell icons (GitHub tinted per mode); file names are configurable |

## Configuring the look

Everything visual lives in `Theme`. Colours are `(light, dark)` pairs; build a variant with
`dataclasses.replace`, and change the accent in one go with `with_accent` (it derives hover,
pressed and text colours that keep a 4.5:1 contrast):

```python
import dataclasses
from commonUI import FontSizes, Style, Theme, create_window, initialize_customtkinter

initialize_customtkinter(appearance_mode="Dark")
window = create_window()

theme = dataclasses.replace(
    Theme().with_accent("#E81123"),          # or Theme.from_system() for the Windows accent
    background=("#FFFFFF", "#000000"),
    corner_radius=14,
    font_family="Arial",
    font_sizes=FontSizes(caption=10, body=11, label=12, subtitle=13, symbol=16, title=20),
)
style = Style.create(theme)                  # needs the Tk root, because it creates the fonts
```

Components receive the `style` (directly, or through `Controls(style)`), so a different theme
never needs a change in the components.

## Configuring behaviour and texts

- `Controls(style, separator, press_in_frames, press_out_frames, frame_interval_ms)`
- `FileWidgetOptions`: clean button text, remove symbol, thumbnail size, progress bar height, step separator, mouse-wheel scroll multiplier, frame counts and offsets
- `EmptyState(master, style, title, description, groups, action_text, command, icon=None, options=EmptyStateOptions(width, padding, tag sizes, button size))`
- `MessageBoxTexts`: OK / copy / copied / default prefix, plus `width` and `body_height` on `MessageBox`
- `InfoDialog(window, style, content, texts=InfoDialogTexts(close), options=InfoDialogOptions(...))`: `content` is an `InfoContent(title, summary, sections, note_title, note, note_tone, copy_text)`; a section has an optional heading and text plus `InfoItem(term, description, tone)` rows. Descriptive text starts a new line after each period followed by a space. `note_tone` (`info`, `warning`, `error`) styles the note like a WinUI InfoBar, and a non-empty `copy_text` adds a copy button (`InfoDialogTexts.copy` / `copied`). The card fits its content and only scrolls when it does not fit. Width, margins, backdrop darkness and slide animation are options; the backdrop uses native window transparency to avoid re-rendering a full-window image on every animation frame. It closes with its button, Esc, Enter or a click outside, and `is_open` tells whether it is showing
- `InputDialogTexts`: OK / cancel, plus `initial_value`, `max_length` and `width` on `InputDialog`
- `ImageCompareTexts` (Clear, tags, hints, zoom/resolution formats) and `ImageCompareOptions` (zoom limits, header/footer heights, overlay colours)
- `SlidingTabs(..., tab_width, duration_ms, interval_ms)`, `BusyOverlay(..., start_delay_ms, hold_after_ms)`: the overlay waits `start_delay_ms` before the task and stays `hold_after_ms` after it
- `ThemeToggleButton(master, style, on_change=None, size=32, icon_size=18, bg_color=None)`: calls `set_appearance_mode` itself, then `on_change("Light" | "Dark")` so the app can save the choice; start the app with `initialize_customtkinter(saved_mode)`. Icons that must follow the mode should be `CTkImage(light_image, dark_image)`
- `FluentOptionMenu(..., separator, headers, animation_frames, animation_interval_ms, animation_offset)`: values listed in `headers` are shown as non-selectable section titles
- `initialize_customtkinter(appearance_mode, color_theme)`

`FileWidget` renders whatever the app describes: implement `describe(path)` (title, subtitle,
PIL thumbnail) and `status(path)` (progress badge, pipeline rows, optional `note` with a
`note_tone` and an optional `result_thumbnail`) and pass the provider in.
The package has no OpenCV or NumPy dependency.

QualityScaler's own window, texts (`UITexts`), help texts and file-card provider live in
`QualityScaler\QualityScaler.py` (UI contracts, help texts, file cards and the `ToolWindow`
subclass), and FluidFrames follows the same layout in `FluidFrames\FluidFrames.py`; FluxScaler
keeps its own in `FluxScaler\app_ui`. Use them as the model for porting another app.

## Threading

Tk is not thread-safe. Call every component only from the UI thread; from a worker thread
schedule the call with `window.after(0, callback)`.

## Development

Install the package from this directory with `python -m pip install -e .`.
QualityScaler also resolves the sibling project automatically when the two
directories are next to each other:

```text
Dev\
  QualityScaler\
  commonUI\
    commonUI\
```

The QualityScaler PyInstaller commands include this project as an import path
so the package is bundled with the application.
