"""Before/after image viewer with a draggable divider, zoom and pan."""

from dataclasses import dataclass
from math import log2
from os.path import basename
from typing import (
    Callable,
    Optional,
)

from customtkinter import (
    CTkCanvas,
    CTkFrame,
)
from PIL.Image import (
    Image,
    Resampling,
    open as open_image,
)
from PIL.ImageTk import PhotoImage

from .animation import resolve_color
from .controls import Controls


@dataclass(frozen=True)
class ImageCompareTexts:
    clear: str = "Clear"
    original_tag: str = "Original"
    result_tag: str = "Result"
    waiting_hint: str = "Result will appear here"
    ready_hint: str = "Scroll to zoom  ·  drag to pan  ·  double-click for 100%"
    zoom: str = "Zoom {percent}%"
    resolution: str = "{width} × {height} px"
    resolution_arrow: str = "   →   "
    divider_symbol: str = "↔"


@dataclass(frozen=True)
class ImageCompareOptions:
    max_view_scale: float = 8          # screen pixels per image pixel at the maximum zoom
    max_reduce_level: int = 5          # zoomed out views resize from copies reduced by up to 2^level
    zoom_step: float = 1.25
    title_max_length: int = 45
    header_height: int = 62
    footer_height: int = 30
    tag_text_color: str = "#FFFFFF"
    tag_background: str = "#000000"
    divider_color: str = "#FFFFFF"


def _shorten(text: str, max_length: int) -> str:
    if len(text) <= max_length: return text
    keep = max_length - 3
    return f"{text[:keep // 2]}...{text[-(keep - keep // 2):]}"


class ImageCompareView(CTkFrame):
    """Shows an image and, once set, a result to compare with it; `on_clear` runs after the Clear button removes the view."""

    def __init__(
        self,
        master,
        image_path: str,
        controls: Controls,
        on_clear: Optional[Callable[[], None]] = None,
        is_busy: Callable[[], bool] = lambda: False,
        title: Optional[str] = None,
        texts: ImageCompareTexts = ImageCompareTexts(),
        options: ImageCompareOptions = ImageCompareOptions(),
        **kwargs,
    ) -> None:
        style = controls.style
        with open_image(image_path) as image:
            image.load()
            self.original_image = image.convert("RGB")

        kwargs.setdefault("fg_color", style.theme.background)
        kwargs.setdefault("bg_color", style.theme.background)
        super().__init__(master, **kwargs)

        self.image_path = image_path
        self.result_image: Optional[Image] = None
        self.style = style
        self.texts = texts
        self.options = options
        self.on_clear = on_clear
        self.is_busy = is_busy
        self.title = title if title is not None else basename(image_path)

        self.split_ratio = 0.5
        self.zoom = 1.0                # 1.0 = the whole image fits the view
        self.view_x = 0.0              # top-left corner of the view, in image pixels
        self.view_y = 0.0
        self.photo = None
        self.view_cache = {}
        self.view_levels = {}          # pre-reduced copies of the images, used when zoomed out
        self.image_rect = (0, 0, 1, 1) # where the image is drawn on the canvas
        self.drag_mode = None          # "split" or "pan"
        self.drag_last = (0, 0)

        self.canvas = CTkCanvas(self, bg=resolve_color(style.theme.background), highlightthickness=0)
        self.canvas.place(relx=0.0, rely=0.0, relwidth=1.0, relheight=1.0)
        self.canvas.bind("<Configure>", lambda event: self._render())
        self.canvas.bind("<Enter>", lambda event: self.canvas.focus_set())
        self.canvas.bind("<Motion>", self._on_motion)
        self.canvas.bind("<MouseWheel>", self._on_wheel)
        self.canvas.bind("<Double-Button-1>", self._on_double_click)
        self.canvas.bind("<Button-1>", self._on_press)
        self.canvas.bind("<B1-Motion>", self._on_drag)
        for button in (2, 3):
            self.canvas.bind(f"<Button-{button}>", self._on_pan_press)
            self.canvas.bind(f"<B{button}-Motion>", self._on_drag)

        controls.action_button(self, command=self.clear, text=texts.clear, width=96, height=32, bg_color=style.theme.background).place(relx=1.0, x=-10, y=8, anchor="ne")

    # Public API -------------------------------------------

    def clear(self) -> None:
        if self.is_busy(): return
        self.destroy()
        if self.on_clear is not None: self.on_clear()

    def set_result_image(self, image: Optional[Image]) -> None:
        self.result_image = image.convert("RGB") if image is not None else None
        self.zoom = 1.0
        self.view_cache.clear()
        self.view_levels = {key: level for key, level in self.view_levels.items() if key[0] == "original"}
        self._render()

    # Rendering --------------------------------------------

    def _set_appearance_mode(self, mode_string: str) -> None:
        super()._set_appearance_mode(mode_string)
        if hasattr(self, "canvas"):
            self.canvas.configure(bg=resolve_color(self.style.theme.background))
            self._render()

    def _base_size(self) -> tuple:
        # The view works in result pixels once the result exists, so 100% zoom shows real result pixels
        image = self.result_image if self.result_image is not None else self.original_image
        return image.size

    def _layout(self) -> tuple:
        scaling = self._get_widget_scaling()
        top = int(self.options.header_height * scaling)
        width = max(1, self.canvas.winfo_width())
        height = max(1, self.canvas.winfo_height() - top - int(self.options.footer_height * scaling))
        base_width, base_height = self._base_size()
        return width, height, top, base_width, base_height, min(width / base_width, height / base_height)

    def _render_view(self, name: str, image: Image, box: tuple, out_size: tuple, effective_scale: float) -> Image:
        params = (box, out_size)
        cached = self.view_cache.get(name)
        if cached is None or cached[0] != params:
            source = image
            if effective_scale < 1:
                # Zoomed out: resize from a cached copy already reduced by 2^level, so huge images stay fast
                level = min(int(log2(1 / effective_scale)), self.options.max_reduce_level)
                if level > 0:
                    level_key = (name, level)
                    if level_key not in self.view_levels:
                        self.view_levels[level_key] = image.reduce(2 ** level)
                    source = self.view_levels[level_key]
                    box = (box[0] * source.width / image.width, box[1] * source.height / image.height,
                           box[2] * source.width / image.width, box[3] * source.height / image.height)
                    effective_scale *= image.width / source.width

            if effective_scale < 1: resample = Resampling.LANCZOS
            elif effective_scale < 4: resample = Resampling.BICUBIC
            else: resample = Resampling.NEAREST  # show real pixels
            cached = (params, source.resize(out_size, resample, box=box))
            self.view_cache[name] = cached
        return cached[1]

    def _draw_tag(self, x: int, y: int, text: str, anchor: str) -> None:
        # Canvas items are not scaled by CustomTkinter, so fonts and paddings are scaled by hand
        scaling = self._get_widget_scaling()
        font = self.style.fonts.caption.create_scaled_tuple(scaling)
        item = self.canvas.create_text(x, y, text=text, anchor=anchor, fill=self.options.tag_text_color, font=font)
        x1, y1, x2, y2 = self.canvas.bbox(item)
        padding_x, padding_y = int(6 * scaling), int(3 * scaling)
        background = self.canvas.create_rectangle(x1 - padding_x, y1 - padding_y, x2 + padding_x, y2 + padding_y, fill=self.options.tag_background, outline="")
        self.canvas.tag_lower(background, item)

    def _render(self) -> None:
        canvas = self.canvas
        canvas.delete("all")
        theme, fonts, texts = self.style.theme, self.style.fonts, self.texts

        scaling = self._get_widget_scaling()
        view_width, view_height, top, base_width, base_height, fit_scale = self._layout()
        scale = fit_scale * self.zoom

        # Keep the view inside the image, or centered when the image is smaller than the view
        visible_width, visible_height = view_width / scale, view_height / scale
        self.view_x = (base_width - visible_width) / 2 if base_width <= visible_width else min(max(self.view_x, 0), base_width - visible_width)
        self.view_y = (base_height - visible_height) / 2 if base_height <= visible_height else min(max(self.view_y, 0), base_height - visible_height)

        left, right = max(self.view_x, 0), min(self.view_x + visible_width, base_width)
        upper, lower = max(self.view_y, 0), min(self.view_y + visible_height, base_height)
        out_size = (max(1, round((right - left) * scale)), max(1, round((lower - upper) * scale)))
        x0 = round((left - self.view_x) * scale)
        y0 = top + round((upper - self.view_y) * scale)
        width, height = out_size
        self.image_rect = (x0, y0, width, height)

        def get_view(name: str, image: Image) -> Image:
            ratio_x, ratio_y = image.width / base_width, image.height / base_height
            box = tuple(round(value, 2) for value in (left * ratio_x, upper * ratio_y, right * ratio_x, lower * ratio_y))
            return self._render_view(name, image, box, out_size, scale / ratio_x)

        frame = get_view("original", self.original_image)
        if self.result_image is not None:
            split_x = int(width * self.split_ratio)
            frame = frame.copy()
            frame.paste(get_view("result", self.result_image).crop((split_x, 0, width, height)), (split_x, 0))

        self.photo = PhotoImage(frame)
        canvas.create_image(x0, y0, anchor="nw", image=self.photo)

        resolution_text = texts.resolution.format(width=self.original_image.width, height=self.original_image.height)
        if self.result_image is not None:
            resolution_text += texts.resolution_arrow + texts.resolution.format(width=self.result_image.width, height=self.result_image.height)

        def scaled(font): return font.create_scaled_tuple(scaling)

        canvas.create_text(int(12 * scaling), int(8 * scaling), anchor="nw", fill=resolve_color(theme.text), font=scaled(fonts.subtitle),
                           text=_shorten(self.title, self.options.title_max_length))
        canvas.create_text(int(12 * scaling), int(32 * scaling), anchor="nw", fill=resolve_color(theme.accent), font=scaled(fonts.label), text=resolution_text)

        bottom_y = canvas.winfo_height() - int(8 * scaling)
        canvas.create_text(int(12 * scaling), bottom_y, anchor="sw", fill=resolve_color(theme.text_secondary), font=scaled(fonts.label),
                           text=texts.zoom.format(percent=round(scale * 100)))
        hint = texts.waiting_hint if self.result_image is None else texts.ready_hint
        canvas.create_text(view_width - int(12 * scaling), bottom_y, anchor="se", fill=resolve_color(theme.text_muted), font=scaled(fonts.label), text=hint)

        if self.result_image is None: return

        line_x = x0 + int(width * self.split_ratio)
        center_y = y0 + height // 2
        radius = int(14 * scaling)
        divider = self.options.divider_color
        canvas.create_line(line_x, y0, line_x, y0 + height, fill=divider, width=int(2 * scaling))
        canvas.create_oval(line_x - radius, center_y - radius, line_x + radius, center_y + radius, fill=resolve_color(theme.accent), outline=divider, width=int(2 * scaling))
        canvas.create_text(line_x, center_y, text=texts.divider_symbol, fill=resolve_color(theme.accent_text), font=scaled(fonts.body))
        self._draw_tag(x0 + int(8 * scaling), y0 + int(8 * scaling), texts.original_tag, "nw")
        self._draw_tag(x0 + width - int(8 * scaling), y0 + int(8 * scaling), texts.result_tag, "ne")

    # Mouse interaction ------------------------------------

    def _is_near_divider(self, x: int) -> bool:
        if self.result_image is None: return False
        image_x, _, image_width, _ = self.image_rect
        return abs(x - (image_x + image_width * self.split_ratio)) <= 24 * self._get_widget_scaling()

    def _move_split(self, x: int) -> None:
        image_x, _, image_width, _ = self.image_rect
        self.split_ratio = min(1.0, max(0.0, (x - image_x) / image_width))
        self._render()

    def _zoom_at(self, x: int, y: int, new_zoom: float) -> None:
        _, _, top, _, _, fit_scale = self._layout()
        max_zoom = max(1.0, self.options.max_view_scale / fit_scale)
        new_zoom = min(max(new_zoom, 1.0), max_zoom)
        if new_zoom == self.zoom: return

        # Keep the image point under the cursor where it is
        old_scale = fit_scale * self.zoom
        point_x = self.view_x + x / old_scale
        point_y = self.view_y + (y - top) / old_scale
        self.zoom = new_zoom
        new_scale = fit_scale * new_zoom
        self.view_x = point_x - x / new_scale
        self.view_y = point_y - (y - top) / new_scale
        self._render()

    def _on_wheel(self, event) -> None:
        self._zoom_at(event.x, event.y, self.zoom * self.options.zoom_step ** (event.delta / 120))

    def _on_double_click(self, event) -> None:
        fit_scale = self._layout()[5]
        self._zoom_at(event.x, event.y, 1.0 if self.zoom > 1.0 else 1 / fit_scale)

    def _on_motion(self, event) -> None:
        if self._is_near_divider(event.x): cursor = "sb_h_double_arrow"
        elif self.zoom > 1.0: cursor = "fleur"
        else: cursor = ""
        self.canvas.configure(cursor=cursor)

    def _on_press(self, event) -> None:
        if self.result_image is not None and (self.zoom <= 1.0 or self._is_near_divider(event.x)):
            self.drag_mode = "split"
            self._move_split(event.x)
        elif self.zoom > 1.0:
            self.drag_mode = "pan"
            self.drag_last = (event.x, event.y)
        else:
            self.drag_mode = None

    def _on_pan_press(self, event) -> None:
        self.drag_mode = "pan"
        self.drag_last = (event.x, event.y)

    def _on_drag(self, event) -> None:
        if self.drag_mode == "split":
            self._move_split(event.x)
        elif self.drag_mode == "pan":
            scale = self._layout()[5] * self.zoom
            self.view_x -= (event.x - self.drag_last[0]) / scale
            self.view_y -= (event.y - self.drag_last[1]) / scale
            self.drag_last = (event.x, event.y)
            self._render()
