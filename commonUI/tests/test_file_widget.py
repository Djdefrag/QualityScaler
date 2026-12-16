from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

from customtkinter import CTkScrollableFrame

from commonUI.file_widget import FileWidget, FileWidgetOptions


class FileWidgetScrollTests(TestCase):

    def test_mouse_wheel_scrolls_by_the_configured_multiplier(self) -> None:
        widget = FileWidget.__new__(FileWidget)
        widget.options = FileWidgetOptions(mousewheel_scroll_multiplier=3)

        with patch.object(CTkScrollableFrame, "_mouse_wheel_all") as scroll:
            widget._mouse_wheel_all(SimpleNamespace())

        self.assertEqual(scroll.call_count, 3)

    def test_mouse_wheel_multiplier_never_disables_scrolling(self) -> None:
        widget = FileWidget.__new__(FileWidget)
        widget.options = FileWidgetOptions(mousewheel_scroll_multiplier=0)

        with patch.object(CTkScrollableFrame, "_mouse_wheel_all") as scroll:
            widget._mouse_wheel_all(SimpleNamespace())

        scroll.assert_called_once()
