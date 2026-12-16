from unittest import TestCase
from unittest.mock import Mock, call, patch

from commonUI.info_dialog import InfoDialog, InfoDialogOptions, _format_info_text


class InfoTextTests(TestCase):

    def test_starts_each_following_sentence_on_a_new_line(self) -> None:
        self.assertEqual(
            _format_info_text("First sentence. Second sentence."),
            "First sentence.\nSecond sentence.",
        )


class InfoDialogAnimationTests(TestCase):

    def create_dialog(self) -> InfoDialog:
        dialog = InfoDialog.__new__(InfoDialog)
        dialog._after_id = None
        dialog._key_bindings = []
        dialog._window = Mock()
        dialog._card = Mock()
        dialog._card.winfo_exists.return_value = True
        dialog._dialog_window = Mock()
        dialog._backdrop = Mock()
        dialog._dialog_geometry = (400, 300, 100, 100, 1.0)
        dialog._backdrop_progress = 1.0
        dialog._current_y = 0
        dialog._options = InfoDialogOptions()
        dialog._place_dialog = Mock()
        dialog._update_backdrop = Mock()
        dialog.is_open = True
        return dialog

    def test_close_animates_before_destroying_the_dialog(self) -> None:
        dialog = self.create_dialog()

        with patch("commonUI.info_dialog.animation_progress", side_effect=(0.5, 1.0)):
            dialog.close()
            dialog._card.destroy.assert_not_called()
            scheduled = dialog._window.after.call_args.args
            scheduled[1](*scheduled[2:])

        dialog._card.destroy.assert_called_once()
        dialog._dialog_window.destroy.assert_called_once()
        dialog._backdrop.destroy.assert_called_once()
        dialog._update_backdrop.assert_has_calls((call(0.875), call(0.0)))

    def test_replacing_a_dialog_closes_it_immediately(self) -> None:
        dialog = self.create_dialog()

        dialog.close(animate=False)

        dialog._window.after.assert_not_called()
        dialog._update_backdrop.assert_not_called()
        dialog._card.destroy.assert_called_once()
        dialog._dialog_window.destroy.assert_called_once()
        dialog._backdrop.destroy.assert_called_once()
