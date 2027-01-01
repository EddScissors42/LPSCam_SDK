"""
Offscreen tests for what LPSCam Preview shows without a camera: a full-window page with one button (Diagnostics), when it
comes and goes, and Diagnostics without the sidebar. No real camera: the probe and the backend are fakes.
"""
from __future__ import annotations

import os
import time
import unittest
from unittest import mock

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtCore import Qt  # noqa: E402
from PySide6.QtTest import QTest  # noqa: E402
from PySide6.QtWidgets import QAbstractButton, QComboBox  # noqa: E402

from tests.test_sdk_ui import _APP, _FakePS4Backend, _pump_events_until  # noqa: E402
from ui import main_window as mw  # noqa: E402
from ui.theme import PALETTE_LIGHT  # noqa: E402

GONE, BOOTING, READY = ({"state": s} for s in ("DISCONNECTED", "BOOTLOADER_UPLOADING", "READY"))


class TestNoCameraPage(unittest.TestCase):
    def setUp(self) -> None:
        self.hw = dict(GONE)
        self.now = time.monotonic()
        for patch in (
            mock.patch.object(mw.PS4UsbDevice, "probe_hardware_status", lambda: dict(self.hw)),
            mock.patch.object(mw.LPSCamSDKWindow, "_probe_status_async", lambda _win, use_cache=True: None),
        ):
            patch.start()
            self.addCleanup(patch.stop)

    def window(self, state: dict, page: str = "preview") -> mw.LPSCamSDKWindow:
        self.hw = dict(state)
        win = mw.LPSCamSDKWindow(
            initial_page=page, backend_factory=lambda **kw: _FakePS4Backend(**kw), diagnostics_probe=lambda: {"hardware": dict(self.hw)},
        )
        self.addCleanup(win.close)
        win.show()
        win.activateWindow()
        _APP.processEvents()
        return win

    def probe(self, win, state: dict, later_s: float = 1.2) -> None:
        self.hw = dict(state)
        self.now += later_s
        with mock.patch.object(mw.time, "monotonic", lambda: self.now):
            win._on_status_ready(dict(state), {})

    def shown(self, win) -> str:
        """What the person sees: "message", "components", "diagnostics" (no sidebar) or "settings"."""
        view = win.root_stack.currentWidget()
        if view is win.main_shell:
            alone = not win.sidebar_frame.isVisible()
            self.assertEqual(win.diagnostics_page.btn_back.isVisible(), alone)
            self.assertTrue(not alone or win._active_page == "diagnostics")
            return "diagnostics" if alone else "components"
        return "message" if view is win.no_camera_page else "settings"

    def test_opens_on_the_right_page_at_once(self):
        win = self.window(GONE)
        self.assertEqual(self.shown(win), "message")
        self.assertFalse(win.sidebar_frame.isVisible())
        self.assertEqual(self.shown(self.window(READY)), "components")
        self.assertEqual(self.shown(self.window({"state": "DRIVER_MISSING"})), "components")
        self.assertEqual(self.shown(self.window(GONE, page="diagnostics")), "diagnostics")

    def test_a_failing_probe_counts_as_no_camera(self):
        with mock.patch.object(mw.PS4UsbDevice, "probe_hardware_status", side_effect=OSError("no PnP")):
            win = mw.LPSCamSDKWindow(backend_factory=lambda **kw: _FakePS4Backend(**kw), diagnostics_probe=lambda: {})
        self.addCleanup(win.close)
        self.assertIs(win.root_stack.currentWidget(), win.no_camera_page)

    def test_diagnostics_is_the_only_control(self):
        page = self.window(GONE).no_camera_page
        controls = [w for kind in (QAbstractButton, QComboBox) for w in page.findChildren(kind)]
        self.assertEqual([w.text() for w in controls], ["Diagnostics"])
        self.assertIn("Not Connected", page.accessibleName())
        picture = page.grab().toImage()
        self.assertEqual(picture.pixelColor(5, 5).name().upper(), PALETTE_LIGHT["bg_window"], "the background of the whole app")

    def test_everything_fits_at_every_size(self):
        win = self.window(GONE)
        page, card = win.no_camera_page, win.no_camera_page.btn_diagnostics
        for size in ((880, 560), (960, 620), (1920, 1040), (880, 1400), (2560, 600)):
            win.resize(*size)
            _APP.processEvents()
            self.assertTrue(page.rect().contains(card.geometry()), size)
            self.assertGreater(page._top(), 0, size)

    def test_diagnostics_and_back(self):
        win = self.window(GONE, page="body")
        for go_back in (win.diagnostics_page.btn_back.click, lambda: QTest.keyClick(win.diagnostics_page, Qt.Key.Key_Escape)):
            QTest.keyClick(win.no_camera_page.btn_diagnostics, Qt.Key.Key_Return)
            self.assertEqual(self.shown(win), "diagnostics")
            self.assertTrue(_pump_events_until(lambda: bool(win.diagnostics_page.checks)))
            go_back()
            self.assertEqual(self.shown(win), "message")
        self.probe(win, READY)
        self.assertEqual((self.shown(win), win._active_page), ("components", "body"), "the page that was asked for")

    def test_escape_does_nothing_with_a_camera(self):
        win = self.window(READY, page="diagnostics")
        QTest.keyClick(win.diagnostics_page, Qt.Key.Key_Escape)
        self.assertEqual((self.shown(win), win._active_page), ("components", "diagnostics"))

    def test_plugging_in_opens_the_preview_without_going_back_and_forth(self):
        win = self.window(GONE)
        seen = []
        for state in (GONE, BOOTING, GONE, GONE, GONE, READY):  # it leaves the port for a moment once its firmware is loaded
            self.probe(win, state)
            seen.append(self.shown(win))
        self.assertEqual(seen, ["message"] + ["components"] * 5)
        self.assertTrue(_pump_events_until(lambda: win._backend is not None))

    def test_a_camera_that_never_comes_back_from_its_firmware(self):
        win = self.window(GONE)
        self.probe(win, BOOTING)
        for _ in range(6):
            self.probe(win, GONE)
        self.assertEqual(self.shown(win), "message")

    def test_unplugging(self):
        win = self.window(READY)
        self.probe(win, READY)
        self.assertTrue(_pump_events_until(lambda: win._backend is not None))
        self.probe(win, GONE)
        self.assertEqual(self.shown(win), "components", "one look can miss the camera")
        self.assertIsNone(win._backend)
        self.probe(win, GONE)
        self.assertEqual(self.shown(win), "message")
        self.probe(win, READY)
        self.assertEqual(self.shown(win), "components")

    def test_unplugging_during_diagnostics_stays_there(self):
        win = self.window(READY, page="diagnostics")
        self.probe(win, READY)
        for _ in range(2):
            self.probe(win, GONE)
        self.assertEqual(self.shown(win), "diagnostics")
        self.probe(win, READY)
        self.assertEqual(self.shown(win), "components")

    def camera_row(self, win) -> str:
        page = win.diagnostics_page
        self.assertTrue(_pump_events_until(lambda: not page.is_running()))
        return next(c.detail for c in page.checks if c.key == "camera")

    def test_the_list_on_the_screen_follows_the_camera(self):
        win = self.window(READY, page="diagnostics")
        for state, text in ((READY, "Connected, firmware running"), (GONE, "Not found"), (BOOTING, "not loaded yet"), (READY, "firmware running")):
            self.probe(win, state)  # a check of the state before is still running
            self.probe(win, state)
            self.assertIn(text, self.camera_row(win))
        with mock.patch.object(win.diagnostics_page, "_start") as again:
            self.probe(win, GONE)
            self.probe(win, READY)
            self.probe(win, READY)
        again.assert_not_called()

    def full_check(self, win) -> None:
        page = win.diagnostics_page
        page.warmup_s = page.measure_s = 0.05
        page.btn_run.click()
        self.assertTrue(_pump_events_until(lambda: not page.is_running(), 5.0))
        self.assertIn("video", [c.key for c in page.checks])

    def test_a_full_check_from_before_the_camera_went_is_not_shown(self):
        win = self.window(READY, page="diagnostics")
        self.probe(win, READY)
        self.full_check(win)
        win.switch_page("preview", animate=False)
        win.switch_page("diagnostics", animate=False)
        self.assertFalse(win.diagnostics_page.is_running(), "a recent full check is kept while the camera stays")
        win.switch_page("preview", animate=False)
        for _ in range(2):
            self.probe(win, GONE)
        win.no_camera_page.btn_diagnostics.click()
        self.assertIn("Not found", self.camera_row(win))

    def test_unplugging_during_a_full_check(self):
        win = self.window(READY, page="diagnostics")
        self.probe(win, READY)
        page = win.diagnostics_page
        page.warmup_s = page.measure_s = 0.4
        page.btn_run.click()
        for _ in range(3):
            self.probe(win, GONE)
        self.assertEqual(page._mode, "full", "it ends by itself")
        self.assertTrue(_pump_events_until(lambda: not page.is_running(), 5.0))
        self.probe(win, GONE)
        self.assertIn("Not found", self.camera_row(win))

    def test_back_and_plugging_in_opens_the_last_component(self):
        win = self.window(READY, page="room")
        for state in (GONE, GONE, READY):
            self.probe(win, state)
        win.switch_page("preview", animate=False)
        win.switch_page("diagnostics", animate=False)
        for _ in range(2):
            self.probe(win, GONE)
        win.diagnostics_page.btn_back.click()
        self.probe(win, READY)
        self.assertEqual(win._active_page, "preview")

    def test_unplugging_behind_the_settings(self):
        win = self.window(READY)
        win._open_settings_page()
        self.assertTrue(_pump_events_until(lambda: self.shown(win) == "settings"))
        for _ in range(3):
            self.probe(win, GONE)
        self.assertEqual(self.shown(win), "settings", "nobody is thrown out of a page they are reading")
        win._close_settings_page()
        self.assertEqual(self.shown(win), "message")
        self.probe(win, READY)
        win._open_settings_page()
        win._close_settings_page()
        self.assertTrue(_pump_events_until(lambda: self.shown(win) == "components"))

    def test_camera_turned_off_in_this_window(self):
        win = self.window(READY)
        win.set_camera_on(False)
        self.probe(win, READY)
        self.assertEqual(self.shown(win), "components", "off is not unplugged")
        for _ in range(2):
            self.probe(win, GONE)
        self.assertEqual(self.shown(win), "message")
        self.assertNotIn("by itself", win.no_camera_page.accessibleName())
        win.no_camera_page.btn_diagnostics.click()
        self.assertTrue(win.diagnostics_page.btn_run.isEnabled(), "the button that turns the camera on is not on the screen")
        self.probe(win, READY)
        self.assertFalse(win.diagnostics_page.btn_run.isEnabled())
        win.set_camera_on(True)
        self.assertTrue(win.diagnostics_page.btn_run.isEnabled())
        self.assertIn("by itself", win.no_camera_page.accessibleName())

    def test_slides_from_what_was_on_the_screen_to_what_is_there_now(self):
        win = self.window(GONE)
        stack, page, side = win.root_stack, win.width(), win.sidebar_frame.minimumWidth()
        steps = (  # > 0: the new one comes from the right
            (win.no_camera_page.btn_diagnostics.click, page),
            (win.diagnostics_page.btn_back.click, -page),
            (lambda: self.probe(win, READY), page),
            (lambda: [self.probe(win, GONE) for _ in range(2)], -page),
            (win.no_camera_page.btn_diagnostics.click, page),
            (lambda: self.probe(win, READY), -side),
            (lambda: [self.probe(win, GONE) for _ in range(2)], side),
        )
        for i, (step, distance) in enumerate(steps):
            before = stack.grab().toImage()
            step()
            pictures = stack._pictures
            self.assertIs([w for w in stack.children() if w.isWidgetType() and w.isVisible()][-1], pictures, i)
            self.assertEqual(pictures._distance, distance, i)
            if abs(distance) == page:
                self.assertEqual(stack.grab().toImage(), before, f"step {i}: starts with the old look")
            pictures._on_step(0.0)
            shown = stack.grab().toImage()
            stack._end_pictures()
            if self.shown(win) == "message":  # the others go on working meanwhile
                self.assertEqual(stack.grab().toImage(), shown, f"step {i}: ends with the new look")

    def test_tab_shows_the_focus(self):
        win = self.window(GONE)
        card = win.no_camera_page.btn_diagnostics
        self.assertFalse(card._kbd_focus)
        QTest.keyClick(card, Qt.Key.Key_Tab)
        self.assertTrue(card._kbd_focus)

    def test_slide_ends_and_lets_clicks_through(self):
        win = self.window(GONE)
        self.probe(win, READY)
        pictures = win.root_stack._pictures
        self.assertTrue(pictures.testAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents))
        self.assertEqual(pictures.geometry(), win.root_stack.rect())
        self.assertTrue(_pump_events_until(lambda: win.root_stack._pictures is None))
        self.probe(win, GONE)
        self.probe(win, GONE)
        win.resize(1100, 700)
        _APP.processEvents()
        self.assertIsNone(win.root_stack._pictures, "a picture of the old size would not fit")

    def test_unplugged_while_the_settings_slide_away(self):
        win = self.window(READY)
        win._open_settings_page()
        win._close_settings_page()  # still sliding
        for _ in range(2):
            self.probe(win, GONE)
        self.assertEqual(self.shown(win), "message")
        self.assertTrue(_pump_events_until(lambda: win.root_stack._pictures is None))
        self.assertEqual(self.shown(win), "message")
        self.assertEqual([win.root_stack.widget(i).isVisible() for i in range(3)], [False, False, True])


if __name__ == "__main__":
    unittest.main()
