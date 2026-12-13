"""Offline desktop checks using only temporary fixtures and fake process data."""
from pathlib import Path
import json
import sys
from tempfile import TemporaryDirectory
from threading import Event
import unittest
from unittest.mock import Mock, patch

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from prairieking import setup_check as setup
from prairieking.model_policy import ModelPolicy, PolicyUnavailable, desktop_policy
from prairieking.policy import RulePolicy


class SetupTests(unittest.TestCase):
    def test_multiple_steam_libraries(self):
        text = '"0" { \n "path" "D:\\\\Steam"\n}\n"1" "E:\\\\Games"'
        self.assertEqual(list(setup.steam_libraries(text)), [Path(r"D:\Steam"), Path(r"E:\Games")])

    def test_supported_versions(self):
        self.assertLess(setup.version("3.99.1"), (4, 0, 0))
        self.assertEqual(setup.version("4.0.0"), (4, 0, 0))
        self.assertGreater(setup.version("5.10.0.1"), (4, 0, 0))
        self.assertFalse(setup.version("unknown"))

    def test_latest_asset_requires_official_url_and_digest(self):
        name = "SMAPI-5.0.1-installer.zip"
        url = "https://github.com/Pathoschild/SMAPI/releases/download/5.0.1/" + name
        asset = dict(name=name, browser_download_url=url, digest="sha256:" + "a" * 64)
        with patch.object(setup, "urlopen") as request:
            response = request.return_value.__enter__.return_value
            for bad in ({}, {"digest": None}, {"browser_download_url": "https://example.org/" + name}):
                response.read.return_value = json.dumps(dict(tag_name="5.0.1", assets=[{**asset, **bad}]))
                if bad:
                    with self.assertRaises(ValueError):
                        setup.latest_package()
                else:
                    self.assertEqual(setup.latest_package(), (url, "a" * 64))

    def test_install_verify_update_cancel_and_game_lock(self):
        with TemporaryDirectory() as tmp, patch.object(setup, "WindowsDesktop") as desktop:
            game = Path(tmp)
            (game / setup.GAME).touch()
            source = game / "source"
            source.mkdir()
            for name in setup.FILES:
                (source / name).write_bytes(b"new")
            target = game / "Mods" / setup.BRIDGE
            cancel = Event()
            with patch.object(setup, "bridge_source", return_value=source):
                desktop.return_value.game_pids.return_value = [34]
                with self.assertRaises(RuntimeError):
                    setup.install_bridge(game, cancel)
                self.assertFalse(target.exists())
                desktop.return_value.game_pids.return_value = []
                setup.install_bridge(game, cancel)
                self.assertTrue(setup._bridge_matches(game))
                (target / setup.FILES[1]).write_bytes(b"old")
                (target / "config.json").write_bytes(b"keep")
                self.assertFalse(setup._bridge_matches(game))
                cancel.set()
                with self.assertRaises(InterruptedError):
                    setup.install_bridge(game, cancel)
                self.assertEqual((target / setup.FILES[1]).read_bytes(), b"old")
                setup.install_bridge(game, Event())
                self.assertTrue(setup._bridge_matches(game))
                self.assertEqual((target / "config.json").read_bytes(), b"keep")

    def test_version_change_requires_valid_fields_not_exact_match(self):
        actor = object.__new__(ModelPolicy)
        actor.document = {"engine": {"game_version": "1.6.15"}}
        actor.reported_version = None
        native = dict(schema=1, origin="stardew-original", phase="battle", width=768, height=768,
                      game_version="1.7.0", player=[0, 0, 24, 24], scalars=[0]*28, effects=[0]*11,
                      held_item=-1, enemies=[], enemy_bullets=[], pickups=[], store=[])
        state = Mock(native=native)
        actor.validate_state(state)
        native["scalars"] = []
        with self.assertRaises(PolicyUnavailable):
            actor.validate_state(state)
        with patch("prairieking.model_policy.load_policy", side_effect=PolicyUnavailable("invalid")):
            policy, detail = desktop_policy()
            self.assertIsInstance(policy, RulePolicy)
            self.assertIn("纯规则", detail)

    def test_context_menu_keeps_main_window_and_does_not_stop_session(self):
        from prairieking import floating_panel as ui
        panel = object.__new__(ui.FloatingPanel)
        panel.root = Mock()
        panel.root.winfo_y.return_value = 20
        panel.session = Mock()
        panel.closing = panel.checking = False
        panel.surface = panel.surface_kind = panel.drag_origin = None
        panel.size = 200
        panel.dp = int
        panel.surface_generation = panel.ignore_pointer_until = 0
        panel.icon_anchor = lambda: (300, 200)
        panel.paint_icon = Mock()
        with patch.object(ui, "tk") as tk, patch.object(ui, "NativeOverlay"), \
                patch.object(ui, "work_area", return_value=(0, 0, 1280, 720)):
            tk.Toplevel.return_value.winfo_reqheight.return_value = 210
            panel.open_context_menu(None)
            panel.root.withdraw.assert_not_called()
            self.assertEqual(panel.surface_kind, "menu")
            panel.ignore_pointer_until = 0
            panel.open_context_menu(None)
            self.assertIsNone(panel.surface)
            panel.session.command.assert_not_called()
            panel.session.set_interaction.assert_called_with(False)
