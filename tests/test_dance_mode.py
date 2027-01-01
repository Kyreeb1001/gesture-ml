"""Unit tests for the --dance-mode low-latency trigger preset (KAN-7 / Issue #3).

Run locally with:
    python3 -m unittest discover -s tests -v
"""
import os
import unittest
from unittest import mock

from gesture import gesture_obs


class DanceModeTests(unittest.TestCase):
    """Verify --dance-mode defaults, env var support, CLI overrides, and safety floors."""

    def test_standard_defaults_when_dance_mode_is_off(self):
        # Clear GESTURE_DANCE_MODE so the test is deterministic regardless of shell env.
        with mock.patch.dict(os.environ, {"GESTURE_DANCE_MODE": ""}, clear=False):
            args = gesture_obs.parse_args([])
        self.assertFalse(args.dance_mode)
        self.assertAlmostEqual(args.hold, gesture_obs.DEFAULT_HOLD_SECONDS)
        self.assertAlmostEqual(args.cooldown, gesture_obs.DEFAULT_COOLDOWN_SECONDS)
        self.assertAlmostEqual(args.ending_hold, gesture_obs.DEFAULT_ENDING_HOLD_SECONDS)
        self.assertAlmostEqual(args.action_cooldown, gesture_obs.DEFAULT_ACTION_COOLDOWN_SECONDS)

    def test_dance_mode_flag_sets_low_latency_preset(self):
        with mock.patch.dict(os.environ, {"GESTURE_DANCE_MODE": ""}, clear=False):
            args = gesture_obs.parse_args(["--dance-mode"])
        self.assertTrue(args.dance_mode)
        self.assertAlmostEqual(args.hold, 0.15)
        self.assertAlmostEqual(args.cooldown, 0.8)
        # Safety holds and non-scene cooldowns must remain unchanged.
        self.assertAlmostEqual(args.ending_hold, gesture_obs.DEFAULT_ENDING_HOLD_SECONDS)
        self.assertAlmostEqual(args.action_cooldown, gesture_obs.DEFAULT_ACTION_COOLDOWN_SECONDS)

    def test_explicit_cli_flags_override_dance_mode(self):
        # Passing --hold or --cooldown explicitly must take precedence over --dance-mode.
        with mock.patch.dict(os.environ, {"GESTURE_DANCE_MODE": ""}, clear=False):
            args = gesture_obs.parse_args(["--dance-mode", "--hold", "0.20", "--cooldown", "1.2"])
        self.assertTrue(args.dance_mode)
        self.assertAlmostEqual(args.hold, 0.20)
        self.assertAlmostEqual(args.cooldown, 1.2)

    def test_env_var_enables_dance_mode_and_respects_cli_override(self):
        for truthy in ("1", "true", "YES", "on"):
            with self.subTest(env=truthy):
                with mock.patch.dict(os.environ, {"GESTURE_DANCE_MODE": truthy}, clear=False):
                    args = gesture_obs.parse_args([])
                    overridden = gesture_obs.parse_args(["--hold", "0.22"])
                self.assertTrue(args.dance_mode)
                self.assertAlmostEqual(args.hold, 0.15)
                self.assertAlmostEqual(args.cooldown, 0.8)
                self.assertTrue(overridden.dance_mode)
                self.assertAlmostEqual(overridden.hold, 0.22)
                self.assertAlmostEqual(overridden.cooldown, 0.8)

    def test_falsy_env_var_keeps_dance_mode_off(self):
        for falsy in ("0", "false", "no", "off", ""):
            with self.subTest(env=falsy):
                with mock.patch.dict(os.environ, {"GESTURE_DANCE_MODE": falsy}, clear=False):
                    args = gesture_obs.parse_args([])
                self.assertFalse(args.dance_mode)
                self.assertAlmostEqual(args.hold, gesture_obs.DEFAULT_HOLD_SECONDS)
                self.assertAlmostEqual(args.cooldown, gesture_obs.DEFAULT_COOLDOWN_SECONDS)

    def test_required_hold_seconds_keeps_destructive_actions_safe_in_dance_mode(self):
        with mock.patch.dict(os.environ, {"GESTURE_DANCE_MODE": ""}, clear=False):
            args = gesture_obs.parse_args(["--dance-mode"])

        # Normal scene cuts use the fast 0.15s hold.
        self.assertAlmostEqual(
            gesture_obs.required_hold_seconds(
                {"kind": "scene", "target": "Purple Voyager (Just Chatting)"},
                args.hold,
                args.ending_hold,
            ),
            0.15,
        )
        # Ending scene keeps the 0.6s safety floor (both dict and raw scene string forms).
        self.assertAlmostEqual(
            gesture_obs.required_hold_seconds(
                {"kind": "scene", "target": "Ending"},
                args.hold,
                args.ending_hold,
            ),
            gesture_obs.DEFAULT_ENDING_HOLD_SECONDS,
        )
        self.assertAlmostEqual(
            gesture_obs.required_hold_seconds("Ending", args.hold, args.ending_hold),
            gesture_obs.DEFAULT_ENDING_HOLD_SECONDS,
        )
        # Non-scene actions keep their dedicated hold floors.
        self.assertAlmostEqual(
            gesture_obs.required_hold_seconds(
                {"kind": "clip", "target": "Replay Clip"},
                args.hold,
                args.ending_hold,
            ),
            gesture_obs.DEFAULT_CLIP_HOLD_SECONDS,
        )
        self.assertAlmostEqual(
            gesture_obs.required_hold_seconds(
                {"kind": "marker", "target": "Stream Marker"},
                args.hold,
                args.ending_hold,
            ),
            gesture_obs.DEFAULT_MARKER_HOLD_SECONDS,
        )


if __name__ == "__main__":
    unittest.main()
