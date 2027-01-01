"""Unit tests for switching camera sources inside one OBS scene (KAN-8)."""
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

from gesture import gesture_obs


def camera_action(target, scene="Dance", group="dance-cameras", angle=0):
    return {
        "kind": "camera",
        "scene": scene,
        "target": target,
        "camera_group": group,
        "pointing": {"angle_deg": angle, "tolerance_deg": 30},
    }


class FakeOBSClient:
    def __init__(self):
        self.ids = {"Camera 1": 11, "Camera 2": 22, "Camera 3": 33}
        self.events = []

    def get_scene_item_id(self, scene, source):
        self.events.append(("get_id", scene, source))
        if source not in self.ids:
            raise RuntimeError(f"Unknown source: {source}")
        return SimpleNamespace(scene_item_id=self.ids[source])

    def set_scene_item_enabled(self, scene, item_id, enabled):
        self.events.append(("set", scene, item_id, enabled))


class CameraConfigTests(unittest.TestCase):
    def test_camera_actions_load_and_survive_scenes_only_filter(self):
        config = {
            "point-cam-1": camera_action("Camera 1"),
            "point-cam-2": camera_action("Camera 2"),
        }
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "camera.json"
            path.write_text(json.dumps(config))
            actions = gesture_obs.load_action_map(path, scenes_only=True)

        self.assertEqual(actions["point-cam-1"]["kind"], "camera")
        self.assertEqual(actions["point-cam-1"]["scene"], "Dance")
        mapper = gesture_obs.DirectionalPointingMapper.from_actions(actions)
        self.assertEqual(mapper.pose_names, frozenset({"point-cam-1", "point-cam-2"}))

    def test_camera_action_requires_scene_target_and_group(self):
        for missing in ("scene", "target", "camera_group"):
            with self.subTest(missing=missing):
                action = camera_action("Camera 1")
                del action[missing]
                with tempfile.TemporaryDirectory() as tmp:
                    path = Path(tmp) / "invalid.json"
                    path.write_text(json.dumps({"point-cam-1": action}))
                    with self.assertRaisesRegex(ValueError, missing):
                        gesture_obs.load_action_map(path)

    def test_camera_group_contains_only_matching_scene_and_group(self):
        actions = {
            "one": camera_action("Camera 1"),
            "two": camera_action("Camera 2"),
            "duplicate": camera_action("Camera 2"),
            "other-group": camera_action("Other Camera", group="other-cameras"),
            "other-scene": camera_action("Other Scene Camera", scene="Just Chatting"),
            "scene-action": {"kind": "scene", "target": "Dance"},
        }
        sources = gesture_obs.camera_group_sources(actions, actions["two"])
        self.assertEqual(sources, ("Camera 1", "Camera 2"))


class DirectCameraTests(unittest.TestCase):
    def make_backend(self, client):
        backend = gesture_obs.DirectOBSBackend("127.0.0.1", 4455, "")
        backend._call = lambda fn: fn(client)
        return backend

    def test_direct_camera_switch_resolves_ids_then_enables_target_first(self):
        client = FakeOBSClient()
        backend = self.make_backend(client)
        backend.active_scene = "Just Chatting"
        result = backend.switch_camera(
            scene="Dance",
            target="Camera 2",
            sources=("Camera 1", "Camera 2", "Camera 3"),
            camera_group="dance-cameras",
            gesture_label="point-cam-2",
            cooldown_seconds=0.8,
        )

        self.assertTrue(result["ok"])
        self.assertTrue(result["switched"])
        self.assertEqual(backend.active_scene, "Just Chatting")
        set_events = [event for event in client.events if event[0] == "set"]
        self.assertEqual(set_events, [
            ("set", "Dance", 22, True),
            ("set", "Dance", 11, False),
            ("set", "Dance", 33, False),
        ])
        first_set = next(i for i, event in enumerate(client.events) if event[0] == "set")
        self.assertTrue(all(event[0] == "get_id" for event in client.events[:first_set]))

    def test_direct_camera_dry_run_does_not_touch_obs(self):
        backend = gesture_obs.DirectOBSBackend("127.0.0.1", 4455, "")
        backend._call = mock.Mock(side_effect=AssertionError("OBS must not be called"))
        result = backend.switch_camera(
            scene="Dance",
            target="Camera 1",
            sources=("Camera 1", "Camera 2"),
            camera_group="dance-cameras",
            gesture_label="point-cam-1",
            cooldown_seconds=0.8,
            dry_run=True,
        )
        self.assertEqual(result["skipped"], "dry_run")
        backend._call.assert_not_called()

    def test_unknown_source_fails_before_any_visibility_change(self):
        client = FakeOBSClient()
        backend = self.make_backend(client)
        result = backend.switch_camera(
            scene="Dance",
            target="Missing Camera",
            sources=("Camera 1", "Missing Camera"),
            camera_group="dance-cameras",
            gesture_label="bad-point",
            cooldown_seconds=0.8,
        )
        self.assertFalse(result["ok"])
        self.assertIn("Missing Camera", result["error"])
        self.assertFalse(any(event[0] == "set" for event in client.events))


class CameraExecutionTests(unittest.TestCase):
    def test_execute_action_passes_group_and_uses_scene_cooldown_bucket(self):
        actions = {
            "one": camera_action("Camera 1"),
            "two": camera_action("Camera 2"),
            "three": camera_action("Camera 3"),
        }
        backend = mock.Mock()
        backend.active_scene = "Dance"
        backend.switch_camera.return_value = {
            "ok": True,
            "switched": True,
            "scene": "Dance",
            "target": "Camera 2",
        }
        args = SimpleNamespace(dry_run=False, cooldown=0.8, action_cooldown=3.0)
        outcome = gesture_obs.execute_action(backend, actions["two"], args, actions=actions)

        self.assertTrue(outcome["fired"])
        self.assertEqual(outcome["update_cooldown"], "scene")
        self.assertEqual(
            backend.switch_camera.call_args.kwargs["sources"],
            ("Camera 1", "Camera 2", "Camera 3"),
        )
        self.assertEqual(backend.switch_camera.call_args.kwargs["cooldown_seconds"], 0.8)

    def test_execute_action_dry_run_reports_camera_source(self):
        backend = mock.Mock()
        backend.active_scene = None
        backend.switch_camera.return_value = {
            "ok": True,
            "switched": False,
            "skipped": "dry_run",
            "scene": "Dance",
            "target": "Camera 1",
        }
        args = SimpleNamespace(dry_run=True, cooldown=0.8, action_cooldown=3.0)
        outcome = gesture_obs.execute_action(backend, camera_action("Camera 1"), args)
        self.assertTrue(outcome["fired"])
        self.assertEqual(outcome["update_cooldown"], "scene")
        self.assertIn("Dance/Camera 1", outcome["action_text"])

    def test_direct_mlp_camera_action_is_blocked_outside_named_scene(self):
        backend = mock.Mock()
        backend.active_scene = "Purple Voyager (Gaming)"
        args = SimpleNamespace(dry_run=False, cooldown=0.8, action_cooldown=3.0)
        outcome = gesture_obs.execute_action(backend, camera_action("Camera 1"), args)

        self.assertFalse(outcome["fired"])
        self.assertIsNone(outcome["update_cooldown"])
        self.assertIn("ignored", outcome["action_text"])
        backend.switch_camera.assert_not_called()


class RouterCameraTests(unittest.TestCase):
    def test_router_camera_payload(self):
        router = gesture_obs.ControlRouterBackend("http://router.local")
        router._post_json = mock.Mock(return_value={"ok": True, "switched": True})
        router.switch_camera(
            scene="Dance",
            target="Camera 2",
            sources=("Camera 1", "Camera 2"),
            camera_group="dance-cameras",
            gesture_label="point-cam-2",
            cooldown_seconds=0.8,
        )

        path, payload = router._post_json.call_args.args
        self.assertEqual(path, "/api/obs/camera")
        self.assertEqual(payload["scene"], "Dance")
        self.assertEqual(payload["target"], "Camera 2")
        self.assertEqual(payload["sources"], ["Camera 1", "Camera 2"])
        self.assertEqual(payload["camera_group"], "dance-cameras")
        self.assertEqual(payload["cooldown"], 0.8)

    def test_router_404_uses_direct_fallback(self):
        fallback = mock.Mock()
        fallback.switch_camera.return_value = {"ok": True, "switched": True}
        router = gesture_obs.ControlRouterBackend("http://router.local", fallback=fallback)
        router._post_json = mock.Mock(return_value={"ok": False, "error": "HTTP 404"})
        result = router.switch_camera(
            scene="Dance",
            target="Camera 1",
            sources=("Camera 1",),
            camera_group="dance-cameras",
            gesture_label="point-cam-1",
            cooldown_seconds=0.8,
        )
        self.assertTrue(result["switched"])
        fallback.switch_camera.assert_called_once()


if __name__ == "__main__":
    unittest.main()
