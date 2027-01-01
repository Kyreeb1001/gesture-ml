"""Unit tests for directional camera pointing (Issue #4).

Run locally with:
    python3 -m unittest discover -s tests -v
"""
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from gesture import gesture_obs


def lm_point(x=0.0, y=0.0, z=0.0):
    return SimpleNamespace(x=x, y=y, z=z)


def ray_hand(dx, dy, dz=0.0):
    """Build landmarks with a 0.2 palm and an index MCP -> tip ray."""
    landmarks = [lm_point() for _ in range(21)]
    landmarks[0] = lm_point(0.0, 0.0)
    landmarks[9] = lm_point(0.0, 0.2)
    landmarks[5] = lm_point(0.4, 0.4)
    landmarks[8] = lm_point(0.4 + dx, 0.4 + dy, dz)
    return landmarks


def pointing_action(angle=None, tolerance=20.0, depth=None, target="Camera"):
    pointing = {"tolerance_deg": tolerance}
    if angle is not None:
        pointing["angle_deg"] = angle
    if depth is not None:
        pointing["depth"] = list(depth)
    return {
        "kind": "scene",
        "target": target,
        "pointing": pointing,
    }


def camera_pointing_action(angle=-90, target="Camera 2", scene="Dance"):
    action = pointing_action(angle=angle, target=target)
    action.update({"kind": "camera", "scene": scene, "camera_group": "dance-cameras"})
    return action


def gesture_hand(index_extended=True, horizontal=False):
    """Build an upright hand with the index extended or curled and other fingers curled."""
    landmarks = [lm_point() for _ in range(21)]
    landmarks[0] = lm_point(0.0, 0.0)
    landmarks[9] = lm_point(0.0, -0.2)

    if index_extended and horizontal:
        index = [(-0.18, 0.0), (-0.28, 0.0), (-0.36, 0.0), (-0.44, 0.0)]
    elif index_extended:
        index = [(-0.05, -0.18), (-0.05, -0.28), (-0.05, -0.36), (-0.05, -0.44)]
    else:
        index = [(-0.05, -0.18), (-0.05, -0.26), (-0.05, -0.20), (-0.05, -0.14)]
    for index_i, (x, y) in zip((5, 6, 7, 8), index):
        landmarks[index_i] = lm_point(x, y)

    curled_fingers = (
        ((9, 10, 11, 12), 0.0, -0.20),
        ((13, 14, 15, 16), 0.05, -0.18),
        ((17, 18, 19, 20), 0.10, -0.16),
    )
    for indices, x, mcp_y in curled_fingers:
        for joint_i, y in zip(indices, (mcp_y, mcp_y - 0.08, mcp_y - 0.02, mcp_y + 0.04)):
            landmarks[joint_i] = lm_point(x, y)
    return landmarks


class PointingRayTests(unittest.TestCase):
    def test_left_center_right_zones(self):
        mapper = gesture_obs.DirectionalPointingMapper([
            gesture_obs.PointingZone.from_action("point-left", pointing_action(180, target="Left")),
            gesture_obs.PointingZone.from_action("point-center", pointing_action(-90, target="Center")),
            gesture_obs.PointingZone.from_action("point-right", pointing_action(0, target="Right")),
        ])

        self.assertEqual(mapper.map(ray_hand(-0.10, 0.0), aspect=1.0), "point-left")
        self.assertEqual(mapper.map(ray_hand(0.0, -0.10), aspect=1.0), "point-center")
        self.assertEqual(mapper.map(ray_hand(0.10, 0.0), aspect=1.0), "point-right")

    def test_mirrored_and_non_mirrored_frames_match_same_physical_direction(self):
        mapper = gesture_obs.DirectionalPointingMapper([
            gesture_obs.PointingZone.from_action("point-left", pointing_action(180)),
            gesture_obs.PointingZone.from_action("point-right", pointing_action(0)),
        ])

        # A physical rightward ray has opposite image dx after horizontal mirroring.
        self.assertEqual(mapper.map(ray_hand(0.10, 0.0), aspect=1.0, mirrored=False), "point-right")
        self.assertEqual(mapper.map(ray_hand(-0.10, 0.0), aspect=1.0, mirrored=True), "point-right")
        self.assertEqual(mapper.map(ray_hand(-0.10, 0.0), aspect=1.0, mirrored=False), "point-left")

    def test_angle_wraparound_at_negative_180(self):
        mapper = gesture_obs.DirectionalPointingMapper([
            gesture_obs.PointingZone.from_action("point-left", pointing_action(180, tolerance=25)),
        ])
        ray = mapper.map(ray_hand(-0.10, -0.01), aspect=1.0)
        self.assertEqual(ray, "point-left")

    def test_depth_zones_and_neutral_dead_zone(self):
        mapper = gesture_obs.DirectionalPointingMapper([
            gesture_obs.PointingZone.from_action(
                "point-toward", pointing_action(depth=(-2.0, -0.2), target="Close Camera")
            ),
            gesture_obs.PointingZone.from_action(
                "point-away", pointing_action(depth=(0.2, 2.0), target="Far Camera")
            ),
        ])

        # Palm length is 0.2, so dz=-0.1 and +0.1 normalize to -0.5 and +0.5.
        self.assertEqual(mapper.map(ray_hand(0.10, 0.0, -0.10), aspect=1.0), "point-toward")
        self.assertEqual(mapper.map(ray_hand(0.10, 0.0, 0.10), aspect=1.0), "point-away")
        self.assertIsNone(mapper.map(ray_hand(0.10, 0.0, 0.0), aspect=1.0))

    def test_ray_is_palm_normalized_and_aspect_corrected(self):
        ray = gesture_obs.compute_pointing_ray(ray_hand(0.10, -0.10, -0.04), aspect=2.0)
        self.assertAlmostEqual(ray.dx, 1.0)
        self.assertAlmostEqual(ray.dy, -0.5)
        self.assertAlmostEqual(ray.dz, -0.2)
        self.assertAlmostEqual(ray.angle_deg, -26.565051, places=5)

    def test_small_or_degenerate_hands_do_not_map(self):
        landmarks = ray_hand(0.10, 0.0)
        landmarks[9] = lm_point(0.0, 0.01)
        self.assertIsNone(gesture_obs.compute_pointing_ray(landmarks, aspect=1.0))
        self.assertIsNone(gesture_obs.compute_pointing_ray(ray_hand(0.0, 0.0), aspect=1.0))


class PointingGateTests(unittest.TestCase):
    def test_rule_gate_accepts_upright_and_horizontal_index_points(self):
        upright = gesture_obs.classify_gesture(gesture_hand(index_extended=True), aspect=1.0)
        horizontal = gesture_obs.classify_gesture(
            gesture_hand(index_extended=True, horizontal=True), aspect=1.0
        )
        self.assertEqual(upright.pose, "1-finger")
        self.assertTrue(upright.pointing_ok)
        self.assertTrue(horizontal.pointing_ok)

    def test_rule_gate_rejects_curled_index(self):
        classification = gesture_obs.classify_gesture(gesture_hand(index_extended=False), aspect=1.0)
        self.assertFalse(classification.pointing_ok)
        self.assertFalse(gesture_obs.pointing_allowed(classification, {"point-cam-1"}))

    def test_mlp_gate_accepts_only_pointing_classes(self):
        poses = {"point-cam-1", "point-cam-2"}
        self.assertTrue(gesture_obs.pointing_allowed(None, poses, "point-cam-1", ml_override=True))
        self.assertTrue(gesture_obs.pointing_allowed(None, poses, "1-finger", ml_override=True))
        self.assertFalse(gesture_obs.pointing_allowed(None, poses, "none", ml_override=True))
        self.assertFalse(gesture_obs.pointing_allowed(None, poses, "rock-on", ml_override=True))


class ActiveScenePointingTests(unittest.TestCase):
    def setUp(self):
        self.actions = {
            "point-cam-1": camera_pointing_action(180, target="Camera 1"),
            "point-cam-2": camera_pointing_action(-90, target="Camera 2"),
            "point-cam-3": camera_pointing_action(0, target="Camera 3"),
        }
        self.mapper = gesture_obs.DirectionalPointingMapper.from_actions(self.actions)

    def test_camera_zones_apply_in_dance_but_not_other_scenes(self):
        landmarks = gesture_hand(index_extended=True)
        dance_mapper = self.mapper.for_active_scene("Dance")
        self.assertIsNotNone(dance_mapper)
        self.assertEqual(dance_mapper.map(landmarks, aspect=1.0), "point-cam-2")
        self.assertIsNone(self.mapper.for_active_scene("Purple Voyager (Gaming)"))

    def test_one_finger_scene_gesture_falls_through_outside_dance(self):
        path = Path(__file__).resolve().parents[1] / "pointing.config.example.json"
        actions = gesture_obs.load_action_map(path)
        mapper = gesture_obs.DirectionalPointingMapper.from_actions(actions)
        landmarks = gesture_hand(index_extended=True)
        classification = gesture_obs.classify_gesture(landmarks, aspect=1.0)
        pose, ray = gesture_obs.map_pointing_pose(
            classification.pose,
            mapper,
            classification,
            landmarks,
            True,
            None,
            False,
            "Purple Voyager (Gaming)",
            aspect=1.0,
        )
        self.assertEqual(pose, "1-finger")
        self.assertIsNone(ray)
        self.assertEqual(actions[pose]["kind"], "scene")
        self.assertEqual(actions[pose]["target"], "Purple Voyager (Just Chatting)")

    def test_unknown_active_scene_keeps_camera_zones_available_for_dry_run(self):
        landmarks = gesture_hand(index_extended=True)
        classification = gesture_obs.classify_gesture(landmarks, aspect=1.0)
        pose, ray = gesture_obs.map_pointing_pose(
            classification.pose,
            self.mapper,
            classification,
            landmarks,
            True,
            None,
            False,
            None,
            aspect=1.0,
        )
        self.assertEqual(pose, "point-cam-2")
        self.assertIsNotNone(ray)

    def test_default_scene_gestures_remain_loaded_with_camera_config(self):
        path = Path(__file__).resolve().parents[1] / "pointing.config.example.json"
        actions = gesture_obs.load_action_map(path)
        for pose, expected in gesture_obs.DEFAULT_ACTIONS.items():
            with self.subTest(pose=pose):
                self.assertEqual(actions[pose], expected)

    def test_whole_scene_pointing_zones_remain_available_outside_dance(self):
        actions = dict(self.actions)
        actions["point-ending"] = pointing_action(-90, target="Ending")
        mapper = gesture_obs.DirectionalPointingMapper.from_actions(actions)
        active_mapper = mapper.for_active_scene("Purple Voyager (Gaming)")
        self.assertIsNotNone(active_mapper)
        self.assertEqual(active_mapper.pose_names, frozenset({"point-ending"}))
        self.assertEqual(
            active_mapper.map(gesture_hand(index_extended=True), aspect=1.0), "point-ending"
        )


class PointingConfigTests(unittest.TestCase):
    def test_example_config_is_valid(self):
        path = Path(__file__).resolve().parents[1] / "pointing.config.example.json"
        actions = gesture_obs.load_action_map(path)
        mapper = gesture_obs.DirectionalPointingMapper.from_actions(actions)
        self.assertEqual(len(mapper.zones), 3)
        self.assertTrue(all(zone.target.startswith("Camera ") for zone in mapper.zones))
        camera_actions = [actions[f"point-cam-{i}"] for i in (1, 2, 3)]
        self.assertTrue(all(action["kind"] == "camera" for action in camera_actions))
        self.assertTrue(all(action["scene"] == "Dance" for action in camera_actions))
        self.assertTrue(all(action["camera_group"] == "dance-cameras" for action in camera_actions))

    def test_config_actions_create_scene_zones(self):
        config = {
            "point-cam-1": {
                "label": "Point camera 1",
                "kind": "scene",
                "target": "Camera 1",
                "pointing": {"angle_deg": 180, "tolerance_deg": 30, "depth": [-0.5, 0.5]},
            },
            "point-cam-2": {
                "kind": "scene",
                "target": "Camera 2",
                "pointing": {"angle_deg": 0, "tolerance_deg": 30},
            },
        }
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "gesture.json"
            path.write_text(json.dumps(config))
            actions = gesture_obs.load_action_map(path)

        mapper = gesture_obs.DirectionalPointingMapper.from_actions(actions)
        self.assertEqual(mapper.pose_names, frozenset({"point-cam-1", "point-cam-2"}))
        self.assertEqual(actions["point-cam-1"]["target"], "Camera 1")
        self.assertEqual(mapper.map(ray_hand(-0.10, 0.0), aspect=1.0), "point-cam-1")
        self.assertEqual(mapper.map(ray_hand(0.10, 0.0), aspect=1.0), "point-cam-2")

    def test_non_scene_pointing_action_is_rejected(self):
        action = pointing_action(0)
        action["kind"] = "marker"
        with self.assertRaisesRegex(ValueError, "must be a scene"):
            gesture_obs.PointingZone.from_action("bad-point", action)

    def test_invalid_depth_range_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "depth"):
            gesture_obs.PointingZone.from_action("bad-depth", pointing_action(0, depth=(1.0, -1.0)))


if __name__ == "__main__":
    unittest.main()
