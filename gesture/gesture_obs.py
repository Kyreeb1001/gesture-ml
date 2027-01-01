#!/usr/bin/env python3
"""
Low-latency webcam hand-gesture switcher & stream controller for OBS (MediaPipe Tasks HandLandmarker).

Designed to run fast on macOS and headless on ARM64 Linux (Jetson Orin Nano).
Works standalone (direct OBS WebSocket) or routed through an optional HTTP control server
(--control-url) for shared cooldowns, markers, clips, and custom actions.

Default gesture map:
  1 finger  (1,0,0,0)             -> scene: "Purple Voyager (Just Chatting)"
  2 fingers (1,1,0,0)             -> scene: "Purple Voyager (Gaming)"
  3 fingers (1,1,1,0) / (0,1,1,1) -> scene: "3D Printer"
  shaka     (thumb + pinky)       -> scene: "BRB"
  open palm (1,1,1,1)             -> scene: "Ending"
  thumbs up (thumb up, 4 curled)  -> marker: Drop Stream Marker
  fist      (4 curled + tucked)   -> clip: Save OBS Replay Clip ("clip that")
  rock-on   (1,0,0,1)             -> tess: Trigger Tess Cat Reaction

Examples:
  python gesture_obs.py                                    # headless, direct OBS
  python gesture_obs.py --preview                          # show landmarks, gesture & FPS
  python gesture_obs.py --tune                             # interactive hold/confidence tuning
  python gesture_obs.py --benchmark 10                     # benchmark webcam + inference
  python gesture_obs.py --control-url http://127.0.0.1:8765
"""
import argparse
import copy
import json
import logging
import math
import os
import random
import signal
import statistics
import sys
import threading
import time
import urllib.error
import urllib.request
from collections import Counter, deque
from dataclasses import dataclass
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

# Quiet verbose MediaPipe / LiteRT / absl C++ logs before importing mediapipe.
os.environ.setdefault("GLOG_minloglevel", "2")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
os.environ.setdefault("ABSL_MIN_LOG_LEVEL", "2")

try:
    import fcntl
except ImportError:  # pragma: no cover
    fcntl = None

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parent


def default_model_path():
    env_path = os.getenv("MODEL_PATH")
    if env_path:
        return env_path
    for candidate in (
        HERE / "hand_landmarker.task",
        REPO_ROOT / "hand_landmarker.task",
        REPO_ROOT / "models" / "hand_landmarker.task",
        Path.home() / "gesture-obs" / "hand_landmarker.task",
    ):
        if candidate.exists():
            return str(candidate)
    return str(Path.home() / "gesture-obs" / "hand_landmarker.task")


DEFAULT_OBS_HOST = os.getenv("OBS_HOST", "127.0.0.1")
DEFAULT_OBS_PORT = int(os.getenv("OBS_PORT", "4455"))
DEFAULT_CAM_INDEX = int(os.getenv("CAM_INDEX", "0"))
DEFAULT_MODEL_PATH = default_model_path()
DEFAULT_HOLD_SECONDS = float(os.getenv("GESTURE_HOLD_SECONDS", "0.25"))
DEFAULT_ENDING_HOLD_SECONDS = float(os.getenv("GESTURE_ENDING_HOLD_SECONDS", "0.6"))
DEFAULT_MARKER_HOLD_SECONDS = float(os.getenv("GESTURE_MARKER_HOLD_SECONDS", "0.35"))
DEFAULT_CLIP_HOLD_SECONDS = float(os.getenv("GESTURE_CLIP_HOLD_SECONDS", "0.45"))
DEFAULT_TESS_HOLD_SECONDS = float(os.getenv("GESTURE_TESS_HOLD_SECONDS", "0.30"))
ENDING_MAX_WRIST_DRIFT = 0.12  # normalized frame distance; rejects waving while allowing tremor
CLIP_MAX_WRIST_DRIFT = 0.10
DEFAULT_COOLDOWN_SECONDS = float(os.getenv("GESTURE_COOLDOWN_SECONDS", "3.0"))
DEFAULT_ACTION_COOLDOWN_SECONDS = float(os.getenv("GESTURE_ACTION_COOLDOWN_SECONDS", "3.0"))
# Low-latency preset for rapid on-beat scene switching (--dance-mode / GESTURE_DANCE_MODE=1).
# Ending and non-scene safety holds stay protected by required_hold_seconds().
DANCE_MODE_HOLD_SECONDS = 0.15
DANCE_MODE_COOLDOWN_SECONDS = 0.8
DEFAULT_CAM_WIDTH = int(os.getenv("CAM_WIDTH", "640"))
DEFAULT_CAM_HEIGHT = int(os.getenv("CAM_HEIGHT", "360"))
DEFAULT_CAM_FPS = int(os.getenv("CAM_FPS", "30"))
DETECT_SIZE = (320, 180)  # (width, height)
DEFAULT_DETECT_ASPECT = DETECT_SIZE[0] / DETECT_SIZE[1]
MIN_PALM_LEN = 0.05

DEFAULT_ACTIONS = {
    "1-finger":     {"label": "1-finger (index)",  "kind": "scene",  "target": "Purple Voyager (Just Chatting)"},
    "2-fingers":    {"label": "2-fingers (peace)", "kind": "scene",  "target": "Purple Voyager (Gaming)"},
    "3-fingers":    {"label": "3-fingers",         "kind": "scene",  "target": "3D Printer"},
    "3-fingers-ok": {"label": "3-fingers (ok)",    "kind": "scene",  "target": "3D Printer"},
    "shaka":        {"label": "shaka",             "kind": "scene",  "target": "BRB"},
    "open-palm":    {"label": "open-palm",         "kind": "scene",  "target": "Ending"},
    "thumbs-up":    {"label": "thumbs-up",         "kind": "marker", "target": "Stream Marker"},
    "fist":         {"label": "fist",              "kind": "clip",   "target": "Replay Clip"},
    "rock-on":      {"label": "rock-on",           "kind": "tess",   "target": "Tess Reaction"},
}

# Legacy tuple map kept for callers inspecting scene mappings by 4-finger bitmask.
GESTURE_MAP = {
    (1, 0, 0, 0): ("1-finger (index)", "Purple Voyager (Just Chatting)"),
    (1, 1, 0, 0): ("2-fingers (peace)", "Purple Voyager (Gaming)"),
    (1, 1, 1, 0): ("3-fingers", "3D Printer"),
    (0, 1, 1, 1): ("3-fingers (ok)", "3D Printer"),
    (1, 1, 1, 1): ("open-palm", "Ending"),
}

# Quick non-looping Tess reactions (avoids starting dance.mp3 indefinitely via gesture).
TESS_REACTIONS = (
    ("wave", "HI CHAT!"),
    ("cheer", "LET'S GOOO!"),
    ("cheer", "HYPE CAT!"),
    ("hop", "BOING!"),
    ("zoom", "ZAP ZOOMIES!"),
    ("pounce", "GOTCHA!"),
    ("bat", "BOOP!"),
)

# Landmark indices for the 4 non-thumb fingers: (MCP, PIP, DIP, TIP)
FINGER_JOINTS = (
    (5, 6, 7, 8),     # index
    (9, 10, 11, 12),  # middle
    (13, 14, 15, 16), # ring
    (17, 18, 19, 20), # pinky
)

# Standard 21-landmark hand skeleton edges for --preview rendering (no extra deps).
HAND_CONNECTIONS = (
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (17, 18), (18, 19), (19, 20),
    (0, 17),
)


@dataclass(frozen=True)
class GestureClassification:
    pose: str | None
    bits: tuple[int, int, int, int] | None
    thumb_out: bool
    thumb_dir: str | None
    palm_len: float
    # True for a clear index-only point, including horizontal points that are not "1-finger".
    pointing_ok: bool = False


def log(msg):
    ts = time.strftime("%H:%M:%S")
    print(f"[{ts}] {msg}", flush=True)


def resolve_obs_password():
    """Accept both OBS_WS_PASSWORD and OBS_PASSWORD environment variables."""
    return os.getenv("OBS_WS_PASSWORD") or os.getenv("OBS_PASSWORD") or ""


def resolve_model_path(raw_path):
    p = Path(raw_path).expanduser()
    if p.exists():
        return str(p)
    for base in (HERE, REPO_ROOT, REPO_ROOT / "models", Path.home() / "gesture-obs"):
        cand = base / raw_path
        if cand.exists():
            return str(cand)
    return str(p)


# Optional dynamic motion-gesture defaults (activated when --dynamic / GESTURE_DYNAMIC=1 is set).
DYNAMIC_DEFAULT_ACTIONS = {
    "swipe-right": {"label": "swipe-right", "kind": "light_alert", "target": "follow", "hold": 0.05},
    "swipe-left":  {"label": "swipe-left",  "kind": "light_scene", "target": "live",   "hold": 0.05},
}

VALID_ACTION_KINDS = ("scene", "camera", "marker", "clip", "tess", "light_scene", "light_alert")


def load_action_map(config_path=None, scenes_only=False, enable_dynamic=False):
    """Build the active pose -> action table, optionally merging JSON overrides or filtering to scene/camera actions."""
    actions = copy.deepcopy(DEFAULT_ACTIONS)
    if enable_dynamic:
        # Merge default swipe actions only when dynamic tracking is explicitly turned on.
        for pose, spec in DYNAMIC_DEFAULT_ACTIONS.items():
            actions.setdefault(pose, copy.deepcopy(spec))
    if config_path:
        raw = json.loads(Path(config_path).expanduser().read_text())
        if not isinstance(raw, dict):
            raise ValueError("Gesture config JSON must be an object mapping pose names to actions")
        for pose, spec in raw.items():
            if not spec:
                actions.pop(pose, None)
                continue
            if isinstance(spec, str):
                cur = actions.get(pose, {})
                actions[pose] = {
                    "label": cur.get("label", pose),
                    "kind": "scene",
                    "target": spec,
                }
            elif isinstance(spec, dict):
                cur = actions.get(pose, {"label": pose, "kind": "scene", "target": ""})
                merged = {**cur, **spec}
                if merged.get("kind") not in VALID_ACTION_KINDS:
                    raise ValueError(f"Unsupported gesture action kind for {pose!r}: {merged.get('kind')!r}")
                if merged.get("kind") == "camera":
                    for field in ("scene", "target", "camera_group"):
                        if not str(merged.get(field, "")).strip():
                            raise ValueError(f"Camera action {pose!r} requires {field}")
                actions[pose] = merged
            else:
                raise ValueError(f"Invalid config entry for {pose!r}")
    if scenes_only:
        actions = {k: v for k, v in actions.items() if v.get("kind") in ("scene", "camera")}
    return actions


def action_summary(action):
    kind = action.get("kind", "scene")
    target = action.get("target", "")
    if kind == "scene":
        return target
    if kind == "camera":
        return f"{action.get('scene', '')}/{target}"
    if kind == "marker":
        return "marker"
    if kind == "clip":
        return "clip"
    if kind == "tess":
        return f"tess ({target})" if target and target != "Tess Reaction" else "tess"
    if kind == "light_scene":
        return f"lights:{target}"
    if kind == "light_alert":
        return f"alert:{target}"
    return target or kind


def action_allowed_in_active_scene(action, active_scene):
    """Camera actions require their named scene; unknown scenes remain available for dry-run setup."""
    return (
        action.get("kind", "scene") != "camera"
        or active_scene is None
        or action.get("scene") == active_scene
    )


def camera_group_sources(actions, action):
    """Return unique source names in the action's scene + camera_group, preserving config order."""
    scene = action.get("scene", "")
    group = action.get("camera_group", "")
    sources = []
    for candidate in actions.values():
        if (
            candidate.get("kind") == "camera"
            and candidate.get("scene", "") == scene
            and candidate.get("camera_group", "") == group
        ):
            source = str(candidate.get("target", "")).strip()
            if source and source not in sources:
                sources.append(source)
    target = str(action.get("target", "")).strip()
    if target and target not in sources:
        sources.append(target)
    return tuple(sources)


def required_hold_seconds(action_or_scene, hold_seconds, ending_hold_seconds):
    """Assign longer holds to destructive/accidental-prone actions like Ending, clip, and marker."""
    if isinstance(action_or_scene, dict):
        if action_or_scene.get("hold") is not None:
            return max(0.05, float(action_or_scene["hold"]))
        kind = action_or_scene.get("kind", "scene")
        target = action_or_scene.get("target", "")
    else:
        kind = "scene"
        target = str(action_or_scene or "")

    if kind == "scene" and target == "Ending":
        return max(hold_seconds, ending_hold_seconds)
    if kind == "clip":
        return max(hold_seconds, DEFAULT_CLIP_HOLD_SECONDS)
    if kind == "marker":
        return max(hold_seconds, DEFAULT_MARKER_HOLD_SECONDS)
    if kind == "tess":
        return max(hold_seconds, DEFAULT_TESS_HOLD_SECONDS)
    return hold_seconds


def max_wrist_drift(action):
    """Return wrist-drift radius guard for steady-hold gestures, or None if not enforced."""
    kind = action.get("kind", "scene")
    target = action.get("target", "")
    if kind == "scene" and target == "Ending":
        return ENDING_MAX_WRIST_DRIFT
    if kind == "clip":
        return CLIP_MAX_WRIST_DRIFT
    if kind in ("marker", "tess"):
        return ENDING_MAX_WRIST_DRIFT
    return None


def _dist(a, b):
    # Euclidean distance sqrt(dx^2 + dy^2) in 2D; math.hypot avoids overflow/underflow.
    return math.hypot(a[0] - b[0], a[1] - b[1])


def _cos(a, b, c):
    # Cosine of the turn angle at joint `b` between segments a->b and b->c.
    # Using the dot product: cos(theta) = (v1 . v2) / (|v1| * |v2|).
    # +1.0 = perfectly straight finger, 0.0 = 90-degree bend, -1.0 = folded back.
    v1x, v1y = b[0] - a[0], b[1] - a[1]
    v2x, v2y = c[0] - b[0], c[1] - b[1]
    n1 = math.hypot(v1x, v1y)
    n2 = math.hypot(v2x, v2y)
    if n1 < 1e-6 or n2 < 1e-6:
        return 0.0
    return (v1x * v2x + v1y * v2y) / (n1 * n2)


def _eval_finger(pts, joint_tuple, palm_len):
    # Each finger has 4 MediaPipe landmarks: MCP (knuckle), PIP (middle), DIP (upper), TIP.
    mcp_i, pip_i, dip_i, tip_i = joint_tuple
    wrist, mcp, pip, dip, tip = pts[0], pts[mcp_i], pts[pip_i], pts[dip_i], pts[tip_i]
    # Measure distances relative to both the wrist and knuckle so checks stay scale-invariant
    # whether your hand is close to the webcam or farther away.
    d_tip_w = _dist(tip, wrist)
    d_dip_w = _dist(dip, wrist)
    d_pip_w = _dist(pip, wrist)
    d_tip_m = _dist(tip, mcp)
    d_pip_m = _dist(pip, mcp)
    straight = _cos(mcp, pip, tip)

    # A finger counts as extended only if its tip is farther out than its inner joints,
    # spans at least 40% of palm length from the knuckle, and is reasonably straight (cos > 0.55 => < ~56 deg bend).
    ext_geom = (
        (d_tip_w > d_dip_w)
        and (d_tip_w > d_pip_w * 1.06)
        and (d_tip_m > d_pip_m * 1.42)
        and (d_tip_m > palm_len * 0.40)
        and (straight > 0.55)
    )
    # In image coordinates y=0 is the TOP of the frame, so (mcp.y - tip.y) > 0 means pointing UP.
    up_dy = (mcp[1] - tip[1]) / palm_len
    # Curled is stricter than simply `not ext_geom` so half-bent fingers fall into a dead zone.
    curled = (not ext_geom) and (d_tip_w <= d_pip_w * 1.15) and (d_tip_m <= d_pip_m * 1.50)
    return ext_geom, curled, up_dy


def fingers_up_4(lm, aspect=DEFAULT_DETECT_ASPECT):
    """
    Isotropic 4-finger extension bitmask: (index, middle, ring, pinky).
    Ignores the thumb completely so thumb drift or handedness flips never break triggers.
    """
    if not lm or len(lm) < 21:
        return (0, 0, 0, 0)
    pts = [(p.x * aspect, p.y) for p in lm]
    palm_len = _dist(pts[0], pts[9])
    if palm_len < MIN_PALM_LEN:
        return (0, 0, 0, 0)
    bits = []
    for joint in FINGER_JOINTS:
        ext_geom, _, up_dy = _eval_finger(pts, joint, palm_len)
        bits.append(1 if (ext_geom and up_dy > 0.12) else 0)
    return tuple(bits)


def classify_gesture(lm, aspect=DEFAULT_DETECT_ASPECT):
    """
    Classify 21 MediaPipe hand landmarks into canonical pose names:
      1-finger, 2-fingers, 3-fingers, 3-fingers-ok, open-palm,
      shaka (BRB), thumbs-up (marker), fist (clip), rock-on (Tess).
    Uses isotropic (aspect-scaled) coordinates and palm-length ratios so
    tilted poses like Shaka stay reliable while hanging/resting hands are ignored.
    """
    if not lm or len(lm) < 21:
        return GestureClassification(None, None, False, None, 0.0)

    # MediaPipe outputs normalized [0, 1] x and y. On a 16:9 frame, 0.1 in x is wider in pixels
    # than 0.1 in y, so multiplying x by `aspect` restores isotropic (true-shape) distances/angles.
    pts = [(p.x * aspect, p.y) for p in lm]
    # Wrist (0) to middle-finger knuckle (9) is our rigid reference ruler to normalize hand size.
    palm_len = _dist(pts[0], pts[9])
    if palm_len < MIN_PALM_LEN:
        # Ignore tiny/distant background hands where landmark noise dominates.
        return GestureClassification(None, None, False, None, palm_len)

    # Positive when fingers/knuckles sit above the wrist; rejects relaxed downward-hanging hands.
    palm_upright = (pts[0][1] - pts[9][1]) / palm_len
    evals = [_eval_finger(pts, j, palm_len) for j in FINGER_JOINTS]
    ext_geoms = [e[0] for e in evals]
    curleds = [e[1] for e in evals]
    up_dys = [e[2] for e in evals]
    up_bits = tuple(1 if (ext and up > 0.12) else 0 for ext, _, up in evals)
    # Directional pointing needs a direction-independent gate: horizontal points rarely satisfy
    # the upright "1-finger" up_dy check, but still require one extended index and three curled fingers.
    pointing_ok = ext_geoms[0] and all(curleds[1:])

    # Thumb evaluation: uses landmarks 2 (MCP), 3 (IP), 4 (TIP) against index/middle/pinky knuckles
    # so detection works identically for left and right hands without checking handedness.
    tmcp, tip_j, ttip = pts[2], pts[3], pts[4]
    imcp, ipip, mpip, pmcp = pts[5], pts[6], pts[10], pts[17]
    th_straight = _cos(tmcp, tip_j, ttip)
    d_ttip_tmcp = _dist(ttip, tmcp)
    d_ttip_imcp = _dist(ttip, imcp)
    d_ttip_pmcp = _dist(ttip, pmcp)
    d_ttip_ipip = _dist(ttip, ipip)
    d_ttip_mpip = _dist(ttip, mpip)

    # Extended thumb: straight enough and clearly separated from the pinky/index side of the palm.
    thumb_out = (
        (th_straight > 0.45)
        and (d_ttip_tmcp > 0.50 * palm_len)
        and (d_ttip_pmcp > 0.78 * palm_len)
        and ((d_ttip_imcp > 0.52 * palm_len) or ((imcp[1] - ttip[1]) > 0.18 * palm_len))
    )
    # Tucked thumb (used to distinguish a closed fist from thumbs-up or relaxed hand).
    thumb_tucked = (not thumb_out) and ((imcp[1] - ttip[1]) < 0.12 * palm_len) and (
        (d_ttip_imcp < 0.68 * palm_len)
        or (d_ttip_ipip < 0.58 * palm_len)
        or (d_ttip_mpip < 0.58 * palm_len)
        or (d_ttip_pmcp < 0.85 * palm_len)
    )
    # Compare vertical vs horizontal thumb vector to classify up/down/side (note -dy = upward).
    dx, dy = ttip[0] - tmcp[0], ttip[1] - tmcp[1]
    if thumb_out and (-dy > abs(dx) * 0.85):
        thumb_dir = "up"
    elif thumb_out and (dy > abs(dx) * 0.85):
        thumb_dir = "down"
    elif thumb_out:
        thumb_dir = "side"
    elif thumb_tucked:
        thumb_dir = "tucked"
    else:
        thumb_dir = "neutral"

    # 1. Shaka / Hang loose (thumb + pinky extended, index/middle/ring curled, tilt-tolerant)
    if (
        curleds[0] and curleds[1] and curleds[2]
        and ext_geoms[3] and up_dys[3] > -0.35
        and thumb_out
        and _dist(ttip, pts[20]) > 1.0 * palm_len
        and palm_upright > -0.35
    ):
        return GestureClassification("shaka", (0, 0, 0, 1), thumb_out, thumb_dir, palm_len)

    # 2. Thumbs Up (4 fingers curled, thumb extended straight up)
    if all(curleds) and thumb_dir == "up" and (imcp[1] - ttip[1]) > 0.12 * palm_len:
        return GestureClassification("thumbs-up", (0, 0, 0, 0), thumb_out, thumb_dir, palm_len)

    # 3. Closed Fist (4 fingers curled, thumb tucked, hand upright)
    if all(curleds) and thumb_tucked and palm_upright > 0.30:
        return GestureClassification("fist", (0, 0, 0, 0), thumb_out, thumb_dir, palm_len)

    # 4. Rock-on / ILY (index + pinky extended, middle/ring curled, hand upright)
    if (
        ext_geoms[0] and up_dys[0] > 0.12
        and curleds[1] and curleds[2]
        and ext_geoms[3] and up_dys[3] > -0.10
        and palm_upright > 0.25
    ):
        return GestureClassification("rock-on", (1, 0, 0, 1), thumb_out, thumb_dir, palm_len)

    # 5. Upright counting poses (thumb ignored)
    if palm_upright > 0.25:
        pose_by_bits = {
            (1, 0, 0, 0): "1-finger",
            (1, 1, 0, 0): "2-fingers",
            (1, 1, 1, 0): "3-fingers",
            (0, 1, 1, 1): "3-fingers-ok",
            (1, 1, 1, 1): "open-palm",
        }
        pose = pose_by_bits.get(up_bits)
        if pose is not None:
            return GestureClassification(
                pose, up_bits, thumb_out, thumb_dir, palm_len, pointing_ok=pointing_ok
            )

    return GestureClassification(
        None, up_bits, thumb_out, thumb_dir, palm_len, pointing_ok=pointing_ok
    )


@dataclass(frozen=True)
class PointingRay:
    """Palm-normalized index MCP -> tip ray in a consistent physical-camera coordinate system."""

    dx: float
    dy: float
    dz: float
    angle_deg: float


def compute_pointing_ray(lm, aspect=DEFAULT_DETECT_ASPECT, mirrored=False):
    """Compute a 3D index-finger ray; angle uses atan2(dy, dx), depth is normalized dz."""
    if not lm or len(lm) < 21:
        return None
    palm_len = math.hypot((lm[9].x - lm[0].x) * aspect, lm[9].y - lm[0].y)
    if palm_len < MIN_PALM_LEN:
        return None

    mcp, tip = lm[5], lm[8]
    inv_palm = 1.0 / palm_len
    dx = (tip.x - mcp.x) * aspect * inv_palm
    dy = (tip.y - mcp.y) * inv_palm
    # MediaPipe z is relative depth in roughly image-width units, matching gesture_ml.py.
    dz = (float(getattr(tip, "z", 0.0)) - float(getattr(mcp, "z", 0.0))) * inv_palm
    if mirrored:
        # Frames are flipped before inference by default; restore physical left/right direction.
        dx = -dx
    if math.sqrt(dx * dx + dy * dy + dz * dz) < 1e-6:
        return None
    return PointingRay(dx, dy, dz, math.degrees(math.atan2(dy, dx)))


def _angle_distance_deg(a, b):
    """Shortest circular distance between two degree angles (0..180)."""
    return abs((a - b + 180.0) % 360.0 - 180.0)


@dataclass(frozen=True)
class PointingZone:
    """One angular/depth region mapped to an existing OBS scene or camera action."""

    pose: str
    target: str
    angle_deg: float | None
    tolerance_deg: float
    min_depth: float
    max_depth: float
    kind: str = "scene"
    scene: str | None = None

    @classmethod
    def from_action(cls, pose, action):
        kind = action.get("kind", "scene")
        if kind not in ("scene", "camera"):
            raise ValueError(f"Pointing action {pose!r} must be a scene or camera action")
        if kind == "camera":
            for field in ("scene", "camera_group"):
                if not str(action.get(field, "")).strip():
                    raise ValueError(f"Camera action {pose!r} requires {field}")
        target = str(action.get("target", "")).strip()
        if not target:
            raise ValueError(f"Pointing action {pose!r} requires an OBS scene or source target")
        spec = action.get("pointing")
        if not isinstance(spec, dict):
            raise ValueError(f"Pointing action {pose!r} requires a pointing object")

        raw_angle = spec.get("angle_deg")
        angle = None if raw_angle is None else float(raw_angle)
        if angle is not None and not math.isfinite(angle):
            raise ValueError(f"Pointing action {pose!r} angle_deg must be finite or null")
        tolerance = float(spec.get("tolerance_deg", 25.0))
        if not math.isfinite(tolerance) or not 0.0 < tolerance <= 180.0:
            raise ValueError(f"Pointing action {pose!r} tolerance_deg must be in (0, 180]")

        depth = spec.get("depth", [-math.inf, math.inf])
        if not isinstance(depth, (list, tuple)) or len(depth) != 2:
            raise ValueError(f"Pointing action {pose!r} depth must be [minimum, maximum]")
        min_depth, max_depth = (float(v) for v in depth)
        if math.isnan(min_depth) or math.isnan(max_depth) or min_depth > max_depth:
            raise ValueError(f"Pointing action {pose!r} depth requires minimum <= maximum")
        return cls(
            pose=pose,
            target=target,
            angle_deg=angle,
            tolerance_deg=tolerance,
            min_depth=min_depth,
            max_depth=max_depth,
            kind=kind,
            scene=(str(action.get("scene", "")).strip() or None) if kind == "camera" else None,
        )

    def is_available_in_scene(self, active_scene):
        """Scope camera zones to their OBS scene without restricting whole-scene pointing actions."""
        return self.kind != "camera" or active_scene is None or self.scene == active_scene

    def matches(self, ray):
        if ray is None or not self.min_depth <= ray.dz <= self.max_depth:
            return False
        if self.angle_deg is None:
            # A depth-only zone remains usable when the XY angle is nearly degenerate.
            return True
        if math.hypot(ray.dx, ray.dy) < 1e-6:
            return False
        return _angle_distance_deg(ray.angle_deg, self.angle_deg) <= self.tolerance_deg


class DirectionalPointingMapper:
    """Match an index-finger ray to configured scene/camera actions in JSON insertion order."""

    def __init__(self, zones):
        self.zones = tuple(zones)
        self.pose_names = frozenset(zone.pose for zone in self.zones)

    @classmethod
    def from_actions(cls, actions):
        zones = [
            PointingZone.from_action(pose, action)
            for pose, action in actions.items()
            if action.get("pointing") is not None
        ]
        return cls(zones) if zones else None

    def for_active_scene(self, active_scene):
        """Return zones eligible in the active scene, or None when pointing should not intercept poses."""
        zones = tuple(zone for zone in self.zones if zone.is_available_in_scene(active_scene))
        if len(zones) == len(self.zones):
            return self
        return DirectionalPointingMapper(zones) if zones else None

    def match(self, ray):
        for zone in self.zones:
            if zone.matches(ray):
                return zone.pose
        return None

    def map(self, lm, aspect=DEFAULT_DETECT_ASPECT, mirrored=False):
        return self.match(compute_pointing_ray(lm, aspect=aspect, mirrored=mirrored))


def pointing_allowed(classification, pointing_poses, ml_label=None, ml_override=False):
    """Use a confident MLP pointing class as the gate, otherwise use rule-based finger geometry."""
    if ml_override:
        return ml_label == "1-finger" or ml_label in pointing_poses
    return bool(classification and classification.pointing_ok)


def map_pointing_pose(
    raw_pose,
    pointing_mapper,
    classification,
    lm,
    in_zone,
    ml_label,
    ml_override,
    active_scene,
    aspect=DEFAULT_DETECT_ASPECT,
    mirrored=False,
):
    """Return (pose, ray), preserving the classifier pose when no scene-eligible zones exist."""
    active_mapper = (
        pointing_mapper.for_active_scene(active_scene) if pointing_mapper is not None else None
    )
    if (
        active_mapper is None
        or lm is None
        or not in_zone
        or not pointing_allowed(classification, active_mapper.pose_names, ml_label, ml_override)
    ):
        return raw_pose, None
    pointing_ray = compute_pointing_ray(lm, aspect=aspect, mirrored=mirrored)
    return active_mapper.match(pointing_ray), pointing_ray


def pick_tess_reaction(action_target, index=None):
    """Return (anim, text) for a Tess reaction action."""
    if action_target and ":" in action_target and action_target != "Tess Reaction":
        anim, text = action_target.split(":", 1)
        return anim.strip().lower() or "wave", text.strip() or "MEOW!"
    if index is not None:
        return TESS_REACTIONS[index % len(TESS_REACTIONS)]
    return random.choice(TESS_REACTIONS)


def parse_roi(raw):
    """Parse 'x1,y1,x2,y2' normalized trigger-zone coordinates in [0.0, 1.0], or return None."""
    if not raw:
        return None
    parts = [float(p.strip()) for p in str(raw).split(",")]
    if len(parts) != 4:
        raise ValueError("ROI must have 4 comma-separated floats: x1,y1,x2,y2")
    x1, y1, x2, y2 = (max(0.0, min(1.0, v)) for v in parts)
    if x2 <= x1 or y2 <= y1:
        raise ValueError("ROI requires x2 > x1 and y2 > y1")
    return (x1, y1, x2, y2)


def hand_in_roi(lm, roi):
    """Check whether the palm center (midpoint of wrist 0 and middle knuckle 9) is inside the ROI."""
    if roi is None or not lm or len(lm) < 10:
        return True
    cx = 0.5 * (lm[0].x + lm[9].x)
    cy = 0.5 * (lm[0].y + lm[9].y)
    x1, y1, x2, y2 = roi
    return (x1 <= cx <= x2) and (y1 <= cy <= y2)


class PoseSmoother:
    """
    Temporal majority-vote filter over the last N frame classifications.
    Suppresses single-frame MediaPipe landmark flickers without adding hold latency.
    """

    def __init__(self, window=3):
        self.window = max(1, int(window))
        self._buf = deque(maxlen=self.window)

    def update(self, pose):
        if self.window <= 1:
            return pose
        self._buf.append(pose)
        if len(self._buf) < self.window:
            return pose
        # Only emit a pose if it holds a strict majority (> N/2) of the sliding window.
        top_pose, count = Counter(self._buf).most_common(1)[0]
        return top_pose if count > (self.window // 2) else None

    def reset(self):
        self._buf.clear()


class DynamicGestureTracker:
    """
    Tracks a short sliding window of wrist positions + thumb-index pinch ratio to detect
    motion gestures (`swipe-left`, `swipe-right`) and report continuous `pinch_ratio`.
    """

    def __init__(self, window=15, min_dx=0.28, max_dy=0.14, min_dt=0.14, max_dt=0.60, refractory=0.9):
        self._pts = deque(maxlen=max(4, int(window)))
        self.min_dx = float(min_dx)
        self.max_dy = float(max_dy)
        self.min_dt = float(min_dt)
        self.max_dt = float(max_dt)
        self.refractory = float(refractory)
        self._cooldown_until = 0.0
        self.pinch_ratio = None  # thumb-tip to index-tip distance normalized by palm_len

    def reset(self):
        self._pts.clear()
        self.pinch_ratio = None

    def update(self, lm, now, aspect=DEFAULT_DETECT_ASPECT):
        """Ingest current landmarks; return 'swipe-left', 'swipe-right', or None."""
        if not lm or len(lm) < 21:
            self.reset()
            return None
        # Compute scale-invariant pinch distance (thumb tip 4 vs index tip 8 divided by palm_len).
        wx, wy = lm[0].x * aspect, lm[0].y
        mx, my = lm[9].x * aspect, lm[9].y
        palm_len = math.hypot(mx - wx, my - wy)
        if palm_len >= MIN_PALM_LEN:
            d_pinch = math.hypot((lm[4].x - lm[8].x) * aspect, lm[4].y - lm[8].y)
            self.pinch_ratio = round(d_pinch / palm_len, 3)
        else:
            self.pinch_ratio = None

        self._pts.append((now, lm[0].x, lm[0].y))
        if now < self._cooldown_until or len(self._pts) < 4:
            return None

        # Scan backward from newest sample to find a clean horizontal swipe within [min_dt, max_dt].
        t_now, x_now, y_now = self._pts[-1]
        for t_old, x_old, y_old in self._pts:
            dt = t_now - t_old
            if dt < self.min_dt or dt > self.max_dt:
                continue
            dx = x_now - x_old
            dy = y_now - y_old
            if abs(dx) >= self.min_dx and abs(dy) <= self.max_dy:
                self._pts.clear()
                self._cooldown_until = now + self.refractory
                return "swipe-right" if dx > 0 else "swipe-left"
        return None


class MJPEGDebugServer:
    """
    Zero-dependency headless MJPEG debug server (stdlib ThreadingHTTPServer).
    Lets you inspect Jetson landmarks, ROI box, and FPS from any browser on your LAN
    on the configured port with zero JPEG encoding cost when nobody is viewing.
    """

    _INDEX_HTML = (
        b"<!doctype html><html><head><meta charset='utf-8'><title>Gesture Debug</title>"
        b"<style>body{margin:0;background:#0e0b1a;color:#e6e0ff;font:14px monospace;"
        b"display:flex;flex-direction:column;align-items:center;padding:12px}"
        b"img{max-width:100%;border:2px solid #3ce6ff;border-radius:6px}</style></head>"
        b"<body><h3>OBS Gesture Watcher (Live Debug Stream)</h3>"
        b"<img src='/stream.mjpg' alt='live stream'></body></html>"
    )

    def __init__(self, port, host="0.0.0.0"):
        self.port = int(port)
        self.host = host
        self._lock = threading.Lock()
        self._cond = threading.Condition(self._lock)
        self._jpeg = None
        self._seq = 0
        self._clients = 0
        self._stopping = False
        self._server = None
        self._thread = None

    @property
    def has_clients(self):
        # Main loop checks this before calling draw_preview() + cv2.imencode() to save CPU.
        with self._lock:
            return self._clients > 0

    def push_jpeg(self, jpeg_bytes):
        with self._cond:
            self._jpeg = jpeg_bytes
            self._seq += 1
            self._cond.notify_all()

    def start(self):
        parent = self

        class _Handler(BaseHTTPRequestHandler):
            def log_message(self, fmt, *args):  # quiet per-request stdout noise
                return

            def do_GET(self):
                if self.path in ("/", "/index.html"):
                    self.send_response(200)
                    self.send_header("Content-Type", "text/html; charset=utf-8")
                    self.send_header("Content-Length", str(len(parent._INDEX_HTML)))
                    self.end_headers()
                    self.wfile.write(parent._INDEX_HTML)
                    return
                if self.path != "/stream.mjpg":
                    self.send_error(404)
                    return
                self.send_response(200)
                self.send_header("Cache-Control", "no-store")
                self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
                self.end_headers()
                with parent._lock:
                    parent._clients += 1
                last_seq = -1
                try:
                    while not parent._stopping:
                        with parent._cond:
                            if parent._seq == last_seq:
                                parent._cond.wait(timeout=0.5)
                            if parent._stopping or parent._jpeg is None or parent._seq == last_seq:
                                continue
                            frame_bytes = parent._jpeg
                            last_seq = parent._seq
                        header = (
                            b"--frame\r\nContent-Type: image/jpeg\r\n"
                            + f"Content-Length: {len(frame_bytes)}\r\n\r\n".encode("ascii")
                        )
                        self.wfile.write(header + frame_bytes + b"\r\n")
                        self.wfile.flush()
                except (BrokenPipeError, ConnectionResetError, OSError):
                    pass
                finally:
                    with parent._lock:
                        parent._clients = max(0, parent._clients - 1)

        self._server = ThreadingHTTPServer((self.host, self.port), _Handler)
        self._server.daemon_threads = True
        self._thread = threading.Thread(target=self._server.serve_forever, name="mjpeg-debug", daemon=True)
        self._thread.start()
        return self

    def close(self):
        self._stopping = True
        with self._cond:
            self._cond.notify_all()
        if self._server is not None:
            try:
                self._server.shutdown()
                self._server.server_close()
            except Exception:
                pass


class LatestFrameCapture:
    """
    Low-latency OpenCV webcam reader.
    Requests a small capture resolution + buffer size 1 and continuously drains
    frames on a background thread so inference always sees the freshest frame
    (skipping any queued frames instead of accumulating latency).
    """

    def __init__(self, cam_index, width=DEFAULT_CAM_WIDTH, height=DEFAULT_CAM_HEIGHT, fps=DEFAULT_CAM_FPS):
        import cv2
        self._cv2 = cv2
        self.cam_index = cam_index
        self.width = width
        self.height = height
        self.fps = fps
        self.cap = self._open()
        self._lock = threading.Lock()
        self._cond = threading.Condition(self._lock)
        self._frame = None
        self._frame_id = 0
        self._frame_ts = 0.0
        self._read_ms = 0.0
        self._skipped_total = 0
        self._stopping = False
        self._thread = None

        self.actual_width = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        self.actual_height = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        self.actual_fps = float(self.cap.get(cv2.CAP_PROP_FPS) or 0.0)
        self.backend = self.cap.getBackendName() if hasattr(self.cap, "getBackendName") else "unknown"

    def _open(self):
        cv2 = self._cv2
        cap = None
        if sys.platform.startswith("linux"):
            # On Jetson/Linux, Video4Linux2 (V4L2) gives direct, low-latency USB webcam access.
            cap = cv2.VideoCapture(self.cam_index, cv2.CAP_V4L2)
            if not cap.isOpened():
                cap.release()
                cap = None
        if cap is None:
            cap = cv2.VideoCapture(self.cam_index)
        if not cap.isOpened():
            raise RuntimeError(f"Could not open camera index {self.cam_index}")

        # Keep OpenCV's internal driver queue at 1 frame to minimize capture-to-inference lag.
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        if sys.platform.startswith("linux"):
            # Request hardware-compressed MJPG over USB; raw YUYV often caps USB cams at 5-15 FPS.
            cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        if self.width > 0:
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
        if self.height > 0:
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
        if self.fps > 0:
            cap.set(cv2.CAP_PROP_FPS, self.fps)
        return cap

    def start(self):
        # Daemon thread exits automatically if the main process terminates.
        self._thread = threading.Thread(target=self._reader_loop, name="cam-reader", daemon=True)
        self._thread.start()
        return self

    def _reopen(self):
        """Release a dead camera handle and try reopening (handles USB webcam hot-plugs)."""
        try:
            if self.cap is not None:
                self.cap.release()
        except Exception:
            pass
        self.cap = None
        if sys.platform.startswith("linux") and not os.path.exists(f"/dev/video{self.cam_index}"):
            return False
        try:
            self.cap = self._open()
            log(f"Camera index {self.cam_index} reconnected ({self.cap.get(self._cv2.CAP_PROP_FRAME_WIDTH):.0f}x{self.cap.get(self._cv2.CAP_PROP_FRAME_HEIGHT):.0f})")
            return True
        except Exception:
            return False

    def _reader_loop(self):
        # Producer thread: continuously pulls frames from the webcam and overwrites `self._frame`
        # (dropping older unread frames instead of queueing them, so inference never falls behind).
        consecutive_misses = 0
        reconnecting_logged = False
        while not self._stopping:
            if self.cap is None:
                if self._reopen():
                    consecutive_misses = 0
                    reconnecting_logged = False
                else:
                    time.sleep(1.5)
                continue
            t0 = time.perf_counter()
            ok, frame = self.cap.read()
            t1 = time.perf_counter()
            if not ok or frame is None:
                consecutive_misses += 1
                # After 30 consecutive failed reads (~0.3s), treat the USB handle as disconnected
                # and enter self-healing reconnect mode instead of spinning forever on a dead handle.
                if consecutive_misses >= 30:
                    if not reconnecting_logged:
                        log(f"Camera index {self.cam_index} lost signal; attempting auto-reconnect...")
                        reconnecting_logged = True
                    self._reopen()
                    consecutive_misses = 0
                    time.sleep(1.0)
                else:
                    time.sleep(0.01)
                continue
            consecutive_misses = 0
            with self._cond:
                if self._frame is not None:
                    self._skipped_total += 1
                self._frame = frame
                self._frame_id += 1
                self._frame_ts = t1
                self._read_ms = (t1 - t0) * 1000.0
                self._cond.notify()  # Wake up the main inference thread if it is waiting.

    def read_latest(self, timeout=0.5):
        """Return (frame, frame_ts, skipped_total, read_ms) or (None, ...) on timeout."""
        # Consumer side: blocks on the Condition variable until a fresh frame arrives, then claims it.
        with self._cond:
            if self._frame is None:
                self._cond.wait(timeout=timeout)
            if self._frame is None:
                return None, 0.0, self._skipped_total, 0.0
            frame = self._frame
            self._frame = None
            return frame, self._frame_ts, self._skipped_total, self._read_ms

    def close(self):
        self._stopping = True
        with self._cond:
            self._cond.notify_all()
        if self._thread is not None:
            self._thread.join(timeout=1.0)
        try:
            self.cap.release()
        except Exception:
            pass


class SharedCooldownFile:
    """
    Optional cross-process cooldown lock file shared with an external scene router
    when running locally without an HTTP control server.
    """

    def __init__(self, path):
        self.path = Path(path) if path else None

    def check_remaining(self, cooldown_seconds):
        if self.path is None or cooldown_seconds <= 0:
            return 0.0, None
        try:
            data = json.loads(self.path.read_text())
            age = time.time() - float(data.get("t", 0.0))
            if 0.0 <= age < cooldown_seconds:
                return cooldown_seconds - age, data.get("source")
        except (OSError, ValueError, TypeError):
            pass
        return 0.0, None

    def record(self, source, scene):
        if self.path is None:
            return
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            lock_path = self.path.with_suffix(".lock")
            with open(lock_path, "a+") as lf:
                # Exclusive OS file lock (flock) serializes concurrent writes from voice + gesture.
                if fcntl is not None:
                    fcntl.flock(lf.fileno(), fcntl.LOCK_EX)
                try:
                    # Atomic write pattern: write to .tmp then rename over the target so readers
                    # never observe a half-written JSON file.
                    tmp = self.path.with_suffix(".tmp")
                    tmp.write_text(json.dumps({"t": time.time(), "source": source, "scene": scene}))
                    tmp.replace(self.path)
                finally:
                    if fcntl is not None:
                        fcntl.flock(lf.fileno(), fcntl.LOCK_UN)
        except OSError:
            pass


class DirectOBSBackend:
    """Direct obsws-python backend with reconnect, scene switching, and camera-source switching."""

    def __init__(self, host, port, password, cooldown_file=None, source_name="gesture"):
        self.host = host
        self.port = port
        self.password = password
        self.cooldown_file = SharedCooldownFile(cooldown_file)
        self.source_name = source_name
        self._client = None
        self.active_scene = None
        logging.getLogger("obsws_python").setLevel(logging.CRITICAL)

    def _connect(self):
        import obsws_python as obs
        hosts = [self.host] if self.host not in ("127.0.0.1", "[::1]") else ["127.0.0.1", "[::1]"]
        last_err = None
        for h in hosts:
            try:
                cl = obs.ReqClient(host=h, port=self.port, password=self.password, timeout=3)
                self._client = cl
                return cl
            except Exception as e:
                last_err = e
        raise ConnectionError(f"Could not connect to OBS at {self.host}:{self.port} ({last_err})")

    def _call(self, fn):
        if self._client is None:
            self._connect()
        try:
            return fn(self._client)
        except Exception:
            self.close()
            self._connect()
            return fn(self._client)

    def get_active_scene(self):
        resp = self._call(lambda c: c.get_current_program_scene())
        name = getattr(resp, "scene_name", None) or getattr(resp, "current_program_scene_name", None)
        self.active_scene = name
        return name

    def switch_scene(self, scene, gesture_label, cooldown_seconds, dry_run=False):
        rem, last_src = self.cooldown_file.check_remaining(cooldown_seconds)
        if rem > 0:
            return {
                "ok": True,
                "switched": False,
                "skipped": "cooldown",
                "scene": scene,
                "active_scene": self.active_scene,
                "cooldown_remaining": round(rem, 2),
                "last_source": last_src,
            }

        if dry_run:
            return {"ok": True, "switched": False, "skipped": "dry_run", "scene": scene}

        try:
            active = self.get_active_scene()
            if active == scene:
                return {
                    "ok": True,
                    "switched": False,
                    "skipped": "already_active",
                    "scene": scene,
                    "active_scene": active,
                }
            self._call(lambda c: c.set_current_program_scene(scene))
            self.active_scene = scene
            self.cooldown_file.record(self.source_name, scene)
            return {
                "ok": True,
                "switched": True,
                "skipped": None,
                "scene": scene,
                "active_scene": scene,
            }
        except Exception as e:
            return {"ok": False, "switched": False, "skipped": None, "scene": scene, "error": str(e)}

    def switch_camera(
        self,
        scene,
        target,
        sources,
        camera_group,
        gesture_label,
        cooldown_seconds,
        dry_run=False,
    ):
        """Enable one camera source and disable its siblings without changing the OBS scene."""
        sources = tuple(dict.fromkeys(str(s).strip() for s in sources if str(s).strip()))
        if target not in sources:
            sources += (target,)
        rem, last_src = self.cooldown_file.check_remaining(cooldown_seconds)
        if rem > 0:
            return {
                "ok": True,
                "switched": False,
                "skipped": "cooldown",
                "scene": scene,
                "target": target,
                "cooldown_remaining": round(rem, 2),
                "last_source": last_src,
            }
        if dry_run:
            return {
                "ok": True,
                "switched": False,
                "skipped": "dry_run",
                "scene": scene,
                "target": target,
                "sources": sources,
                "camera_group": camera_group,
            }

        try:
            # Resolve every ID before changing visibility so a typo cannot blank the scene halfway through.
            item_ids = {}
            for source in sources:
                resp = self._call(lambda c, source=source: c.get_scene_item_id(scene, source))
                item_id = getattr(resp, "scene_item_id", None)
                if item_id is None and isinstance(resp, dict):
                    item_id = resp.get("scene_item_id")
                if item_id is None:
                    raise RuntimeError(f"OBS returned no scene item ID for {source!r} in {scene!r}")
                item_ids[source] = int(item_id)

            # Enable first so the selected feed is ready before other feeds are hidden.
            self._call(lambda c: c.set_scene_item_enabled(scene, item_ids[target], True))
            for source in sources:
                if source != target:
                    self._call(
                        lambda c, source=source: c.set_scene_item_enabled(
                            scene, item_ids[source], False
                        )
                    )
            self.cooldown_file.record(self.source_name, f"{scene}/{target}")
            return {
                "ok": True,
                "switched": True,
                "skipped": None,
                "scene": scene,
                "target": target,
                "sources": sources,
                "camera_group": camera_group,
            }
        except Exception as e:
            return {
                "ok": False,
                "switched": False,
                "skipped": None,
                "scene": scene,
                "target": target,
                "error": str(e),
            }

    def save_clip(self, gesture_label, cooldown_seconds, dry_run=False):
        if dry_run:
            return {"ok": True, "clipped": False, "skipped": "dry_run"}
        try:
            self._call(lambda c: c.save_replay_buffer())
            return {"ok": True, "clipped": True, "skipped": None}
        except Exception as e:
            return {"ok": False, "clipped": False, "skipped": None, "error": str(e)}

    def drop_marker(self, gesture_label, note="", dry_run=False):
        if dry_run:
            return {"ok": True, "logged": False, "skipped": "dry_run"}
        try:
            if str(REPO_ROOT) not in sys.path:
                sys.path.insert(0, str(REPO_ROOT))
            import stream_markers
            if self._client is None and self.password:
                try:
                    self._connect()
                except Exception:
                    pass
            entry = stream_markers.log_marker(obs_client=self._client, source=self.source_name, note=note)
            return {"ok": True, "logged": True, "entry": entry}
        except Exception as e:
            return {"ok": False, "logged": False, "error": str(e)}

    def trigger_tess(self, gesture_label, anim, text, dry_run=False):
        if dry_run:
            return {"ok": True, "tess": False, "skipped": "dry_run", "anim": anim, "text": text}
        return {"ok": False, "tess": False, "error": "control-url required for Tess"}

    def trigger_light(self, gesture_label, mode, target, dry_run=False):
        if dry_run:
            return {"ok": True, "triggered": False, "skipped": "dry_run", "mode": mode, "target": target}
        return {"ok": False, "triggered": False, "error": "control-url required for lights"}

    def close(self):
        if self._client is not None:
            try:
                self._client.disconnect()
            except Exception:
                pass
            self._client = None


class ControlRouterBackend:
    """
    Routes gesture triggers through an optional HTTP control server (/api/obs/scene,
    /api/obs/camera, /api/obs/clip, /api/marker, /api/cat/say, /api/gesture/light), sharing OBS
    credentials, active-scene sync, and cooldowns. Accepts comma-separated URLs
    for mDNS -> LAN IP failover, plus optional DirectOBSBackend fallback.
    """

    def __init__(self, control_url, token="", source_name="gesture", fallback=None):
        # Support comma-separated URLs so the Jetson automatically fails over to a
        # static LAN IP if mDNS (.local) resolution drops.
        urls = [u.strip().rstrip("/") for u in str(control_url).split(",") if u.strip()]
        self.control_urls = urls or [""]
        self.control_url = self.control_urls[0]
        self.token = token
        self.source_name = source_name
        self.fallback = fallback
        self.active_scene = None
        self.remote_paused = False
        self._hb_inflight = False

    def _candidate_urls(self):
        # Try the last known-good URL first, then any configured fallback URLs.
        return [self.control_url] + [u for u in self.control_urls if u != self.control_url]

    def _headers(self):
        headers = {"Content-Type": "application/json", "X-Panel": "1"}
        if self.token:
            headers["X-Control-Token"] = self.token
        return headers

    def _post_json(self, path, payload, timeout=2.5, fallback_fn=None):
        body = json.dumps(payload).encode("utf-8")
        last_err = None
        for base_url in self._candidate_urls():
            req = urllib.request.Request(
                f"{base_url}{path}",
                data=body,
                method="POST",
                headers=self._headers(),
            )
            try:
                with urllib.request.urlopen(req, timeout=timeout) as resp:
                    data = json.load(resp)
                self.control_url = base_url  # Remember whichever endpoint succeeded.
                if isinstance(data, dict) and data.get("active_scene"):
                    self.active_scene = data["active_scene"]
                return data
            except urllib.error.HTTPError as e:
                self.control_url = base_url
                try:
                    data = json.loads(e.read().decode("utf-8", errors="ignore"))
                    if isinstance(data, dict):
                        return data
                except ValueError:
                    pass
                return {"ok": False, "error": f"HTTP {e.code}"}
            except (OSError, ValueError) as e:
                last_err = e
                continue
        if fallback_fn is not None:
            res = fallback_fn()
            if isinstance(res, dict):
                if res.get("active_scene"):
                    self.active_scene = res["active_scene"]
                res["via"] = "direct_fallback"
            return res
        return {"ok": False, "error": f"router unreachable: {last_err}"}

    def sync_initial_state(self):
        """Fetch current OBS scene and pause flag from /api/state on startup (with URL failover)."""
        for base_url in self._candidate_urls():
            try:
                req = urllib.request.Request(f"{base_url}/api/state", method="GET")
                with urllib.request.urlopen(req, timeout=1.5) as resp:
                    data = json.load(resp)
                self.control_url = base_url
                g = data.get("gesture") if isinstance(data, dict) else None
                if isinstance(g, dict):
                    if g.get("active_scene"):
                        self.active_scene = g["active_scene"]
                    if "paused" in g:
                        self.remote_paused = bool(g["paused"])
                return
            except (OSError, ValueError):
                continue

    def send_heartbeat_async(self, payload):
        """Send non-blocking heartbeat to /api/gesture/heartbeat and pull live pause/scene state."""
        # Guard flag prevents piling up threads if the network/control panel is slow or offline.
        if self._hb_inflight:
            return
        self._hb_inflight = True
        body = json.dumps(payload).encode("utf-8")

        def _worker():
            # Run the HTTP POST on a background thread so network timeouts never stall webcam FPS.
            try:
                for base_url in self._candidate_urls():
                    try:
                        req = urllib.request.Request(
                            f"{base_url}/api/gesture/heartbeat",
                            data=body,
                            method="POST",
                            headers=self._headers(),
                        )
                        with urllib.request.urlopen(req, timeout=1.0) as resp:
                            data = json.load(resp)
                        self.control_url = base_url
                        # Piggyback control-panel state (paused flag + active OBS scene) on the heartbeat reply.
                        if isinstance(data, dict):
                            if "paused" in data:
                                self.remote_paused = bool(data["paused"])
                            if data.get("active_scene"):
                                self.active_scene = data["active_scene"]
                        break
                    except (OSError, ValueError):
                        continue
            finally:
                self._hb_inflight = False

        threading.Thread(target=_worker, daemon=True).start()

    def switch_scene(self, scene, gesture_label, cooldown_seconds, dry_run=False):
        if dry_run:
            return {"ok": True, "switched": False, "skipped": "dry_run", "scene": scene}
        fb = (
            (lambda: self.fallback.switch_scene(scene, gesture_label, cooldown_seconds, dry_run=False))
            if self.fallback is not None
            else None
        )
        return self._post_json(
            "/api/obs/scene",
            {
                "scene": scene,
                "source": self.source_name,
                "gesture": gesture_label,
                "cooldown": cooldown_seconds,
            },
            fallback_fn=fb,
        )

    def switch_camera(
        self,
        scene,
        target,
        sources,
        camera_group,
        gesture_label,
        cooldown_seconds,
        dry_run=False,
    ):
        sources = tuple(dict.fromkeys(str(s).strip() for s in sources if str(s).strip()))
        if target not in sources:
            sources += (target,)
        if dry_run:
            return {
                "ok": True,
                "switched": False,
                "skipped": "dry_run",
                "scene": scene,
                "target": target,
                "sources": sources,
                "camera_group": camera_group,
            }
        fb = (
            (
                lambda: self.fallback.switch_camera(
                    scene=scene,
                    target=target,
                    sources=sources,
                    camera_group=camera_group,
                    gesture_label=gesture_label,
                    cooldown_seconds=cooldown_seconds,
                    dry_run=False,
                )
            )
            if self.fallback is not None
            else None
        )
        res = self._post_json(
            "/api/obs/camera",
            {
                "scene": scene,
                "target": target,
                "sources": list(sources),
                "camera_group": camera_group,
                "source": self.source_name,
                "gesture": gesture_label,
                "cooldown": cooldown_seconds,
            },
            fallback_fn=fb,
        )
        # Older routers can coexist with a direct OBS fallback while /api/obs/camera is rolled out.
        if fb is not None and res.get("error") in ("HTTP 404", "HTTP 501"):
            res = fb()
            if isinstance(res, dict):
                res["via"] = "direct_fallback"
        return res

    def save_clip(self, gesture_label, cooldown_seconds, dry_run=False):
        if dry_run:
            return {"ok": True, "clipped": False, "skipped": "dry_run"}
        fb = (
            (lambda: self.fallback.save_clip(gesture_label, cooldown_seconds, dry_run=False))
            if self.fallback is not None
            else None
        )
        return self._post_json(
            "/api/obs/clip",
            {
                "source": self.source_name,
                "gesture": gesture_label,
                "cooldown": cooldown_seconds,
            },
            fallback_fn=fb,
        )

    def drop_marker(self, gesture_label, note="", dry_run=False):
        if dry_run:
            return {"ok": True, "logged": False, "skipped": "dry_run"}
        fb = (
            (lambda: self.fallback.drop_marker(gesture_label, note=note, dry_run=False))
            if self.fallback is not None
            else None
        )
        return self._post_json(
            "/api/marker",
            {
                "source": self.source_name,
                "gesture": gesture_label,
                "note": note,
            },
            fallback_fn=fb,
        )

    def trigger_tess(self, gesture_label, anim, text, dry_run=False):
        if dry_run:
            return {"ok": True, "tess": False, "skipped": "dry_run", "anim": anim, "text": text}
        res = self._post_json(
            "/api/cat/say",
            {
                "source": self.source_name,
                "gesture": gesture_label,
                "anim": anim,
                "text": text,
            },
        )
        if res.get("ok") and not res.get("skipped"):
            res["tess"] = True
        return res

    def trigger_light(self, gesture_label, mode, target, dry_run=False):
        if dry_run:
            return {"ok": True, "triggered": False, "skipped": "dry_run", "mode": mode, "target": target}
        return self._post_json(
            "/api/gesture/light",
            {
                "source": self.source_name,
                "gesture": gesture_label,
                "mode": mode,
                "target": target,
            },
        )

    def close(self):
        if self.fallback is not None:
            self.fallback.close()


def write_state_file(path, payload):
    if not path:
        return
    try:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp = p.with_suffix(".tmp")
        tmp.write_text(json.dumps(payload))
        tmp.replace(p)
    except OSError:
        pass


def draw_preview(
    frame,
    result,
    classification,
    gesture_name,
    target_desc,
    hold_frac,
    cooldown_rem,
    fps,
    infer_ms,
    skipped,
    active_scene,
    paused,
    latched=False,
    tune_info=None,
    roi=None,
):
    """Render landmarks, ROI box, detected gesture, hold bar, FPS, and optional HUD onto preview/MJPEG."""
    import cv2

    vis = frame.copy()
    h, w = vis.shape[:2]
    if roi is not None:
        # Draw the active trigger-zone ROI so you can frame your hand inside it.
        rx1, ry1, rx2, ry2 = int(roi[0] * w), int(roi[1] * h), int(roi[2] * w), int(roi[3] * h)
        cv2.rectangle(vis, (rx1, ry1), (rx2, ry2), (60, 230, 255), 1, cv2.LINE_AA)

    bits = classification.bits if classification else None
    thumb_out = classification.thumb_out if classification else False
    thumb_dir = classification.thumb_dir if classification else None

    if result.hand_landmarks:
        lm = result.hand_landmarks[0]
        pts = [(int(p.x * w), int(p.y * h)) for p in lm]
        for a, b in HAND_CONNECTIONS:
            cv2.line(vis, pts[a], pts[b], (80, 220, 255), 2, cv2.LINE_AA)
        tip_ext = {4: thumb_out}
        if bits is not None:
            for tip_idx, b in zip((8, 12, 16, 20), bits):
                tip_ext[tip_idx] = bool(b)
        for i, (px, py) in enumerate(pts):
            if i == 4:
                color = (63, 210, 255) if tip_ext[4] else (140, 140, 160)
                radius = 5 if tip_ext[4] else 3
            elif i in (8, 12, 16, 20):
                color = (255, 92, 184) if tip_ext.get(i) else (140, 140, 160)
                radius = 5 if tip_ext.get(i) else 3
            else:
                color = (240, 240, 240)
                radius = 3
            cv2.circle(vis, (px, py), radius, color, -1, cv2.LINE_AA)

    banner_h = 114 if tune_info else 92
    overlay = vis.copy()
    cv2.rectangle(overlay, (0, 0), (w, banner_h), (18, 14, 34), -1)
    cv2.addWeighted(overlay, 0.72, vis, 0.28, 0, vis)

    font = cv2.FONT_HERSHEY_SIMPLEX
    status_line = f"FPS: {fps:4.1f}  Infer: {infer_ms:4.1f}ms  Skip: {skipped}"
    cv2.putText(vis, status_line, (10, 22), font, 0.55, (60, 230, 255), 1, cv2.LINE_AA)

    if paused:
        gest_line = "PAUSED (control panel)"
        gest_color = (80, 180, 255)
    elif gesture_name:
        suffix = " [SENT - release]" if latched else ""
        gest_line = f"{gesture_name} -> {target_desc}{suffix}"
        gest_color = (255, 210, 63) if latched else (120, 255, 140)
    elif bits is not None:
        th_txt = f" thumb={thumb_dir}" if thumb_dir else ""
        gest_line = f"hand {bits}{th_txt} (unmapped)"
        gest_color = (200, 200, 200)
    else:
        gest_line = "no hand"
        gest_color = (160, 160, 180)
    cv2.putText(vis, gest_line, (10, 48), font, 0.52, gest_color, 1, cv2.LINE_AA)

    footer = f"OBS: {active_scene or '?'}"
    if cooldown_rem > 0:
        footer += f"  |  cooldown {cooldown_rem:.1f}s"
    cv2.putText(vis, footer, (10, 72), font, 0.5, (255, 210, 63), 1, cv2.LINE_AA)

    bar_w = int((w - 20) * max(0.0, min(1.0, hold_frac)))
    cv2.rectangle(vis, (10, 80), (w - 10, 87), (60, 50, 85), -1)
    if bar_w > 0:
        cv2.rectangle(vis, (10, 80), (10 + bar_w, 87), (255, 92, 184), -1)

    if tune_info:
        cv2.putText(vis, tune_info, (10, 106), font, 0.43, (190, 235, 255), 1, cv2.LINE_AA)

    return vis


def create_landmarker(model_path, min_det=0.7, min_track=0.6, delegate="auto"):
    """Create HandLandmarker; on macOS 'auto' prefers Metal GPU (~3x faster) with safe CPU fallback."""
    from mediapipe.tasks import python as mp_tasks
    from mediapipe.tasks.python import vision

    # Headless Linux (Jetson without X11/EGL) usually can't init MediaPipe's OpenGL GPU delegate,
    # so `auto` picks Metal GPU on macOS (`darwin`) and fast ARM64 CPU on Linux.
    want_gpu = (delegate == "gpu") or (delegate == "auto" and sys.platform == "darwin")
    if want_gpu:
        try:
            options = vision.HandLandmarkerOptions(
                base_options=mp_tasks.BaseOptions(
                    model_asset_path=model_path,
                    delegate=mp_tasks.BaseOptions.Delegate.GPU,
                ),
                # VIDEO mode tracks the hand across consecutive frames (faster & smoother than IMAGE
                # mode, which runs full palm detection from scratch on every single frame).
                running_mode=vision.RunningMode.VIDEO,
                num_hands=1,
                min_hand_detection_confidence=min_det,
                min_tracking_confidence=min_track,
            )
            return vision.HandLandmarker.create_from_options(options)
        except Exception as e:
            if delegate == "gpu":
                raise
            log(f"GPU delegate unavailable ({e.__class__.__name__}), falling back to CPU")
    options = vision.HandLandmarkerOptions(
        base_options=mp_tasks.BaseOptions(
            model_asset_path=model_path,
            delegate=mp_tasks.BaseOptions.Delegate.CPU,
        ),
        running_mode=vision.RunningMode.VIDEO,
        num_hands=1,
        min_hand_detection_confidence=min_det,
        min_tracking_confidence=min_track,
    )
    return vision.HandLandmarker.create_from_options(options)


def run_benchmark(args, model_path):
    """Benchmark capture, resize/preprocess, and MediaPipe inference latency."""
    import cv2
    import mediapipe as mp

    duration = max(1.0, float(args.benchmark))
    prep_ms, infer_ms, total_ms, read_ms = [], [], [], []
    hands_seen = 0
    skipped = 0

    if args.synthetic:
        import numpy as np
        src = np.random.default_rng(42).integers(30, 220, size=(args.cam_height, args.cam_width, 3), dtype=np.uint8)
        cap = None
        log(f"Synthetic benchmark ({args.cam_width}x{args.cam_height} -> {DETECT_SIZE[0]}x{DETECT_SIZE[1]}) for {duration:.1f}s...")
    else:
        cap = LatestFrameCapture(args.cam, args.cam_width, args.cam_height, args.cam_fps).start()
        log(
            f"Webcam benchmark cam={args.cam} ({cap.actual_width}x{cap.actual_height} @ {cap.actual_fps:.1f}fps, "
            f"backend={cap.backend}) -> {DETECT_SIZE[0]}x{DETECT_SIZE[1]} for {duration:.1f}s..."
        )

    try:
        with create_landmarker(model_path, args.min_det_conf, args.min_track_conf, args.delegate) as landmarker:
            t_start = time.monotonic()
            start_ms = int(t_start * 1000)
            last_ts = -1
            deadline = t_start + duration
            while time.monotonic() < deadline:
                t0 = time.perf_counter()
                if cap is not None:
                    frame, _, skipped, r_ms = cap.read_latest(timeout=0.5)
                    if frame is None:
                        continue
                    read_ms.append(r_ms)
                else:
                    frame = src
                t1 = time.perf_counter()
                small = frame if (frame.shape[1], frame.shape[0]) == DETECT_SIZE else cv2.resize(
                    frame, DETECT_SIZE, interpolation=cv2.INTER_LINEAR
                )
                if not args.no_flip:
                    small = cv2.flip(small, 1)
                rgb = cv2.cvtColor(small, cv2.COLOR_BGR2RGB)
                mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
                t2 = time.perf_counter()
                ts = max(last_ts + 1, int(time.monotonic() * 1000) - start_ms)
                last_ts = ts
                res = landmarker.detect_for_video(mp_img, ts)
                t3 = time.perf_counter()
                if res.hand_landmarks:
                    hands_seen += 1
                prep_ms.append((t2 - t1) * 1000.0)
                infer_ms.append((t3 - t2) * 1000.0)
                total_ms.append((t3 - t0) * 1000.0)
            elapsed = time.monotonic() - t_start
    finally:
        if cap is not None:
            cap.close()

    if not total_ms:
        log("Benchmark captured 0 frames.")
        return 1

    def stats(xs):
        s = sorted(xs)
        p95 = s[min(len(s) - 1, int(0.95 * len(s)))]
        return f"mean={statistics.mean(xs):.2f}ms  p50={statistics.median(xs):.2f}ms  p95={p95:.2f}ms"

    fps = len(total_ms) / elapsed
    print(f"\nBenchmark results ({len(total_ms)} frames in {elapsed:.2f}s):")
    print(f"  Throughput : {fps:.1f} FPS (hands detected in {hands_seen}/{len(total_ms)} frames, skipped={skipped})")
    if read_ms:
        print(f"  Capture    : {stats(read_ms)}")
    print(f"  Preprocess : {stats(prep_ms)}")
    print(f"  Inference  : {stats(infer_ms)}")
    print(f"  End-to-end : {stats(total_ms)}")
    return 0


def execute_action(backend, action, args, actions=None):
    """Dispatch a held gesture action to the active backend and return a normalized result dict."""
    kind = action.get("kind", "scene")
    target = action.get("target", "")
    label = action.get("label", kind)

    if kind == "scene":
        res = backend.switch_scene(
            target,
            label,
            cooldown_seconds=args.cooldown,
            dry_run=args.dry_run,
        )
        if res.get("switched"):
            return {
                "fired": True,
                "update_cooldown": "scene",
                "action_text": f"{label} -> {res.get('scene', target)}",
                "log": f"gesture={label} -> switched OBS to \"{res.get('scene', target)}\"",
            }
        if res.get("skipped") == "already_active":
            return {
                "fired": False,
                "update_cooldown": None,
                "action_text": f"{label} (already on {target})",
                "log": f"gesture={label} -> skipped (already on \"{target}\")",
            }
        if res.get("skipped") == "cooldown":
            rem = res.get("cooldown_remaining", 0.0)
            src = res.get("last_source") or "other"
            return {
                "fired": False,
                "update_cooldown": None,
                "action_text": f"cooldown ({src})",
                "log": f"gesture={label} -> skipped (shared cooldown {rem:.1f}s from {src})",
            }
        if res.get("skipped") == "paused":
            return {
                "fired": False,
                "update_cooldown": None,
                "action_text": "ignored (paused)",
                "log": f"gesture={label} -> ignored (paused)",
            }
        if res.get("skipped") == "dry_run":
            return {
                "fired": True,
                "update_cooldown": "scene",
                "action_text": f"[dry run] {label} -> {target}",
                "log": f"[dry run] gesture={label} -> would switch OBS to \"{target}\"",
            }
        err = res.get("error", "unknown error")
        return {
            "fired": False,
            "update_cooldown": None,
            "action_text": f"error: {err}",
            "log": f"gesture={label} -> switch failed: {err}",
        }

    if kind == "camera":
        scene = action.get("scene", "")
        active_scene = getattr(backend, "active_scene", None)
        if not action_allowed_in_active_scene(action, active_scene):
            return {
                "fired": False,
                "update_cooldown": None,
                "action_text": f"ignored (active scene: {active_scene})",
                "log": f"gesture={label} -> camera ignored (active scene is \"{active_scene}\", requires \"{scene}\")",
            }
        camera_group = action.get("camera_group", "")
        sources = camera_group_sources(actions, action) if actions is not None else (target,)
        res = backend.switch_camera(
            scene=scene,
            target=target,
            sources=sources,
            camera_group=camera_group,
            gesture_label=label,
            cooldown_seconds=args.cooldown,
            dry_run=args.dry_run,
        )
        camera_name = f"{scene}/{target}"
        if res.get("switched"):
            return {
                "fired": True,
                "update_cooldown": "scene",
                "action_text": f"{label} -> {camera_name}",
                "log": f"gesture={label} -> enabled camera \"{target}\" in OBS scene \"{scene}\"",
            }
        if res.get("skipped") == "already_active":
            return {
                "fired": False,
                "update_cooldown": None,
                "action_text": f"{label} ({target} already visible)",
                "log": f"gesture={label} -> skipped (camera \"{target}\" already visible)",
            }
        if res.get("skipped") == "cooldown":
            rem = res.get("cooldown_remaining", 0.0)
            src = res.get("last_source") or "other"
            return {
                "fired": False,
                "update_cooldown": None,
                "action_text": f"cooldown ({src})",
                "log": f"gesture={label} -> camera skipped (shared cooldown {rem:.1f}s from {src})",
            }
        if res.get("skipped") == "paused":
            return {
                "fired": False,
                "update_cooldown": None,
                "action_text": "ignored (paused)",
                "log": f"gesture={label} -> camera ignored (paused)",
            }
        if res.get("skipped") == "dry_run":
            return {
                "fired": True,
                "update_cooldown": "scene",
                "action_text": f"[dry run] {label} -> {camera_name}",
                "log": f"[dry run] gesture={label} -> would enable \"{target}\" and disable its group siblings in \"{scene}\"",
            }
        err = res.get("error", "unknown error")
        return {
            "fired": False,
            "update_cooldown": None,
            "action_text": f"camera error: {err}",
            "log": f"gesture={label} -> camera switch failed: {err}",
        }

    if kind == "marker":
        res = backend.drop_marker(label, dry_run=args.dry_run)
        if res.get("logged"):
            entry = res.get("entry") or {}
            when = entry.get("uptime") if entry.get("uptime") not in (None, "offline") else entry.get("local_time", "").split(" ")[-1]
            suffix = f" ({when})" if when else ""
            return {
                "fired": True,
                "update_cooldown": "marker",
                "action_text": f"{label} -> marker{suffix}",
                "log": f"gesture={label} -> marker logged{suffix}",
            }
        if res.get("skipped") == "paused":
            return {
                "fired": False,
                "update_cooldown": None,
                "action_text": "ignored (paused)",
                "log": f"gesture={label} -> marker ignored (paused)",
            }
        if res.get("skipped") == "dry_run":
            return {
                "fired": True,
                "update_cooldown": "marker",
                "action_text": f"[dry run] {label} -> marker",
                "log": f"[dry run] gesture={label} -> would drop stream marker",
            }
        err = res.get("error", "unknown error")
        return {
            "fired": False,
            "update_cooldown": None,
            "action_text": f"marker error: {err}",
            "log": f"gesture={label} -> marker failed: {err}",
        }

    if kind == "clip":
        res = backend.save_clip(label, cooldown_seconds=args.action_cooldown, dry_run=args.dry_run)
        if res.get("clipped"):
            return {
                "fired": True,
                "update_cooldown": "clip",
                "action_text": f"{label} -> clip saved",
                "log": f"gesture={label} -> replay clip saved",
            }
        if res.get("skipped") == "cooldown":
            rem = res.get("cooldown_remaining", 0.0)
            return {
                "fired": False,
                "update_cooldown": None,
                "action_text": f"clip cooldown ({rem:.1f}s)",
                "log": f"gesture={label} -> clip skipped (cooldown {rem:.1f}s)",
            }
        if res.get("skipped") == "paused":
            return {
                "fired": False,
                "update_cooldown": None,
                "action_text": "ignored (paused)",
                "log": f"gesture={label} -> clip ignored (paused)",
            }
        if res.get("skipped") == "dry_run":
            return {
                "fired": True,
                "update_cooldown": "clip",
                "action_text": f"[dry run] {label} -> clip",
                "log": f"[dry run] gesture={label} -> would save OBS replay clip",
            }
        err = res.get("error", "replay off?")
        return {
            "fired": False,
            "update_cooldown": None,
            "action_text": f"clip failed: {err}",
            "log": f"gesture={label} -> clip failed: {err}",
        }

    if kind == "tess":
        anim, text = pick_tess_reaction(target)
        res = backend.trigger_tess(label, anim, text, dry_run=args.dry_run)
        if res.get("tess"):
            return {
                "fired": True,
                "update_cooldown": "tess",
                "action_text": f"{label} -> tess: {text}",
                "log": f"gesture={label} -> Tess [{anim}]: {text}",
            }
        if res.get("skipped") == "paused":
            return {
                "fired": False,
                "update_cooldown": None,
                "action_text": "ignored (paused)",
                "log": f"gesture={label} -> Tess ignored (paused)",
            }
        if res.get("skipped") == "dry_run":
            return {
                "fired": True,
                "update_cooldown": "tess",
                "action_text": f"[dry run] {label} -> tess: {text}",
                "log": f"[dry run] gesture={label} -> Tess [{anim}]: {text}",
            }
        err = res.get("error", "unknown error")
        return {
            "fired": False,
            "update_cooldown": None,
            "action_text": f"tess error: {err}",
            "log": f"gesture={label} -> Tess failed: {err}",
        }

    if kind in ("light_scene", "light_alert"):
        mode = "scene" if kind == "light_scene" else "alert"
        res = backend.trigger_light(label, mode, target, dry_run=args.dry_run)
        tag = f"lights:{target}" if mode == "scene" else f"alert:{target}"
        if res.get("triggered"):
            return {
                "fired": True,
                "update_cooldown": "light",
                "action_text": f"{label} -> {tag}",
                "log": f"gesture={label} -> {tag}",
            }
        if res.get("skipped") == "paused":
            return {
                "fired": False,
                "update_cooldown": None,
                "action_text": "ignored (paused)",
                "log": f"gesture={label} -> {tag} ignored (paused)",
            }
        if res.get("skipped") == "dry_run":
            return {
                "fired": True,
                "update_cooldown": "light",
                "action_text": f"[dry run] {label} -> {tag}",
                "log": f"[dry run] gesture={label} -> would trigger {tag}",
            }
        err = res.get("error", "unknown error")
        return {
            "fired": False,
            "update_cooldown": None,
            "action_text": f"light error: {err}",
            "log": f"gesture={label} -> {tag} failed: {err}",
        }

    return {"fired": False, "update_cooldown": None, "action_text": "", "log": ""}


def parse_args(argv=None):
    p = argparse.ArgumentParser(description="Low-latency hand gesture switcher for OBS.")
    p.add_argument("--cam", type=int, default=DEFAULT_CAM_INDEX, help="Camera index (default: CAM_INDEX or 0)")
    p.add_argument("--cam-width", type=int, default=DEFAULT_CAM_WIDTH, help="Requested capture width (default: 640)")
    p.add_argument("--cam-height", type=int, default=DEFAULT_CAM_HEIGHT, help="Requested capture height (default: 360)")
    p.add_argument("--cam-fps", type=int, default=DEFAULT_CAM_FPS, help="Requested capture FPS (default: 30)")
    p.add_argument("--model", default=DEFAULT_MODEL_PATH, help="Path to hand_landmarker.task")
    p.add_argument("--config", default=os.getenv("GESTURE_CONFIG", ""), help="Optional JSON file overriding pose actions")
    p.add_argument("--scenes-only", action="store_true", help="Only enable OBS scene/camera-switch gestures (disable marker/clip/Tess)")
    p.add_argument(
        "--dance-mode",
        action="store_true",
        default=os.getenv("GESTURE_DANCE_MODE", "").strip().lower() in ("1", "true", "yes", "on"),
        help=(
            f"Low-latency preset for rapid scene/camera cuts "
            f"(hold={DANCE_MODE_HOLD_SECONDS:.2f}s, cooldown={DANCE_MODE_COOLDOWN_SECONDS:.1f}s; "
            f"explicit --hold/--cooldown override)"
        ),
    )
    # Default to None so we can distinguish an explicit CLI flag from an unset default
    # when resolving --dance-mode precedence after parsing.
    p.add_argument("--hold", type=float, default=None, help="Hold debounce seconds (default: 0.25, or 0.15 with --dance-mode)")
    p.add_argument("--ending-hold", type=float, default=DEFAULT_ENDING_HOLD_SECONDS, help="Hold debounce seconds for Ending scene (default: 0.6)")
    p.add_argument("--cooldown", type=float, default=None, help="Scene/camera switch cooldown seconds (default: 3.0, or 0.8 with --dance-mode)")
    p.add_argument("--action-cooldown", type=float, default=DEFAULT_ACTION_COOLDOWN_SECONDS, help="Non-scene action cooldown seconds (default: 3.0)")
    p.add_argument("--min-det-conf", type=float, default=float(os.getenv("GESTURE_MIN_DET_CONF", "0.7")), help="Min hand detection confidence")
    p.add_argument("--min-track-conf", type=float, default=float(os.getenv("GESTURE_MIN_TRACK_CONF", "0.6")), help="Min hand tracking confidence")
    p.add_argument("--delegate", choices=("auto", "cpu", "gpu"), default=os.getenv("GESTURE_DELEGATE", "auto"), help="Inference delegate (auto uses Metal GPU on macOS, CPU on headless Linux)")
    p.add_argument("--obs-host", default=DEFAULT_OBS_HOST, help="OBS WebSocket host (default: 127.0.0.1)")
    p.add_argument("--obs-port", type=int, default=DEFAULT_OBS_PORT, help="OBS WebSocket port (default: 4455)")
    p.add_argument(
        "--control-url",
        default=os.getenv("GESTURE_CONTROL_URL", ""),
        help="Optional HTTP control server URL for shared scene routing",
    )
    p.add_argument(
        "--control-token",
        default=os.getenv("CONTROL_TOKEN", ""),
        help="Optional X-Control-Token header for remote control server auth",
    )
    p.add_argument("--source-name", default=os.getenv("GESTURE_SOURCE", "gesture"), help="Source tag for logs/router")
    p.add_argument("--state-file", default=os.getenv("GESTURE_STATE_FILE", ""), help="Optional JSON state file path")
    p.add_argument("--pause-file", default=os.getenv("GESTURE_PAUSE_FILE", ""), help="Optional pause flag file path")
    p.add_argument("--cooldown-file", default=os.getenv("SCENE_COOLDOWN_FILE", ""), help="Optional shared cooldown file")
    p.add_argument("--preview", action="store_true", help="Show OpenCV preview window (off by default for headless use)")
    p.add_argument("--tune", action="store_true", help="Interactive webcam threshold tuning mode (implies --preview --dry-run)")
    p.add_argument("--wait-camera", action="store_true", help="Wait for camera device instead of exiting (useful for headless systemd)")
    p.add_argument("--no-flip", action="store_true", help="Disable horizontal mirror flip")
    p.add_argument("--dry-run", action="store_true", help="Log detections without firing actions")
    p.add_argument(
        "--roi",
        default=os.getenv("GESTURE_ROI", ""),
        help="Normalized trigger-zone box 'x1,y1,x2,y2' (e.g. 0.15,0.0,0.85,0.80) to ignore out-of-zone hands",
    )
    p.add_argument(
        "--smooth-window",
        type=int,
        default=int(os.getenv("GESTURE_SMOOTH_WINDOW", "3")),
        help="Majority-vote smoothing window across frames (default: 3; 1 disables)",
    )
    p.add_argument(
        "--dynamic",
        action="store_true",
        default=os.getenv("GESTURE_DYNAMIC", "").strip().lower() in ("1", "true", "yes", "on"),
        help="Enable dynamic motion gestures (swipe-left/swipe-right + pinch tracking)",
    )
    p.add_argument(
        "--debug-port",
        type=int,
        default=int(os.getenv("GESTURE_DEBUG_PORT", "0")),
        help="Serve live annotated MJPEG debug stream on this port (0 = off; useful on headless Jetson)",
    )
    p.add_argument(
        "--ml-model",
        default=os.getenv("GESTURE_ML_MODEL", ""),
        help="Optional trained TinyLandmarkMLP JSON model (overrides rules when confident)",
    )
    p.add_argument(
        "--ml-conf",
        type=float,
        default=float(os.getenv("GESTURE_ML_CONF", "0.80")),
        help="Minimum confidence threshold for --ml-model predictions (default: 0.80)",
    )
    p.add_argument(
        "--record-gesture",
        default="",
        help="Record normalized 42-float landmark rows with this label into --dataset (implies --dry-run)",
    )
    p.add_argument(
        "--dataset",
        default=str(HERE / "landmarks.csv"),
        help="CSV output path for --record-gesture (default: gesture/landmarks.csv)",
    )
    p.add_argument(
        "--benchmark",
        nargs="?",
        const=10.0,
        type=float,
        default=None,
        help="Run a timed FPS/latency benchmark (seconds, default 10) and exit",
    )
    p.add_argument("--synthetic", action="store_true", help="Use synthetic frames with --benchmark (no camera)")
    args = p.parse_args(argv)
    # Precedence order: explicit CLI flag > --dance-mode preset > standard default.
    if args.hold is None:
        args.hold = DANCE_MODE_HOLD_SECONDS if args.dance_mode else DEFAULT_HOLD_SECONDS
    if args.cooldown is None:
        args.cooldown = DANCE_MODE_COOLDOWN_SECONDS if args.dance_mode else DEFAULT_COOLDOWN_SECONDS
    return args


def main(argv=None):
    args = parse_args(argv)
    model_path = resolve_model_path(args.model)
    if not Path(model_path).exists():
        sys.exit(f"HandLandmarker model not found: {model_path}")

    if args.benchmark is not None:
        return run_benchmark(args, model_path)

    roi = parse_roi(args.roi) if args.roi else None
    if args.record_gesture:
        args.dry_run = True
    actions = load_action_map(args.config or None, scenes_only=args.scenes_only, enable_dynamic=args.dynamic)
    pointing_mapper = DirectionalPointingMapper.from_actions(actions)

    if args.tune:
        args.preview = True
        args.dry_run = True

    import cv2
    import mediapipe as mp

    # Shared shutdown flag set by Ctrl+C (SIGINT) or `systemctl stop` (SIGTERM) so the main
    # loop exits cleanly and runs the `finally:` block (releasing the camera and MediaPipe).
    stop_event = threading.Event()

    def _handle_signal(*_):
        stop_event.set()

    signal.signal(signal.SIGINT, _handle_signal)
    signal.signal(signal.SIGTERM, _handle_signal)

    obs_pw = resolve_obs_password()
    direct_backend = None
    if obs_pw or not args.control_url:
        direct_backend = DirectOBSBackend(
            args.obs_host,
            args.obs_port,
            obs_pw,
            cooldown_file=args.cooldown_file or None,
            source_name=args.source_name,
        )

    if args.control_url:
        backend = ControlRouterBackend(
            args.control_url,
            token=args.control_token,
            source_name=args.source_name,
            fallback=direct_backend if obs_pw else None,
        )
        route_desc = f"router {args.control_url}"
        if not args.dry_run:
            backend.sync_initial_state()
        if backend.active_scene is None and direct_backend is not None and not args.dry_run:
            try:
                backend.active_scene = direct_backend.get_active_scene()
            except Exception:
                pass
    else:
        backend = direct_backend
        route_desc = f"OBS {args.obs_host}:{args.obs_port}"
        if not args.dry_run:
            try:
                active = backend.get_active_scene()
                log(f"Connected to {route_desc} (active scene: {active})")
            except Exception as e:
                log(f"Warning: {e} (will retry on first gesture)")

    cap = None
    waiting_logged = False
    while not stop_event.is_set():
        if args.wait_camera and sys.platform.startswith("linux") and not os.path.exists(f"/dev/video{args.cam}"):
            if not waiting_logged:
                log(f"Waiting for /dev/video{args.cam} (plug in USB webcam)...")
                waiting_logged = True
            stop_event.wait(3.0)
            continue
        try:
            cap = LatestFrameCapture(args.cam, args.cam_width, args.cam_height, args.cam_fps).start()
            break
        except RuntimeError:
            if not args.wait_camera:
                raise
            if not waiting_logged:
                log(f"Waiting for camera index {args.cam} (plug in USB webcam)...")
                waiting_logged = True
            stop_event.wait(3.0)
    if cap is None:
        backend.close()
        return 0
    log(
        f"Gesture watcher started | cam={args.cam} ({cap.actual_width}x{cap.actual_height} -> "
        f"{DETECT_SIZE[0]}x{DETECT_SIZE[1]}) | hold={args.hold:.2f}s (ending={args.ending_hold:.2f}s) "
        f"cooldown={args.cooldown:.2f}s | "
        f"target={route_desc}{' | preview=ON' if args.preview else ''}"
        f"{' | DRY-RUN' if args.dry_run else ''}{' | DANCE-MODE' if args.dance_mode else ''}"
    )
    log("Mappings: " + ", ".join(f"{p} -> {action_summary(a)}" for p, a in actions.items()))
    if pointing_mapper is not None:
        log(
            "Directional pointing zones: "
            + ", ".join(
                f"{zone.pose} -> {action_summary(actions[zone.pose])}"
                for zone in pointing_mapper.zones
            )
            + f" | mirrored={'yes' if not args.no_flip else 'no'}"
        )

    pause_path = Path(args.pause_file) if args.pause_file else None
    hold_seconds = args.hold
    ending_hold_seconds = args.ending_hold
    det_conf = args.min_det_conf
    track_conf = args.min_track_conf
    last_pose = None
    latched_pose = None
    hold_start = 0.0
    hold_anchor = None
    last_fire_by_bucket = {}
    start_ms = int(time.monotonic() * 1000)
    last_ts = -1
    fps_ema = 0.0
    infer_ema = 0.0
    prev_loop_t = time.monotonic()
    last_state_write = 0.0
    last_hb_send = 0.0
    last_action = ""
    last_action_t = 0.0
    last_action_fired = True
    landmarker = create_landmarker(model_path, det_conf, track_conf, args.delegate)
    smoother = PoseSmoother(args.smooth_window)
    dynamic_tracker = DynamicGestureTracker() if args.dynamic else None

    # Optional learned landmark classifier (pure-NumPy TinyLandmarkMLP) + dataset recorder.
    ml_model = None
    ml_extract = None
    recorder = None
    if args.ml_model or args.record_gesture:
        if str(HERE) not in sys.path:
            sys.path.insert(0, str(HERE))
        import gesture_ml
        ml_extract = gesture_ml.extract_landmark_features
        if args.ml_model:
            ml_model = gesture_ml.TinyLandmarkMLP.load(args.ml_model)
            log(f"Loaded ML landmark classifier: {args.ml_model} (classes={', '.join(ml_model.labels)}, conf>={args.ml_conf:.2f})")
        if args.record_gesture:
            recorder = gesture_ml.LandmarkDatasetRecorder(args.dataset)
            log(f"Recording landmark samples for label={args.record_gesture!r} -> {args.dataset}")

    # Optional headless MJPEG debug server (zero-overhead when no browser client is connected).
    debug_server = None
    if args.debug_port > 0:
        debug_server = MJPEGDebugServer(args.debug_port).start()
        log(f"Headless MJPEG debug stream listening on 0.0.0.0:{args.debug_port} (/stream.mjpg)")
    if roi is not None:
        log(f"Trigger-zone ROI active: {roi}")
    if args.dynamic:
        log("Dynamic motion gestures enabled (swipe-left / swipe-right / pinch)")

    if args.tune:
        log("Tune hotkeys in preview window: [/] hold ±0.05s | -/= det_conf ±0.05 | ,/. track_conf ±0.05 | r reset | q quit & print flags")

    try:
        while not stop_event.is_set():
            frame, _, skipped, _ = cap.read_latest(timeout=0.5)
            if frame is None:
                continue

            # 1. Preprocess: downscale to 320x180 for fast inference, mirror horizontally (flip=1),
            #    and convert OpenCV's default BGR channel order to RGB for MediaPipe.
            small = frame if (frame.shape[1], frame.shape[0]) == DETECT_SIZE else cv2.resize(
                frame, DETECT_SIZE, interpolation=cv2.INTER_LINEAR
            )
            if not args.no_flip:
                small = cv2.flip(small, 1)
            rgb = cv2.cvtColor(small, cv2.COLOR_BGR2RGB)
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)

            # 2. Inference: MediaPipe VIDEO mode requires strictly increasing timestamps (ts_ms > last_ts).
            #    time.monotonic() never jumps backward if the system clock adjusts via NTP.
            ts_ms = max(last_ts + 1, int(time.monotonic() * 1000) - start_ms)
            last_ts = ts_ms

            t_inf0 = time.perf_counter()
            result = landmarker.detect_for_video(mp_image, ts_ms)
            infer_ms = (time.perf_counter() - t_inf0) * 1000.0

            # 3. Telemetry: exponential moving average (EMA, alpha=0.15) smooths jittery per-frame
            #    FPS and inference times into readable HUD / heartbeat metrics.
            now = time.monotonic()
            dt = max(1e-6, now - prev_loop_t)
            prev_loop_t = now
            inst_fps = 1.0 / dt
            fps_ema = inst_fps if fps_ema == 0.0 else (0.85 * fps_ema + 0.15 * inst_fps)
            infer_ema = infer_ms if infer_ema == 0.0 else (0.85 * infer_ema + 0.15 * infer_ms)

            # 4. Classify: filter by ROI, optionally record/predict with TinyLandmarkMLP, check
            #    dynamic motion (swipes), and apply majority-vote smoothing to reject 1-frame flickers.
            detect_aspect = small.shape[1] / max(1, small.shape[0])
            lm0 = result.hand_landmarks[0] if result.hand_landmarks else None
            in_zone = hand_in_roi(lm0, roi) if lm0 else False

            if recorder is not None and lm0 is not None and in_zone:
                # Match existing CSV width (63 floats with z depth for new datasets, or 42 for legacy 2D CSVs).
                feats = ml_extract(lm0, aspect=detect_aspect, include_z=(recorder.feature_dim == 63))
                if recorder.append(args.record_gesture, feats) and recorder.count % 25 == 0:
                    log(f"recorded {recorder.count} samples for {args.record_gesture!r}")

            classification = classify_gesture(lm0, aspect=detect_aspect) if (lm0 is not None and in_zone) else None
            raw_pose = classification.pose if classification else None

            # If an ML classifier is loaded, let confident predictions override hand-tuned rules
            # (including a confident 'none' class that explicitly suppresses false positives).
            ml_label = None
            ml_override = False
            if ml_model is not None and lm0 is not None and in_zone:
                feats = ml_extract(lm0, aspect=detect_aspect, include_z=ml_model.include_z)
                ml_label, ml_conf = ml_model.predict(feats)
                if ml_label is not None and ml_conf >= args.ml_conf:
                    ml_override = True
                    raw_pose = None if ml_label == "none" else ml_label

            # Camera zones reserve index-only points only in their named OBS scene. Elsewhere,
            # preserve the classifier/MLP pose so existing gestures such as "1-finger" still work.
            # Unknown scenes (notably dry-run calibration) leave all pointing zones available.
            active_scene = getattr(backend, "active_scene", None)
            raw_pose, pointing_ray = map_pointing_pose(
                raw_pose,
                pointing_mapper,
                classification,
                lm0,
                in_zone,
                ml_label,
                ml_override,
                active_scene,
                aspect=detect_aspect,
                mirrored=not args.no_flip,
            )

            # Dynamic swipes bypass static pose smoothing since they are instantaneous motion events.
            dyn_pose = dynamic_tracker.update(lm0 if in_zone else None, now, aspect=detect_aspect) if dynamic_tracker else None
            if dyn_pose is not None:
                pose = dyn_pose
                smoother.reset()
            else:
                pose = smoother.update(raw_pose)

            action = actions.get(pose) if pose else None
            # Also block direct MLP camera labels outside their scene before they charge the hold UI.
            if action is not None and not action_allowed_in_active_scene(action, active_scene):
                action = None
            gesture_name = action.get("label", pose) if action else None
            target_desc = action_summary(action) if action else None

            # 5. Latching: once a pose fires, `latched_pose` blocks repeat triggers until you drop
            #    your hand or switch to a different pose (prevents re-firing every cooldown cycle).
            if pose != latched_pose:
                latched_pose = None

            paused = bool((pause_path and pause_path.exists()) or getattr(backend, "remote_paused", False))
            cooldown_rem = 0.0
            if action:
                # Separate cooldown buckets so e.g. dropping a marker doesn't block a scene switch.
                bucket = "scene" if action.get("kind") in ("scene", "camera") else action.get("kind")
                cd_len = args.cooldown if bucket == "scene" else args.action_cooldown
                last_t = last_fire_by_bucket.get(bucket, -1e9)
                cooldown_rem = max(0.0, cd_len - (now - last_t))

            # 6. Hold debounce + wrist-drift guard: require holding the pose steady for `req_hold`
            #    seconds before firing. If the wrist moves past `drift_limit` (e.g. waving goodbye
            #    instead of holding an open palm for Ending), reset the hold timer.
            hold_frac = 0.0
            if action and not paused and pose != latched_pose and cooldown_rem <= 0.0:
                # PoseSmoother can bridge a 1-frame hand drop where `lm0` is None; guard wrist lookup.
                wrist = lm0[0] if lm0 is not None else None
                req_hold = required_hold_seconds(action, hold_seconds, ending_hold_seconds)
                drift_limit = max_wrist_drift(action)
                if pose != last_pose:
                    last_pose = pose
                    hold_start = now
                    hold_anchor = (wrist.x, wrist.y) if wrist is not None else None
                elif drift_limit is not None and hold_anchor is not None and wrist is not None:
                    # Compare squared distances to avoid an unnecessary sqrt() every frame.
                    drift2 = (wrist.x - hold_anchor[0]) ** 2 + (wrist.y - hold_anchor[1]) ** 2
                    if drift2 > drift_limit ** 2:
                        hold_start = now
                        hold_anchor = (wrist.x, wrist.y)
                held = now - hold_start
                hold_frac = min(1.0, held / max(req_hold, 1e-3))
                if held >= req_hold:
                    outcome = execute_action(backend, action, args, actions=actions)
                    latched_pose = pose
                    last_pose = None
                    hold_anchor = None
                    last_action = outcome["action_text"]
                    last_action_t = time.time()
                    last_action_fired = bool(outcome["fired"])
                    if outcome["update_cooldown"]:
                        last_fire_by_bucket[outcome["update_cooldown"]] = now
                    if outcome["log"]:
                        log(f"{outcome['log']} (infer={infer_ema:.1f}ms, fps={fps_ema:.1f})")
            else:
                last_pose = None
                hold_anchor = None

            is_latched = bool(pose is not None and pose == latched_pose)
            state_payload = None
            # Write state faster (every 0.15s) while charging/latching so the panel hold bar animates smoothly.
            state_interval = 0.15 if (hold_frac > 0.0 or is_latched) else 0.5
            if args.state_file and (now - last_state_write >= state_interval):
                last_state_write = now
                state_payload = {
                    "t": time.time(),
                    "source": args.source_name,
                    "fps": round(fps_ema, 1),
                    "infer_ms": round(infer_ema, 1),
                    "skipped_frames": skipped,
                    "gesture": gesture_name or "",
                    "target": target_desc or "",
                    "hold_frac": round(hold_frac, 3),
                    "latched": is_latched,
                    "active_scene": getattr(backend, "active_scene", None),
                    "action": last_action,
                    "action_t": last_action_t,
                    "action_fired": last_action_fired,
                    "paused": paused,
                }
                write_state_file(args.state_file, state_payload)

            # Speed up heartbeats to ~5 Hz while a pose is charging or latched so the OBS dock hold bar responds live.
            hb_interval = 0.20 if (hold_frac > 0.0 or is_latched) else 2.0
            if isinstance(backend, ControlRouterBackend) and not args.dry_run and (now - last_hb_send >= hb_interval):
                last_hb_send = now
                backend.send_heartbeat_async(
                    state_payload
                    or {
                        "source": args.source_name,
                        "fps": round(fps_ema, 1),
                        "infer_ms": round(infer_ema, 1),
                        "skipped_frames": skipped,
                        "gesture": gesture_name or "",
                        "target": target_desc or "",
                        "hold_frac": round(hold_frac, 3),
                        "latched": is_latched,
                        "active_scene": getattr(backend, "active_scene", None),
                        "action": last_action,
                        "action_t": last_action_t,
                        "action_fired": last_action_fired,
                    }
                )

            # Only render the annotated preview frame if local --preview is on OR an MJPEG browser is viewing.
            need_vis = args.preview or (debug_server is not None and debug_server.has_clients)
            if need_vis:
                preview_base = frame if args.no_flip else cv2.flip(frame, 1)
                if args.tune:
                    tune_info = f"hold={hold_seconds:.2f}s [/]  det={det_conf:.2f} [-/=]  trk={track_conf:.2f} [,/.]  [r] reset"
                elif recorder is not None:
                    tune_info = f"REC {args.record_gesture}: {recorder.count} samples"
                elif pointing_ray is not None:
                    tune_info = f"point angle={pointing_ray.angle_deg:.1f} deg  depth={pointing_ray.dz:.2f}"
                elif dynamic_tracker is not None and dynamic_tracker.pinch_ratio is not None:
                    tune_info = f"pinch={dynamic_tracker.pinch_ratio:.2f}"
                else:
                    tune_info = None
                vis = draw_preview(
                    preview_base,
                    result,
                    classification,
                    gesture_name,
                    target_desc,
                    hold_frac,
                    cooldown_rem,
                    fps_ema,
                    infer_ema,
                    skipped,
                    getattr(backend, "active_scene", None),
                    paused,
                    latched=is_latched,
                    tune_info=tune_info,
                    roi=roi,
                )
                if debug_server is not None and debug_server.has_clients:
                    ok_jpg, jpg_buf = cv2.imencode(".jpg", vis, [int(cv2.IMWRITE_JPEG_QUALITY), 75])
                    if ok_jpg:
                        debug_server.push_jpeg(jpg_buf.tobytes())
                if args.preview:
                    cv2.imshow("OBS Gesture Watcher (q to quit)", vis)
                    key = cv2.waitKey(1) & 0xFF
                    if key in (ord("q"), 27):
                        break
                    if args.tune and key != 255:
                        recreate = False
                        if key == ord("["):
                            hold_seconds = max(0.05, round(hold_seconds - 0.05, 2))
                            log(f"tune: hold={hold_seconds:.2f}s")
                        elif key == ord("]"):
                            hold_seconds = min(1.50, round(hold_seconds + 0.05, 2))
                            log(f"tune: hold={hold_seconds:.2f}s")
                        elif key == ord("-"):
                            det_conf = max(0.30, round(det_conf - 0.05, 2))
                            recreate = True
                        elif key in (ord("="), ord("+")):
                            det_conf = min(0.95, round(det_conf + 0.05, 2))
                            recreate = True
                        elif key == ord(","):
                            track_conf = max(0.30, round(track_conf - 0.05, 2))
                            recreate = True
                        elif key == ord("."):
                            track_conf = min(0.95, round(track_conf + 0.05, 2))
                            recreate = True
                        elif key == ord("r"):
                            hold_seconds = DANCE_MODE_HOLD_SECONDS if args.dance_mode else DEFAULT_HOLD_SECONDS
                            det_conf, track_conf = 0.7, 0.6
                            recreate = True
                        if recreate:
                            landmarker.close()
                            landmarker = create_landmarker(model_path, det_conf, track_conf, args.delegate)
                            start_ms = int(time.monotonic() * 1000)
                            last_ts = -1
                            log(f"tune: det_conf={det_conf:.2f} track_conf={track_conf:.2f}")
    finally:
        if debug_server is not None:
            debug_server.close()
        try:
            landmarker.close()
        except Exception:
            pass
        cap.close()
        backend.close()
        if args.preview:
            try:
                cv2.destroyAllWindows()
            except Exception:
                pass
        if args.tune:
            print(
                f"\nTuned values:\n"
                f"  CLI: --hold {hold_seconds:.2f} --min-det-conf {det_conf:.2f} --min-track-conf {track_conf:.2f}\n"
                f"  ENV: GESTURE_HOLD={hold_seconds:.2f}  GESTURE_MIN_DET_CONF={det_conf:.2f}  GESTURE_MIN_TRACK_CONF={track_conf:.2f}",
                flush=True,
            )
        log("Gesture watcher stopped.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
