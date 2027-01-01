# Gesture ML

A lightweight hand-gesture recognition and OBS controller I'm building to run on an NVIDIA Jetson Orin Nano (headless ARM64 CPU) and macOS (Metal GPU).

It pairs Google MediaPipe's `HandLandmarker` with a small 3D (`x, y, z`) neural network I wrote in pure Python stdlib—no PyTorch, NumPy, or scikit-learn needed for training or inference. I started this both to control stream scenes hands-free and as a hands-on ML/systems project to learn how far I can push real-time vision models on edge hardware.

## How It Works

```text
Webcam (V4L2/MJPG or AVFoundation)
  -> LatestFrameCapture (background thread, buffer=1, auto-reconnect on USB drop)
    -> MediaPipe HandLandmarker (320x180, VIDEO mode)
      -> ROI Trigger Zone (ignores hands outside the box)
        -> TinyLandmarkMLP (63-float 3D vector, pure Python)
        -> Rule-based geometry fallback (classify_gesture)
        -> DirectionalPointingMapper (optional angle/depth camera zones)
        -> DynamicGestureTracker (horizontal swipes + pinch ratio)
      -> PoseSmoother (majority vote over N frames)
        -> Hold timer + wrist-drift guard + latch + cooldowns
          -> Direct OBS WebSocket or optional HTTP control server
```

## Model Size & Jetson Benchmarks

I wanted the gesture stack to stay small enough to share a Jetson Orin Nano with other local models without fighting over GPU memory. On the Jetson's ARM64 CPU (XNNPACK), it hits **14.2 FPS (~70 ms end-to-end)** while using **56.7 MB of RAM**. On Apple Silicon (Metal GPU), it runs at **~30 FPS (~7.3 ms inference)**.

| Component | Parameters | Size / RAM | Where It Runs |
| :--- | :--- | :--- | :--- |
| MediaPipe `hand_landmarker.task` (float16) | ~2.7M–3.0M | ~7.8 MB disk / ~60–100 MB RAM | Jetson CPU or Mac Metal GPU |
| `TinyLandmarkMLP` (`63 -> 24 -> 2`, starter) | 1,586 | ~27 KB JSON / < 1 MB RAM | Pure Python CPU (< 0.2 ms) |
| `TinyLandmarkMLP` (`63 -> 48 -> 8`, multi-class) | 3,464 | ~60 KB JSON / < 1 MB RAM | Pure Python CPU (< 0.3 ms) |

## What's In Here

- **3D Pure-Python MLP (`gesture/gesture_ml.py`)**: Takes all 21 MediaPipe landmarks and turns them into a 63-float vector (`dx, dy, dz` per point), aspect-corrected and normalized by palm length so hand size and position don't throw it off. Including `z`-depth lets it tell when I'm pointing toward vs. away from a lens. Trains with mini-batch Adam + L2 weight decay in stdlib Python, prints the exact parameter count, and saves to a small JSON file (`gesture/gesture_mlp.json`). Still backward-compatible with older 42-float 2D CSVs.
- **Hybrid Classification (`gesture/gesture_obs.py`)**: If the MLP is confident (`>= --ml-conf`, default `0.80`), it overrides the built-in geometry rules—including a `"none"` class to block false triggers while talking or moving around. Otherwise it falls back to `classify_gesture()`.
- **Directional Camera Pointing**: Optional `--config` scene or camera-source actions map a palm-normalized 3D index-finger ray to angular/depth camera zones. Mirrored input is corrected automatically, and the preview/MJPEG overlay shows live angle and depth for calibration.
- **Motion Gestures (`--dynamic`)**: Tracks a short window of wrist positions for `swipe-left` and `swipe-right` plus a scale-invariant `pinch_ratio`. Swipes skip the static pose smoother so they fire fast.
- **ROI Box & Frame Smoothing (`--roi`, `--smooth-window`)**: Lets you define a normalized trigger zone (`x1,y1,x2,y2`) so hands outside the box are ignored, and uses a majority-vote window (default 3 frames) to filter out 1-frame flickers.
- **USB Hot-Plug Recovery**: If the webcam drops mid-run, the reader thread catches 30 straight failed reads, releases the dead handle, and retries every 1.5s until the camera comes back.
- **Headless MJPEG Debug Stream (`--debug-port 8093`)**: Built with stdlib `ThreadingHTTPServer`. Open port `8093` on the Jetson from any browser on your LAN to see landmarks, the ROI box, hold bar, and FPS. If nobody is viewing `/stream.mjpg`, it skips drawing and JPEG encoding completely.
- **Multi-URL Failover**: `--control-url` takes comma-separated URLs (like a `.local` mDNS name plus a static LAN IP) and fails over automatically if mDNS drops.

## What I'm Building Next: Camera-Pointing Dance Segment

The bigger goal I'm working toward is pointing straight at a physical camera during a seated dance segment and having OBS cut directly to that camera's feed—fast, on beat, and without false triggers while dancing.

- **Setup**: Seated about 8–10 ft from the gesture camera, using a white key LED and a blue contrast LED for clean hand separation.
- **Training plan**: Record a fresh 63-float 3D dataset (`gesture/landmarks_3d.csv`) under that exact lighting and distance—around 300–500 samples per camera-point pose (`point-cam-1`, `point-cam-2`, etc.) plus 1,000+ dancing `"none"` samples so normal choreography gets ignored—and bump the hidden layer to `--hidden 48`.
- **Recently implemented**:
  - `--dance-mode` preset with a shorter hold (~0.15s) and shorter cooldown (~0.8s).
  - Directional camera pointing using `atan2(dy, dx)` from `lm[5]` to `lm[8]` plus normalized `dz`; see below.
- **Planned upgrade**:
  - A `--min-palm-len` flag (and possibly `PoseLandmarker` as a fallback) in case hands at 8–10 ft drop below the default `0.05` palm-size floor.

## Directional Camera Pointing

Directional pointing reuses the existing `--config` pose-action map. Add a `pointing` object to a `scene` action to switch whole OBS scenes, or to a `camera` action to switch camera sources inside one scene. For the dance segment, the intended setup is **one `Dance` scene containing all camera sources**. Start with the tracked example:

```bash
cp pointing.config.example.json pointing.config.json
```

Edit the OBS `scene`, source `target` names, and measured zone values in `pointing.config.json` (this local file is gitignored):

```json
{
  "point-cam-1": {
    "label": "Point camera 1",
    "kind": "camera",
    "scene": "Dance",
    "target": "Camera 1",
    "camera_group": "dance-cameras",
    "hold": 0.15,
    "pointing": {
      "angle_deg": 180,
      "tolerance_deg": 30,
      "depth": [-1.5, 1.5]
    }
  },
  "point-cam-2": {
    "kind": "camera",
    "scene": "Dance",
    "target": "Camera 2",
    "camera_group": "dance-cameras",
    "pointing": {
      "angle_deg": 0,
      "tolerance_deg": 30
    }
  }
}
```

| Field | Meaning |
| :--- | :--- |
| `kind` | Use `camera` for source-visibility switching inside one scene, or `scene` for whole-scene switching. |
| `scene` | Required for `camera`: the OBS scene containing the sources, such as `Dance`. |
| `target` | For `camera`, the source name to enable; for `scene`, the destination scene name. |
| `camera_group` | Required for `camera`: isolates a group of sources that should be mutually visible. |
| `angle_deg` | Zone center in degrees. Optional; omit or use `null` for a depth-only zone. |
| `tolerance_deg` | Circular half-width around `angle_deg` (default `25`, valid range `0 < value <= 180`). |
| `depth` | Optional `[minimum, maximum]` normalized `dz` range. Omit for unlimited depth. |
| `hold` | Optional per-action hold override; useful for fast camera cuts while preserving safer defaults elsewhere. |

For a `camera` action, the watcher derives group membership from all matching `scene` + `camera_group` entries in the action map. It resolves every OBS scene-item ID first, enables the selected source, then disables the other group members. Sources in other groups and the current OBS scene are not changed. Camera cuts share the same cooldown bucket as scene cuts, including the shorter `--dance-mode` cooldown.

Direct OBS uses `GetSceneItemId` and `SetSceneItemEnabled`. Router mode posts `{scene, target, sources, camera_group, source, gesture, cooldown}` to `/api/obs/camera`; an unreachable router or one returning 404/501 can fall back to direct OBS when fallback credentials are configured. The external router must implement this endpoint unless direct fallback is available.

The ray runs from index MCP (`lm[5]`) to index tip (`lm[8]`). `x` is aspect-corrected and all components are normalized by palm length. Angles follow image coordinates after mirror correction: **right = 0°, down = 90°, left = ±180°, up = -90°**. Negative depth means the tip is closer to the gesture camera than the MCP; positive depth means farther away. If zones overlap, the first matching JSON entry wins.

The watcher mirrors frames before inference by default, so it negates `dx` to keep zone angles consistent with physical direction. Use `--no-flip` only when running unmirrored; the mapper then applies no mirror correction.

Pointing requires either:

- Rule geometry: a clearly extended index with middle, ring, and pinky curled. This also supports horizontal points that do not classify as upright `1-finger`.
- A confident MLP `1-finger` class or a class whose name matches a configured pointing action. Confident `none` and unrelated classes block pointing.

Camera zones and camera actions are scoped to their configured OBS `scene`. When another scene is active, they do not reserve index-only pointing, and direct MLP camera labels are ignored. This preserves the default `1-finger` action and all other existing scene gestures outside `Dance`. Whole-scene `scene` pointing actions are not restricted by this camera-scope rule. When the active scene is unknown, such as during dry-run calibration, camera zones remain available.

While `Dance` is active and its camera zones are eligible, a clear index-only point is reserved for camera selection. If no zone matches, it does **not** fall through to the generic `1-finger` action. Selected zones still pass through smoothing, hold, latch, cooldown, and OBS execution.

Calibrate with a dry run; the preview and MJPEG overlay display `point angle=... depth=...` while the gate is active:

```bash
python3 gesture/gesture_obs.py \
  --config pointing.config.json \
  --preview --dry-run --dance-mode \
  --debug-port 8093
```

Point at each physical camera several times, record the displayed angle/depth, and set tolerances with dead zones between cameras. The example angles are placeholders, not calibrated values.

## Quick Start

### 1. Install
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 2. Record & train your own 3D gestures
```bash
# Record samples for each pose + a "none" class (press q to stop each run)
python3 gesture/gesture_obs.py --preview --dataset gesture/landmarks_3d.csv --record-gesture rock-on
python3 gesture/gesture_obs.py --preview --dataset gesture/landmarks_3d.csv --record-gesture point-cam-1
python3 gesture/gesture_obs.py --preview --dataset gesture/landmarks_3d.csv --record-gesture none

# Train the pure-Python MLP (use --hidden 48 once you have 6-8 classes)
python3 gesture/gesture_ml.py train --data gesture/landmarks_3d.csv --out gesture/gesture_mlp.json --hidden 48
```

### 3. Test live (dry-run)
```bash
python3 gesture/gesture_obs.py --preview --dry-run \
  --ml-model gesture/gesture_mlp.json \
  --roi 0.15,0.0,0.85,0.80 \
  --smooth-window 3 \
  --dynamic \
  --debug-port 8093
```

### 4. Deploy headless to a Jetson Orin Nano
```bash
./jetson/deploy_gesture.sh <user>@<jetson-host>.local
```
This copies the gesture scripts and `systemd --user` unit over SSH, builds the `.venv`, runs a 5-second synthetic benchmark, and starts the service with the MJPEG debug stream on port `8093`. If a local `pointing.config.json` exists, deployment also copies it to `~/gesture-obs/gesture_config.json` and sets `GESTURE_CONFIG` in the Jetson environment.
