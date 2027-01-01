# Gesture Switcher & Jetson Pipeline (`gesture/`)

Low-latency hand-gesture controller for OBS, Govee lights, Stream Markers, Replay Clips, and Tess—built on MediaPipe `HandLandmarker` and designed to run locally on macOS (Metal GPU) or headless on an NVIDIA Jetson Orin Nano (ARM64 CPU + V4L2/MJPG).

## Architecture Overview

```text
Webcam (V4L2/MJPG or AVFoundation)
  └─▶ LatestFrameCapture (background thread, buffer=1, auto-reconnect on USB drop)
        └─▶ MediaPipe HandLandmarker (320x180, VIDEO mode, monotonic timestamps)
              └─▶ ROI Trigger Zone (hand_in_roi)
                    ├─▶ Optional TinyLandmarkMLP (63-float 3D vector, pure Python stdlib)
                    ├─▶ Rule-based classify_gesture() fallback (aspect-corrected geometry)
                    ├─▶ Optional DynamicGestureTracker (swipe-left / swipe-right + pinch)
                    └─▶ PoseSmoother (majority vote over N frames)
                          └─▶ Hold Debounce + Wrist-Drift Guard + Latching + Cooldown Buckets
                                └─▶ ControlRouterBackend (multi-URL failover -> Mac control/server.py)
                                      ├─▶ OBS Scenes & Replay Clips (/api/obs/scene, /api/obs/clip)
                                      ├─▶ Govee Light Scenes & Alerts (/api/gesture/light)
                                      ├─▶ Stream Markers & Tess (/api/marker, /api/cat/say)
                                      └─▶ Live Hold Bar & Telemetry (/api/gesture/heartbeat)
```

## Model Size & Jetson Orin Nano Parameter Budget

The gesture stack is intentionally tiny so it runs comfortably on the Jetson Orin Nano alongside `tess_brain.py` without competing for GPU memory:

| Component | Parameters | Disk / RAM Footprint | Runs On |
| :--- | :--- | :--- | :--- |
| MediaPipe `hand_landmarker.task` (float16: BlazePalm + BlazeHand) | ~2.7M–3.0M | ~7.8 MB disk / ~60–100 MB RAM | ARM64 CPU (Jetson) or Metal GPU (Mac) |
| `TinyLandmarkMLP` (`63 -> 24 -> 2`, starter) | 1,586 | ~27 KB JSON / < 1 MB RAM | Pure Python stdlib CPU (< 0.2 ms) |
| `TinyLandmarkMLP` (`63 -> 48 -> 8`, full pose + cam-point set) | 3,464 | ~60 KB JSON / < 1 MB RAM | Pure Python stdlib CPU (< 0.3 ms) |
| *Context: `tess_brain.py` (Faster-Whisper `base.en` + Ollama `qwen2.5:3b`)* | *~74M + ~3.0B* | *~2.1 GB+ unified memory* | *Jetson GPU / CPU* |

## What Changed & What Each Enhancement Does

### 1. Pure-Python 3D Landmark Classifier (`gesture/gesture_ml.py`)
- **Feature extraction (`extract_landmark_features`)**: Converts 21 MediaPipe landmarks into a **63-float 3D vector** (`dx, dy, dz` per landmark) by multiplying `x` by frame aspect ratio (isotropic geometry), subtracting the wrist (`lm[0]`, translation invariance), and dividing by `palm_len` (`wrist -> middle knuckle`, scale invariance). Including `z`-depth lets the model distinguish poses pointed toward or away from the lens (e.g., pointing at a specific camera vs. pointing sideways). Backward-compatible with legacy 42-float 2D CSVs/models (`include_z=False`).
- **Dataset recording (`--record-gesture <label> --dataset gesture/landmarks_3d.csv`)**: Logs labeled 63-float rows live while running in `--dry-run`. Record a `"none"` class of natural talking, typing, and dancing hands so the model learns to ignore background motion.
- **Training (`TinyLandmarkMLP`)**: 2-layer neural network (`D -> hidden ReLU -> C Softmax`) trained with mini-batch Adam + L2 weight decay in 100% Python stdlib (zero extra dependencies like PyTorch, NumPy, or scikit-learn). Prints exact parameter count via `param_count()` and saves weights + input standardization stats to a compact JSON file (`gesture/gesture_mlp.json`).
- **Inference (`--ml-model gesture/gesture_mlp.json --ml-conf 0.80`)**: When confidence meets `--ml-conf`, the learned model overrides rule-based classification (including confident `"none"` suppression); otherwise it falls back to `classify_gesture()`.

### 2. Dynamic Motion Gestures (`DynamicGestureTracker`, `--dynamic`)
- Tracks a sliding window of recent wrist positions and computes a scale-invariant `pinch_ratio` (`_dist(thumb_tip, index_tip) / palm_len`).
- Detects fast, clean horizontal swipes (`swipe-left`, `swipe-right`) over 0.14–0.60 s with low vertical drift, bypassing static pose smoothing and firing immediately (`hold=0.05s`).
- Default dynamic mappings (overrideable via `--config`):
  - `swipe-right` -> `light_alert: follow`
  - `swipe-left` -> `light_scene: live`

### 3. Trigger Zone ROI & Temporal Smoothing (`--roi`, `--smooth-window`)
- **`--roi x1,y1,x2,y2`** (e.g. `0.15,0.0,0.85,0.80`): Ignores hands whose palm center falls outside the normalized box and draws the box on `--preview` and the MJPEG debug stream.
- **`--smooth-window N`** (default `3`): `PoseSmoother` keeps the last `N` frames and only emits a pose when it holds a strict majority (`> N/2`), filtering out 1-frame landmark flickers without slowing down holds.

### 4. Camera Hot-Plug Auto-Recovery (`LatestFrameCapture._reopen`)
- If a USB webcam disconnects mid-stream, `_reader_loop()` detects 30 consecutive failed reads, releases the dead OpenCV handle, and retries opening `/dev/videoN` every 1.5 s until the camera returns.

### 5. Headless Live MJPEG Debug Stream (`MJPEGDebugServer`, `--debug-port`)
- Built with stdlib `ThreadingHTTPServer` (zero extra deps).
- Start with `--debug-port 8093` (auto-configured on Jetson by `deploy_gesture.sh`) and open port `8093` on the Jetson's hostname in any browser on your LAN to see live landmarks, ROI box, hold bar, and FPS.
- **Zero idle cost**: `draw_preview()` and `cv2.imencode(".jpg", ...)` only run when at least one browser client is actively viewing `/stream.mjpg`.

### 6. Multi-URL Failover (`ControlRouterBackend`)
- `--control-url` and `GESTURE_CONTROL_URL` accept comma-separated URLs (e.g. mDNS `.local` hostname followed by your Mac's LAN IP).
- If the primary URL drops or mDNS stalls, requests and heartbeats automatically fail over to the next URL and remember the working endpoint.

### 7. Gesture-to-Govee Lighting Actions (`/api/gesture/light`)
- Added `POST /api/gesture/light` in `control/server.py` supporting `mode="scene"` and `mode="alert"` (respects `GESTURE_PAUSED` and updates gesture telemetry).
- Added `"light_scene"` and `"light_alert"` action kinds in `gesture_obs.py` so any static pose, learned MLP class, or dynamic swipe can trigger Govee lights directly.

### 8. Live Hold-Progress & Latch Bar in the Control Panel (`control/panel/index.html`)
- `gesture_obs.py` now includes `hold_frac`, `latched`, and `target` in state writes and heartbeats, automatically speeding up heartbeats to ~5 Hz while a pose is charging or latched.
- The LX-19 control panel displays a pink charging progress bar under the Gesture status line that flips gold (`[SENT]`) once latched, giving instant feedback in your OBS dock without needing a preview window.

## Roadmap: Camera-Pointing Dance Segment

Goal: point directly at a physical camera during a seated dance segment and cut the OBS stream feed straight to that camera with low latency and zero accidental triggers.

- **Stage / Lighting Setup**: Seated at ~8–10 ft from the gesture camera, lit with a white key LED + blue contrast LED for crisp hand-edge separation.
- **Training Data Plan (3D `z`-depth)**:
  - Record into a fresh 63-float dataset (`--dataset gesture/landmarks_3d.csv`) under the actual white + blue LED setup at 8–10 ft.
  - Capture ~300–500 samples per camera-point class (e.g. `point-cam-1`, `point-cam-2`, `point-cam-3`) plus 1,000+ dancing `none` samples so high-motion arm/hand choreography doesn't false-fire.
  - Train with `--hidden 48` (~3.5k params) once expanding to 6–8 classes.
- **Planned Code Upgrades**:
  - `--dance-mode` preset: shorter hold (~0.15 s) and shorter cooldown (~0.8 s) for snappy beat-synced camera cuts.
  - Directional pointing vector (`atan2(dy, dx)` from index MCP `lm[5]` -> index tip `lm[8]` + `dz`) to map pointing angles directly to physical camera zones.
  - `--min-palm-len` CLI flag (and optional `PoseLandmarker` fallback) if hands at 8–10 ft drop below the default `0.05` palm-size threshold.

## Quick Commands

### Train a custom 3D landmark classifier locally on Mac
```bash
# 1. Record 300+ samples per pose + a "none" class (press q to stop each session)
python3 gesture/gesture_obs.py --preview --dataset gesture/landmarks_3d.csv --record-gesture rock-on
python3 gesture/gesture_obs.py --preview --dataset gesture/landmarks_3d.csv --record-gesture point-cam-1
python3 gesture/gesture_obs.py --preview --dataset gesture/landmarks_3d.csv --record-gesture none

# 2. Train the pure-Python MLP (use --hidden 48 for 6-8 classes)
python3 gesture/gesture_ml.py train --data gesture/landmarks_3d.csv --out gesture/gesture_mlp.json --hidden 48

# 3. Test it live with ROI, dynamic swipes, and headless debug stream
python3 gesture/gesture_obs.py --preview --dry-run \
  --ml-model gesture/gesture_mlp.json \
  --roi 0.15,0.0,0.85,0.80 \
  --smooth-window 3 \
  --dynamic \
  --debug-port 8093
```

### Deploy everything to the Jetson Orin Nano
```bash
./jetson/deploy_gesture.sh kai@kai-desktop.local
```
`deploy_gesture.sh` copies `gesture_obs.py`, `gesture_ml.py`, `gesture_mlp.json` (if present), and `gesture-obs.service`, sets up `GESTURE_CONTROL_URL` with automatic `.local` -> LAN IP failover, and enables `GESTURE_DEBUG_PORT=8093`.



git remote add origin https://github.com/kyreeb1001/govee-stream.git
git add gesture/ jetson/deploy_gesture.sh jetson/gesture-obs.service control/ .env.example tests/test_gesture_enhancements.py
git commit -m "Add Jetson gesture pipeline, 3D MLP classifier, and camera-pointing roadmap"
git push -u origin main
