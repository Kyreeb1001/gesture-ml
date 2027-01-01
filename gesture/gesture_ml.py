#!/usr/bin/env python3
"""
Lightweight landmark-based gesture classifier (100% Python stdlib, zero external deps).

Turns MediaPipe's 21 hand landmarks into a 63-float translation-, scale-, and
aspect-invariant 3D feature vector: (dx, dy, dz) normalized by palm length.
Including `dz` lets the classifier separate pointing straight at the camera lens
from pointing left, right, or up.

Trains a tiny 2-layer MLP (63 -> hidden ReLU -> C Softmax) that runs in <0.3 ms
on CPU (Mac or Jetson Orin Nano). Also supports loading legacy 42-float (2D) models.

Workflow:
  1. Record samples for each pose (plus a "none" class of natural hand motion):
       python gesture/gesture_obs.py --preview --dry-run --record-gesture point-cam1
       python gesture/gesture_obs.py --preview --dry-run --record-gesture none
  2. Train the classifier:
       python gesture/gesture_ml.py train --data gesture/landmarks.csv --out gesture/gesture_mlp.json
  3. Run gesture_obs.py with the trained model:
       python gesture/gesture_obs.py --ml-model gesture/gesture_mlp.json --preview --dry-run
"""
import argparse
import csv
import json
import math
import random
from pathlib import Path

FEATURE_DIM_2D = 42  # 21 landmarks * (dx, dy)
FEATURE_DIM_3D = 63  # 21 landmarks * (dx, dy, dz)
FEATURE_DIM = FEATURE_DIM_3D
MIN_PALM_LEN = 0.05


def extract_landmark_features(lm, aspect=16.0 / 9.0, include_z=True):
    """
    Convert 21 MediaPipe landmarks into a normalized feature vector (63 floats with z, or 42 without).
    1. Multiply x by `aspect` so horizontal and vertical units have equal pixel scale.
    2. Subtract wrist (landmark 0) so hand position in the frame doesn't matter.
    3. Divide by palm length (wrist -> middle knuckle, landmark 9) so distance from
       the webcam doesn't matter.
    4. When `include_z=True`, append relative depth `(lm[i].z - lm[0].z) / palm_len`
       for each landmark (helps distinguish pointing straight at the camera lens).
    Returns a list of floats, or None if the hand is too small.
    """
    if not lm or len(lm) < 21:
        return None
    wx, wy = lm[0].x * aspect, lm[0].y
    wz = float(getattr(lm[0], "z", 0.0))
    mx, my = lm[9].x * aspect, lm[9].y
    palm_len = math.hypot(mx - wx, my - wy)
    if palm_len < MIN_PALM_LEN:
        return None
    inv_palm = 1.0 / palm_len
    stride = 3 if include_z else 2
    feats = [0.0] * (21 * stride)
    for i in range(21):
        base = stride * i
        feats[base] = (lm[i].x * aspect - wx) * inv_palm
        feats[base + 1] = (lm[i].y - wy) * inv_palm
        if include_z:
            # MediaPipe z is roughly in image-width units (negative = closer to camera).
            feats[base + 2] = (float(getattr(lm[i], "z", 0.0)) - wz) * inv_palm
    return feats


class LandmarkDatasetRecorder:
    """Appends labeled normalized landmark rows to a CSV dataset file."""

    def __init__(self, path, feature_dim=FEATURE_DIM):
        self.path = Path(path).expanduser()
        self.feature_dim = int(feature_dim)
        self.count = 0
        self.path.parent.mkdir(parents=True, exist_ok=True)
        if self.path.exists():
            # Respect existing CSV width if appending to an older 42-float dataset.
            with self.path.open("r", newline="") as f:
                header = next(csv.reader(f), None)
            if header and len(header) in (FEATURE_DIM_2D + 1, FEATURE_DIM_3D + 1):
                self.feature_dim = len(header) - 1
        else:
            with self.path.open("w", newline="") as f:
                writer = csv.writer(f)
                writer.writerow(["label"] + [f"f{i}" for i in range(self.feature_dim)])

    def append(self, label, features):
        if features is None or len(features) != self.feature_dim:
            return False
        with self.path.open("a", newline="") as f:
            writer = csv.writer(f)
            writer.writerow([label] + [f"{float(v):.6f}" for v in features])
        self.count += 1
        return True


def load_csv_dataset(path):
    """Load (X, y_labels) from a 42-float (2D) or 63-float (3D) CSV dataset."""
    X_rows = []
    y_rows = []
    with Path(path).expanduser().open("r", newline="") as f:
        reader = csv.reader(f)
        header = next(reader, None)
        if not header or (len(header) - 1) not in (FEATURE_DIM_2D, FEATURE_DIM_3D):
            raise ValueError(f"Invalid dataset header in {path} (expected 42 or 63 features)")
        dim = len(header) - 1
        for row in reader:
            if len(row) < dim + 1:
                continue
            y_rows.append(row[0].strip())
            X_rows.append([float(v) for v in row[1:dim + 1]])
    if not X_rows:
        raise ValueError(f"Dataset {path} contains 0 rows")
    return X_rows, y_rows


def _softmax(logits):
    # Subtract max logit before exp() so large values never overflow.
    m = max(logits)
    exps = [math.exp(v - m) for v in logits]
    total = sum(exps) or 1.0
    return [e / total for e in exps]


class TinyLandmarkMLP:
    """
    Two-layer neural network (D -> hidden ReLU -> num_classes Softmax) in pure Python.
    Supports both 42-float (2D) and 63-float (3D with z depth) feature vectors.
    Weights are stored row-major:
      w1[h][f] : hidden unit h, input feature f
      w2[c][h] : output class c, hidden unit h
    """

    def __init__(self, labels, mean, std, w1, b1, w2, b2):
        self.labels = list(labels)
        self.mean = [float(v) for v in mean]
        self.std = [float(v) for v in std]
        self.feature_dim = len(self.mean)
        self.w1 = [[float(v) for v in row] for row in w1]
        self.b1 = [float(v) for v in b1]
        self.w2 = [[float(v) for v in row] for row in w2]
        self.b2 = [float(v) for v in b2]

    @property
    def include_z(self):
        return self.feature_dim == FEATURE_DIM_3D

    def param_count(self):
        """Total trainable weights + biases: (D*H + H) + (H*C + C)."""
        hidden = len(self.b1)
        classes = len(self.b2)
        return (self.feature_dim * hidden + hidden) + (hidden * classes + classes)

    def predict_proba(self, features):
        # 1. Standardize input features using training mean/std.
        x = [(float(features[i]) - self.mean[i]) / self.std[i] for i in range(self.feature_dim)]
        # 2. Hidden layer with ReLU activation: h = max(0, W1 @ x + b1).
        h = [
            max(0.0, sum(w * xi for w, xi in zip(row, x)) + b)
            for row, b in zip(self.w1, self.b1)
        ]
        # 3. Output logits + Softmax probabilities.
        logits = [
            sum(w * hi for w, hi in zip(row, h)) + b
            for row, b in zip(self.w2, self.b2)
        ]
        return _softmax(logits)

    def predict(self, features):
        """Return (best_label, confidence) for a single normalized feature vector."""
        if features is None or len(features) != self.feature_dim:
            return None, 0.0
        probs = self.predict_proba(features)
        best_i = max(range(len(probs)), key=probs.__getitem__)
        return self.labels[best_i], float(probs[best_i])

    def save(self, path):
        p = Path(path).expanduser()
        p.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "version": 2 if self.include_z else 1,
            "feature_dim": self.feature_dim,
            "params": self.param_count(),
            "labels": self.labels,
            "mean": self.mean,
            "std": self.std,
            "w1": self.w1,
            "b1": self.b1,
            "w2": self.w2,
            "b2": self.b2,
        }
        tmp = p.with_suffix(".tmp")
        tmp.write_text(json.dumps(payload))
        tmp.replace(p)

    @classmethod
    def load(cls, path):
        data = json.loads(Path(path).expanduser().read_text())
        if data.get("feature_dim") not in (FEATURE_DIM_2D, FEATURE_DIM_3D):
            raise ValueError(f"Unsupported model feature_dim: {data.get('feature_dim')}")
        return cls(
            labels=data["labels"],
            mean=data["mean"],
            std=data["std"],
            w1=data["w1"],
            b1=data["b1"],
            w2=data["w2"],
            b2=data["b2"],
        )

    @classmethod
    def train(cls, X, y_labels, hidden=24, epochs=120, lr=0.015, l2=1e-3, batch_size=16, seed=42):
        """
        Train with mini-batch Adam optimizer + L2 weight decay in pure Python.
        Returns (model, metrics_dict).
        """
        rng = random.Random(seed)
        labels = sorted(set(y_labels))
        if len(labels) < 2:
            raise ValueError("Need at least 2 distinct gesture labels to train a classifier.")
        dim = len(X[0])
        if dim not in (FEATURE_DIM_2D, FEATURE_DIM_3D):
            raise ValueError(f"Expected 42 or 63 features per row, got {dim}")
        label_to_idx = {lbl: i for i, lbl in enumerate(labels)}
        y = [label_to_idx[lbl] for lbl in y_labels]
        num_classes = len(labels)
        n = len(X)

        # Stratified 80/20 train/val split so every gesture class is represented in validation.
        train_idx, val_idx = [], []
        for cls_i in range(num_classes):
            cls_indices = [i for i, yi in enumerate(y) if yi == cls_i]
            rng.shuffle(cls_indices)
            split = max(1, int(len(cls_indices) * 0.8)) if len(cls_indices) >= 2 else len(cls_indices)
            train_idx.extend(cls_indices[:split])
            val_idx.extend(cls_indices[split:])
        if not val_idx:
            val_idx = list(train_idx)

        X_tr = [X[i] for i in train_idx]
        y_tr = [y[i] for i in train_idx]
        X_va = [X[i] for i in val_idx]
        y_va = [y[i] for i in val_idx]

        # Standardize features using training set statistics only (prevents validation leakage).
        n_tr = len(X_tr)
        mean = [sum(row[f] for row in X_tr) / n_tr for f in range(dim)]
        std = []
        for f in range(dim):
            var = sum((row[f] - mean[f]) ** 2 for row in X_tr) / n_tr
            s = math.sqrt(var)
            std.append(s if s >= 1e-6 else 1.0)

        X_tr_n = [[(row[f] - mean[f]) / std[f] for f in range(dim)] for row in X_tr]

        # He init for ReLU layer, Xavier init for output layer.
        s1 = math.sqrt(2.0 / dim)
        s2 = math.sqrt(1.0 / hidden)
        w1 = [[rng.gauss(0.0, s1) for _ in range(dim)] for _ in range(hidden)]
        b1 = [0.0] * hidden
        w2 = [[rng.gauss(0.0, s2) for _ in range(hidden)] for _ in range(num_classes)]
        b2 = [0.0] * num_classes

        # Adam first/second moment buffers.
        m_w1 = [[0.0] * dim for _ in range(hidden)]
        v_w1 = [[0.0] * dim for _ in range(hidden)]
        m_b1, v_b1 = [0.0] * hidden, [0.0] * hidden
        m_w2 = [[0.0] * hidden for _ in range(num_classes)]
        v_w2 = [[0.0] * hidden for _ in range(num_classes)]
        m_b2, v_b2 = [0.0] * num_classes, [0.0] * num_classes

        beta1, beta2, eps = 0.9, 0.999, 1e-8
        step = 0
        order = list(range(n_tr))

        for _ in range(epochs):
            rng.shuffle(order)
            for start in range(0, n_tr, batch_size):
                batch = order[start:start + batch_size]
                bs = float(len(batch))
                gw1 = [[0.0] * dim for _ in range(hidden)]
                gb1 = [0.0] * hidden
                gw2 = [[0.0] * hidden for _ in range(num_classes)]
                gb2 = [0.0] * num_classes

                for idx in batch:
                    x = X_tr_n[idx]
                    yi = y_tr[idx]
                    # Forward pass
                    z1 = [sum(w * xi for w, xi in zip(row, x)) + b for row, b in zip(w1, b1)]
                    h1 = [z if z > 0.0 else 0.0 for z in z1]
                    logits = [sum(w * hi for w, hi in zip(row, h1)) + b for row, b in zip(w2, b2)]
                    probs = _softmax(logits)

                    # Backward pass (cross-entropy gradient: dL/dlogit = probs - one_hot(y))
                    dlogits = probs
                    dlogits[yi] -= 1.0

                    dh1 = [0.0] * hidden
                    for c in range(num_classes):
                        dc = dlogits[c]
                        gb2[c] += dc
                        w2c = w2[c]
                        gw2c = gw2[c]
                        for h_i in range(hidden):
                            gw2c[h_i] += dc * h1[h_i]
                            dh1[h_i] += dc * w2c[h_i]

                    for h_i in range(hidden):
                        if z1[h_i] <= 0.0:
                            continue
                        dz = dh1[h_i]
                        gb1[h_i] += dz
                        gw1h = gw1[h_i]
                        for f in range(dim):
                            gw1h[f] += dz * x[f]

                # Adam step with L2 weight decay
                step += 1
                bc1 = 1.0 - beta1 ** step
                bc2 = 1.0 - beta2 ** step

                for c in range(num_classes):
                    g = gb2[c] / bs
                    m_b2[c] = beta1 * m_b2[c] + (1.0 - beta1) * g
                    v_b2[c] = beta2 * v_b2[c] + (1.0 - beta2) * g * g
                    b2[c] -= lr * (m_b2[c] / bc1) / (math.sqrt(v_b2[c] / bc2) + eps)
                    for h_i in range(hidden):
                        g = gw2[c][h_i] / bs + l2 * w2[c][h_i]
                        m_w2[c][h_i] = beta1 * m_w2[c][h_i] + (1.0 - beta1) * g
                        v_w2[c][h_i] = beta2 * v_w2[c][h_i] + (1.0 - beta2) * g * g
                        w2[c][h_i] -= lr * (m_w2[c][h_i] / bc1) / (math.sqrt(v_w2[c][h_i] / bc2) + eps)

                for h_i in range(hidden):
                    g = gb1[h_i] / bs
                    m_b1[h_i] = beta1 * m_b1[h_i] + (1.0 - beta1) * g
                    v_b1[h_i] = beta2 * v_b1[h_i] + (1.0 - beta2) * g * g
                    b1[h_i] -= lr * (m_b1[h_i] / bc1) / (math.sqrt(v_b1[h_i] / bc2) + eps)
                    for f in range(dim):
                        g = gw1[h_i][f] / bs + l2 * w1[h_i][f]
                        m_w1[h_i][f] = beta1 * m_w1[h_i][f] + (1.0 - beta1) * g
                        v_w1[h_i][f] = beta2 * v_w1[h_i][f] + (1.0 - beta2) * g * g
                        w1[h_i][f] -= lr * (m_w1[h_i][f] / bc1) / (math.sqrt(v_w1[h_i][f] / bc2) + eps)

        model = cls(labels, mean, std, w1, b1, w2, b2)
        tr_acc = sum(1 for x, yi in zip(X_tr, y_tr) if model.predict(x)[0] == labels[yi]) / len(X_tr)
        va_acc = sum(1 for x, yi in zip(X_va, y_va) if model.predict(x)[0] == labels[yi]) / len(X_va)
        return model, {
            "samples": n,
            "train_samples": len(X_tr),
            "val_samples": len(X_va),
            "feature_dim": dim,
            "params": model.param_count(),
            "labels": labels,
            "train_acc": round(tr_acc, 4),
            "val_acc": round(va_acc, 4),
        }


def main(argv=None):
    p = argparse.ArgumentParser(description="Train a tiny pure-Python MLP on recorded hand landmarks.")
    sub = p.add_subparsers(dest="cmd", required=True)
    tr = sub.add_parser("train", help="Train from a landmarks CSV and save a JSON model.")
    tr.add_argument("--data", default="gesture/landmarks.csv", help="Input CSV dataset path")
    tr.add_argument("--out", default="gesture/gesture_mlp.json", help="Output JSON model path")
    tr.add_argument("--hidden", type=int, default=24, help="Hidden layer units (default: 24)")
    tr.add_argument("--epochs", type=int, default=120, help="Training epochs (default: 120)")
    tr.add_argument("--lr", type=float, default=0.015, help="Adam learning rate (default: 0.015)")
    args = p.parse_args(argv)

    if args.cmd == "train":
        X, y_labels = load_csv_dataset(args.data)
        model, metrics = TinyLandmarkMLP.train(X, y_labels, hidden=args.hidden, epochs=args.epochs, lr=args.lr)
        model.save(args.out)
        print(
            f"Saved {args.out} | samples={metrics['samples']} "
            f"(train={metrics['train_samples']}, val={metrics['val_samples']}) | "
            f"dim={metrics['feature_dim']} params={metrics['params']} | "
            f"train_acc={metrics['train_acc']*100:.1f}% val_acc={metrics['val_acc']*100:.1f}% | "
            f"classes={', '.join(metrics['labels'])}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
